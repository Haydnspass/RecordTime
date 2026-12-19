"""A small causal convolutional-recurrent transcriber.

Every layer is causal in time: convolutions are padded on the past side only and the
recurrent layer runs forwards. Lookahead is not built into the layers. Instead the model
is trained to label frame ``t - lookahead`` at frame ``t`` (:func:`delay`), so it can use
exactly ``lookahead`` frames of future audio, which is its latency on top of the
features'.

The same network runs offline on a whole clip (:meth:`Transcriber.forward`) and live,
one block of frames at a time, with carried state (:meth:`Transcriber.stream`); both
give the same outputs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from recordtime.transcribe.targets import N_KEYS

HEADS = ("onset", "frame", "offset", "velocity")


@dataclass(frozen=True)
class ModelConfig:
    """Network size and latency."""

    n_mels: int = 229
    channels: int = 48
    hidden: int = 256
    lookahead: int = 3
    """Frames of future audio the model may use (3 frames = 30 ms at 10 ms hops)."""
    conv_kernel: int = 3


class _CausalConv(nn.Module):
    """Conv2d over (time, freq), padded only on the past side in time."""

    def __init__(self, c_in: int, c_out: int, k: int) -> None:
        super().__init__()
        self.k = k
        self.conv = nn.Conv2d(c_in, c_out, (k, k), padding=(0, k // 2))
        self.norm = nn.BatchNorm2d(c_out)

    def forward(self, x: Tensor, past: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """``x``: (batch, channels, time, freq). Returns the output and the new past."""
        if past is None:
            past = x.new_zeros(*x.shape[:2], self.k - 1, x.shape[3])
        x = torch.cat([past, x], dim=2)
        new_past = x[:, :, x.shape[2] - (self.k - 1) :]
        return F.relu(self.norm(self.conv(x))), new_past


State = dict[str, Tensor]


class Transcriber(nn.Module):
    """Log-mel frames in, per-key onset/frame/offset logits and velocity out."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config = config or ModelConfig()
        c, k = config.channels, config.conv_kernel
        self.input_norm = nn.BatchNorm1d(config.n_mels)
        self.convs = nn.ModuleList(
            [_CausalConv(1, c, k), _CausalConv(c, c, k), _CausalConv(c, 2 * c, k)]
        )
        self.pool_after = {1, 2}  # halve the frequency axis after these layers
        freq = config.n_mels // 4
        self.project = nn.Linear(2 * c * freq, config.hidden)
        self.rnn = nn.GRU(config.hidden, config.hidden, batch_first=True)
        self.heads = nn.ModuleDict({h: nn.Linear(config.hidden, N_KEYS) for h in HEADS})

    def stream(
        self, features: Tensor, state: State | None = None
    ) -> tuple[dict[str, Tensor], State]:
        """Run on frames ``(batch, time, n_mels)`` continuing from ``state``.

        Returns raw outputs per head, ``(batch, time, 88)``, and the state to carry on
        with. Output frame ``t`` labels input frame ``t - lookahead``.
        """
        state = dict(state or {})
        x = self.input_norm(features.transpose(1, 2)).transpose(1, 2).unsqueeze(1)
        for i, conv in enumerate(self.convs):
            x, state[f"conv{i}"] = conv(x, state.get(f"conv{i}"))
            if i in self.pool_after:
                x = F.max_pool2d(x, (1, 2))
        b, ch, t, f = x.shape
        x = F.relu(self.project(x.permute(0, 2, 1, 3).reshape(b, t, ch * f)))
        x, state["rnn"] = self.rnn(x, state.get("rnn"))
        return {h: head(x) for h, head in self.heads.items()}, state

    def forward(self, features: Tensor) -> dict[str, Tensor]:
        """Offline run over whole clips ``(batch, time, n_mels)``."""
        return self.stream(features)[0]

    @torch.no_grad()
    def predict(self, features: Tensor) -> dict[str, Tensor]:
        """Probabilities aligned with the input frames.

        The last ``lookahead`` frames, which would need future audio, are zero.
        """
        out = self.forward(features)
        la = self.config.lookahead
        aligned = {}
        for h, v in out.items():
            p = v.clamp(0, 1) if h == "velocity" else torch.sigmoid(v)
            aligned[h] = torch.cat([p[:, la:], p.new_zeros(p.shape[0], la, p.shape[2])], 1)
        return aligned

    def checkpoint(self) -> dict[str, object]:
        """Weights and config, for :meth:`load`."""
        return {"config": asdict(self.config), "state_dict": self.state_dict()}

    @classmethod
    def load(cls, checkpoint: dict[str, object]) -> Transcriber:
        """Rebuild a model saved with :meth:`checkpoint`."""
        model = cls(ModelConfig(**checkpoint["config"]))  # ty: ignore[invalid-argument-type]
        model.load_state_dict(checkpoint["state_dict"])  # ty: ignore[invalid-argument-type]
        return model


def delay(target: Tensor, frames: int) -> Tensor:
    """Shift targets ``(batch, time, keys)`` later by ``frames`` (zeros in front)."""
    if frames == 0:
        return target
    pad = target.new_zeros(target.shape[0], frames, target.shape[2])
    return torch.cat([pad, target[:, : target.shape[1] - frames]], dim=1)


POS_WEIGHT = {"onset": 30.0, "frame": 2.0, "offset": 10.0}
"""Weight of positive cells in each head's loss, against class imbalance."""


def loss(
    outputs: dict[str, Tensor], targets: dict[str, Tensor], lookahead: int
) -> dict[str, Tensor]:
    """Per-head losses; targets are undelayed ``(batch, time, 88)`` arrays."""
    t = {h: delay(v, lookahead) for h, v in targets.items()}
    # onsets and offsets are ~1 positive in 1000s of (frame, key) cells: without weighting
    # the cheapest answer is "never" (the onset head collapsed to that in a first run)
    out = {
        h: F.binary_cross_entropy_with_logits(
            outputs[h], t[h], pos_weight=outputs[h].new_tensor(POS_WEIGHT[h])
        )
        for h in ("onset", "frame", "offset")
    }
    mask = t["onset"]
    out["velocity"] = (mask * (outputs["velocity"] - t["velocity"]) ** 2).sum() / mask.sum().clamp(
        min=1
    )
    return out
