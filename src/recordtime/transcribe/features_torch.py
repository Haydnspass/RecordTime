"""The causal log-mel frontend in PyTorch, to compute features on the training device.

Gives the same values as :func:`recordtime.transcribe.features.log_mel` (to float32
rounding) for a batch of clips, so data-loading workers only read and resample audio.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from recordtime.transcribe.features import FeatureConfig, mel_filterbank

if TYPE_CHECKING:
    from torch import Tensor


def log_mel_torch(audio: Tensor, config: FeatureConfig | None = None) -> Tensor:
    """Causal log-mel of ``audio`` ``(batch, n_samples)``: ``(batch, n_frames, n_mels)``.

    Frame ``t`` uses the ``n_fft`` samples ending at sample ``t * hop`` (zeros before
    the start and after the end), exactly as the NumPy version.
    """
    config = config or FeatureConfig()
    n_frames = config.n_frames(audio.shape[-1])
    x = audio.to(torch.float32)
    # left: n_fft - 1 zeros so frame 0 ends at sample 0; right: enough for the last frame
    right = max(0, (n_frames - 1) * config.hop + 1 - x.shape[-1])
    x = torch.nn.functional.pad(x, (config.n_fft - 1, right))
    window = torch.hann_window(config.n_fft, periodic=False, device=x.device)
    spec = torch.stft(
        x,
        n_fft=config.n_fft,
        hop_length=config.hop,
        window=window,
        center=False,
        return_complex=True,
    )[..., :n_frames]
    power = spec.real.square() + spec.imag.square()  # (batch, bins, frames)
    bank = torch.from_numpy(mel_filterbank(config)).to(x.device)
    mel = torch.einsum("mf,bft->btm", bank, power)
    return torch.log(mel + 1e-6)
