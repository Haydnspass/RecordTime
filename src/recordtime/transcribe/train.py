"""Training loop for the transcriber, with validation on whole files."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import DataLoader

from recordtime.midi import read_midi_notes
from recordtime.transcribe.data import CONTEXT_S, ClipDataset, Pair
from recordtime.transcribe.evaluate import OnsetScores, detect_onsets, score_onsets
from recordtime.transcribe.features import FeatureConfig, log_mel
from recordtime.transcribe.features_torch import log_mel_torch
from recordtime.transcribe.model import ModelConfig, Transcriber, loss
from recordtime.transcribe.resources import ResourceMeter, describe

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from recordtime.transcribe.tracking import Tracker


@dataclass(frozen=True)
class TrainConfig:
    """Optimization settings."""

    steps: int = 20_000
    batch_size: int = 16
    clip_frames: int = 600
    """Training clip length (6 s)."""
    lr: float = 6e-4
    weight_decay: float = 1e-4
    eval_every: int = 1000
    val_seconds: float = 60.0
    """Evaluate on the first this many seconds of each validation file."""
    workers: int = 4
    device_features: bool = True
    """Compute log-mel features on the training device (workers only read audio)."""
    seed: int = 0
    model: ModelConfig = field(default_factory=ModelConfig)


def pick_device(name: str = "auto") -> torch.device:
    """``auto``: Apple GPU (MPS) or CUDA if available, else CPU."""
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _file_features(pair: Pair, seconds: float, config: FeatureConfig) -> np.ndarray:
    info = sf.info(pair.audio)
    audio, sr = sf.read(
        pair.audio,
        frames=min(info.frames, round(seconds * info.samplerate)),
        dtype="float32",
        always_2d=True,
    )
    audio = audio.mean(axis=1)
    if sr != config.sample_rate:
        g = np.gcd(int(sr), config.sample_rate)
        audio = resample_poly(audio, config.sample_rate // g, int(sr) // g).astype(np.float32)
    return log_mel(audio, config)


def _onset_probs(
    model: Transcriber,
    pairs: Sequence[Pair],
    seconds: float,
    device: torch.device | None,
    config: FeatureConfig,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Onset probabilities and true ``(time_s, pitch)`` onsets for each file's start."""
    device = device or next(model.parameters()).device
    model.eval()
    out = []
    for pair in pairs:
        feats = torch.from_numpy(_file_features(pair, seconds, config))[None].to(device)
        prob = model.predict(feats)["onset"][0].cpu().numpy()
        horizon = len(feats[0]) / config.frame_rate
        notes = read_midi_notes(pair.midi)
        notes = notes[notes[:, 0] < horizon - model.config.lookahead / config.frame_rate]
        out.append((prob, np.column_stack([notes[:, 0], notes[:, 2]])))
    return out


def _pooled_scores(
    probs: list[tuple[np.ndarray, np.ndarray]], seconds: float, threshold: float, frame_rate: float
) -> OnsetScores:
    detected, true = [], []
    for i, (prob, notes) in enumerate(probs):
        shift = i * (seconds + 10.0)  # offset files so they pool without matching across
        det = detect_onsets(prob, frame_rate, threshold)
        det[:, 0] += shift
        detected.append(det)
        true.append(notes + np.array([shift, 0.0]))
    return score_onsets(np.concatenate(detected), np.concatenate(true))


THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


def evaluate_files(
    model: Transcriber,
    pairs: Sequence[Pair],
    *,
    seconds: float = 60.0,
    thresholds: Sequence[float] = THRESHOLDS,
    device: torch.device | None = None,
    config: FeatureConfig | None = None,
) -> tuple[float, OnsetScores]:
    """Best onset threshold and its note-onset scores, pooled over each file's start.

    Choosing the threshold on validation files is part of tuning: report test scores at
    the threshold picked here.
    """
    config = config or FeatureConfig()
    probs = _onset_probs(model, pairs, seconds, device, config)
    results = [(t, _pooled_scores(probs, seconds, t, config.frame_rate)) for t in thresholds]
    return max(results, key=lambda r: r[1].f1)


def _step(
    model: Transcriber,
    opt: torch.optim.Optimizer,
    sched: torch.optim.lr_scheduler.LRScheduler,
    feats: torch.Tensor,
    targets: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """One optimization step; returns the per-head losses."""
    losses = loss(model(feats), targets, model.config.lookahead)
    total = torch.stack(list(losses.values())).sum()
    opt.zero_grad()
    total.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
    opt.step()
    sched.step()
    return losses


def _batch_features(
    x: torch.Tensor, gain: torch.Tensor, device: torch.device, config: TrainConfig
) -> torch.Tensor:
    """Features of a batch from :class:`ClipDataset`, on ``device``, with gain added."""
    x = x.to(device, non_blocking=True)
    if config.device_features:
        features = FeatureConfig()
        skip = round(CONTEXT_S * features.frame_rate)
        x = log_mel_torch(x, features)[:, skip : skip + config.clip_frames]
    return x + gain.to(device, torch.float32)[:, None, None]


def _record(out: Path, record: dict[str, object], tracker: Tracker | None) -> None:
    """Append ``record`` to ``out/history.jsonl`` and send its numbers to ``tracker``."""
    with (out / "history.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")
    if tracker is not None:
        numbers = {k: float(v) for k, v in record.items() if isinstance(v, int | float)}
        tracker.log(numbers, int(numbers["step"]))


def _progress(
    step: int,
    *,
    config: TrainConfig,
    done: int,
    seconds: float,
    running: dict[str, float],
    meter: ResourceMeter,
    log: Callable[[str], None],
    tracker: Tracker | None,
) -> dict[str, float]:
    """Log speed, time left, loss and machine use; returns the machine-use sample."""
    usage = meter.sample()
    rate = done / max(seconds, 1e-9)
    log(
        f"  step {step}/{config.steps}: {1 / rate:.2f} s/step, "
        f"ETA {(config.steps - step) / rate / 3600:.1f} h, "
        f"onset loss {running['onset'] / done:.4f} | {describe(usage)}"
    )
    if tracker is not None:
        tracker.log({"train/onset_loss": running["onset"] / done, **usage}, step)
    return usage


def _schedule(
    opt: torch.optim.Optimizer, config: TrainConfig, step: int = 0
) -> torch.optim.lr_scheduler.OneCycleLR:
    """The learning-rate schedule, positioned at ``step``.

    It depends on nothing else, so a resumed run may also be longer than the first.
    """
    return torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=config.lr, total_steps=config.steps, pct_start=0.05, last_epoch=step - 1
    )


def _resume(
    path: Path, model: Transcriber, opt: torch.optim.Optimizer, device: torch.device
) -> tuple[int, float]:
    """Restore weights and optimizer saved by :func:`train`; returns ``(step, best_f1)``."""
    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state["state_dict"])
    opt.load_state_dict(state["optimizer"])
    return int(state["step"]), float(state["best_f1"])


def train(
    train_pairs: Sequence[Pair],
    val_pairs: Sequence[Pair],
    out: Path,
    config: TrainConfig | None = None,
    *,
    device: str = "auto",
    resume: bool = False,
    progress_every: int = 100,
    log: Callable[[str], None] = print,
    tracker: Tracker | None = None,
) -> Path:
    """Train, evaluating on ``val_pairs``; returns the best checkpoint (by onset F1).

    ``resume`` continues from ``out/last.pt`` (weights, optimizer, schedule and step) if
    it is there. Progress with time left is logged every ``progress_every`` steps, and
    metrics also go to ``tracker`` (MLflow or W&B) if given.
    """
    config = config or TrainConfig()
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)
    dev = pick_device(device)
    model = Transcriber(config.model).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    sched = _schedule(opt, config)
    data = ClipDataset(
        train_pairs,
        n_frames=config.clip_frames,
        n_items=config.batch_size * config.eval_every,
        seed=config.seed,
        raw_audio=config.device_features,
    )
    (out / "config.json").write_text(json.dumps(asdict(config), indent=1, default=str))
    log(
        f"training on {len(train_pairs)} files, validating on {len(val_pairs)}, device {dev}, "
        f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters"
    )
    best, best_path, step, start = -1.0, out / "best.pt", 0, time.monotonic()
    history: list[dict[str, object]] = []
    meter, last_usage = ResourceMeter(dev), {}
    last = out / "last.pt"
    if resume and last.is_file():
        step, best = _resume(last, model, opt, dev)
        sched = _schedule(opt, config, step)
        history = [{}] * (step // config.eval_every)
        log(f"resuming at step {step} (best val F1 so far {best:.3f})")
    while step < config.steps:
        data.set_epoch(step // config.eval_every)
        loader = DataLoader(
            data,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.workers,
            persistent_workers=False,
            pin_memory=dev.type == "cuda",
        )
        model.train()
        running: dict[str, float] = {}
        epoch_start = time.monotonic()
        meter.reset()
        for batch_x, batch_targets, batch_gain in loader:
            meter.waited()
            targets = {h: v.to(dev, non_blocking=True) for h, v in batch_targets.items()}
            x = _batch_features(batch_x, batch_gain, dev, config)
            losses = _step(model, opt, sched, x, targets)
            step += 1
            for h, v in losses.items():
                running[h] = running.get(h, 0.0) + float(v.detach())
            meter.stepped()
            if step % progress_every == 0:
                done_here = step - len(history) * config.eval_every
                last_usage = _progress(
                    step,
                    config=config,
                    done=done_here,
                    seconds=time.monotonic() - epoch_start,
                    running=running,
                    meter=meter,
                    log=log,
                    tracker=tracker,
                )
            if step >= config.steps:
                break
        n = max(1, step - (len(history) * config.eval_every))
        threshold, scores = evaluate_files(model, val_pairs, seconds=config.val_seconds, device=dev)
        record = {
            "step": step,
            "minutes": (time.monotonic() - start) / 60,
            **{f"loss_{h}": v / n for h, v in running.items()},
            "threshold": threshold,
            **last_usage,
            **asdict(scores),
        }
        history.append(record)
        _record(out, record, tracker)
        log(
            f"step {step}: loss onset {record.get('loss_onset', float('nan')):.4f} | val onset "
            f"P {scores.precision:.2f} R {scores.recall:.2f} F1 {scores.f1:.3f}, "
            f"lag {scores.mean_offset_ms:+.0f} ms at threshold {threshold} | "
            f"{record['minutes']:.1f} min"
        )
        if scores.f1 > best:
            best = scores.f1
            torch.save(model.checkpoint(), best_path)
        torch.save(
            {
                **model.checkpoint(),
                "optimizer": opt.state_dict(),
                "step": step,
                "best_f1": best,
            },
            last,
        )
    return best_path
