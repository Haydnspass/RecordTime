"""Training clips: random crops of (audio, MIDI) pairs with frame targets.

Pairs come from built benchmarks (rendered and recorded audio with the performed MIDI)
or any other aligned source. Which pieces may be used for training is decided by how
those benchmarks were built: use one built from the ``train`` split only.
"""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset

from recordtime.benchmark.dataset import Benchmark
from recordtime.midi import read_midi_notes, read_midi_pedal
from recordtime.transcribe.features import FeatureConfig, log_mel
from recordtime.transcribe.targets import note_targets

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence
    from pathlib import Path

    from numpy.typing import NDArray

CONTEXT_S = 0.1
"""Audio read before a clip so its first frames have a full window (multiple of 10 ms)."""


@dataclass(frozen=True)
class Pair:
    """An audio file and the MIDI of exactly what is played in it."""

    audio: Path
    midi: Path


def benchmark_pairs(roots: Iterable[Path], kinds: Sequence[str] | None = None) -> list[Pair]:
    """Pairs of every case with audio in the benchmarks under ``roots``."""
    pairs = []
    for root in roots:
        bench = Benchmark.load(root)
        pairs += [
            Pair(bench.root / case.audio, bench.root / case.midi)
            for case in bench.cases
            if case.audio is not None and (kinds is None or str(case.kind) in kinds)
        ]
    return pairs


def maestro_pairs(maestro_root: Path, file_list: Path) -> list[Pair]:
    """Pairs for the recordings listed in ``file_list`` (see ``transcribe fetch-maestro``)."""
    rows = json.loads(file_list.read_text())["recordings"]
    return [Pair(maestro_root / r["audio"], maestro_root / r["midi"]) for r in rows]


def _cached_audio(args: tuple[Path, Path, int]) -> Path:
    src, dest, sample_rate = args
    if not dest.is_file():
        audio, sr = sf.read(src, dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        if sr != sample_rate:
            g = np.gcd(int(sr), sample_rate)
            audio = resample_poly(audio, sample_rate // g, int(sr) // g).astype(np.float32)
        tmp = dest.with_name(dest.name + ".part.flac")
        sf.write(tmp, np.clip(audio, -1.0, 1.0), sample_rate)
        tmp.replace(dest)
    return dest


def cache_audio(
    pairs: Sequence[Pair],
    cache_dir: Path,
    *,
    sample_rate: int = 16_000,
    jobs: int = 4,
    log: Callable[[str], None] = lambda _: None,
) -> list[Pair]:
    """Pairs whose audio is mono FLAC at ``sample_rate``, converting once into ``cache_dir``.

    Files already at that rate and mono are used as they are. Converting up front saves
    resampling every training clip.
    """
    todo, out = [], []
    for pair in pairs:
        info = sf.info(pair.audio)
        if info.samplerate == sample_rate and info.channels == 1:
            out.append(pair)
            continue
        key = hashlib.sha1(str(pair.audio.resolve()).encode()).hexdigest()[:16]
        dest = cache_dir / f"{key}-{pair.audio.stem[:40]}.flac"
        todo.append((pair.audio, dest, sample_rate))
        out.append(Pair(dest, pair.midi))
    missing = [t for t in todo if not t[1].is_file()]
    if missing:
        cache_dir.mkdir(parents=True, exist_ok=True)
        log(f"converting {len(missing)} files to {sample_rate} Hz mono in {cache_dir}")
        start = time.monotonic()
        with ProcessPoolExecutor(jobs) as pool:
            for n, _ in enumerate(pool.map(_cached_audio, missing), 1):
                if n % 25 == 0 or n == len(missing):
                    rate = n / (time.monotonic() - start)
                    log(f"  [{n}/{len(missing)}] ETA {(len(missing) - n) / rate / 60:.1f} min")
    return out


@cache
def _midi(path: Path) -> tuple[NDArray[np.float64], NDArray[np.void]]:
    return read_midi_notes(path), read_midi_pedal(path)


@cache
def _duration_s(path: Path) -> float:
    return float(sf.info(path).duration)


def load_clip_audio(
    pair: Pair, start_s: float, n_frames: int, config: FeatureConfig
) -> NDArray[np.float32]:
    """Audio for the clip at ``start_s``, at ``config.sample_rate``, with context.

    Starts :data:`CONTEXT_S` before the clip and has exactly
    ``(context_frames + n_frames) * hop`` samples, zero-padded past either end of the
    file. Its features from frame ``round(CONTEXT_S * frame_rate)`` on are the clip's.
    """
    info = sf.info(pair.audio)
    sr = int(info.samplerate)
    clip_s = n_frames / config.frame_rate
    first = round((start_s - CONTEXT_S) * sr)
    audio, _ = sf.read(
        pair.audio,
        start=max(first, 0),
        stop=max(min(first + round((clip_s + CONTEXT_S) * sr), info.frames), 0),
        dtype="float32",
        always_2d=True,
    )
    audio = audio.mean(axis=1)
    if first < 0:
        audio = np.concatenate([np.zeros(-first, np.float32), audio])
    if sr != config.sample_rate:
        g = np.gcd(sr, config.sample_rate)
        audio = resample_poly(audio, config.sample_rate // g, sr // g).astype(np.float32)
    n = (round(CONTEXT_S * config.frame_rate) + n_frames) * config.hop
    out = np.zeros(n, np.float32)
    out[: min(n, len(audio))] = audio[:n]
    return out


def clip_targets(
    pair: Pair, start_s: float, n_frames: int, config: FeatureConfig
) -> dict[str, NDArray[np.float32]]:
    """Frame targets of the clip starting at ``start_s``."""
    notes, pedal = _midi(pair.midi)
    notes = notes.copy()
    notes[:, :2] -= start_s
    pedal = pedal.copy()
    pedal["time"] -= start_s
    t = note_targets(notes, n_frames, config.frame_rate, pedal=pedal)
    return {"onset": t.onset, "frame": t.frame, "offset": t.offset, "velocity": t.velocity}


def clip_features(audio: NDArray[np.float32], n_frames: int, config: FeatureConfig) -> NDArray:
    """Features of a clip from :func:`load_clip_audio`, shape ``(n_frames, n_mels)``."""
    skip = round(CONTEXT_S * config.frame_rate)
    return log_mel(audio, config)[skip : skip + n_frames]


def load_clip(
    pair: Pair, start_s: float, n_frames: int, config: FeatureConfig
) -> tuple[NDArray[np.float32], dict[str, NDArray[np.float32]]]:
    """Features ``(n_frames, n_mels)`` and targets of the clip starting at ``start_s``."""
    audio = load_clip_audio(pair, start_s, n_frames, config)
    return clip_features(audio, n_frames, config), clip_targets(pair, start_s, n_frames, config)


class ClipDataset(Dataset):
    """``n_items`` random clips, files picked in proportion to their duration.

    Clip ``i`` is the same every time for a given ``seed`` and epoch
    (:meth:`set_epoch`), so runs are reproducible. Items are ``(x, targets, gain)``:
    ``x`` is the features, or with ``raw_audio`` the clip's audio from
    :func:`load_clip_audio` for features on the training device; ``gain`` is the
    augmentation gain as an offset to add to the log-mel features.
    """

    def __init__(
        self,
        pairs: Sequence[Pair],
        *,
        n_frames: int = 600,
        n_items: int = 10_000,
        config: FeatureConfig | None = None,
        seed: int = 0,
        gain_db: tuple[float, float] = (-12.0, 6.0),
        raw_audio: bool = False,
    ) -> None:
        if not pairs:
            msg = "no training pairs"
            raise ValueError(msg)
        self.pairs = list(pairs)
        self.n_frames, self.n_items, self.seed = n_frames, n_items, seed
        self.config = config or FeatureConfig()
        self.gain_db = gain_db
        self.raw_audio = raw_audio
        durations = np.array([_duration_s(p.audio) for p in self.pairs])
        self.weights = durations / durations.sum()
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Draw different clips in each epoch."""
        self.epoch = epoch

    def __len__(self) -> int:
        return self.n_items

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor], float]:
        rng = np.random.default_rng([self.seed, self.epoch, index])
        k = int(rng.choice(len(self.pairs), p=self.weights))
        clip_s = self.n_frames / self.config.frame_rate
        latest = max(_duration_s(self.pairs[k].audio) - clip_s, 0.0)
        start = round(float(rng.uniform(0, latest)), 2)  # on the 10 ms frame grid
        gain = float(rng.uniform(*self.gain_db) * np.log(10) / 10)
        pair = self.pairs[k]
        audio = load_clip_audio(pair, start, self.n_frames, self.config)
        x = audio if self.raw_audio else clip_features(audio, self.n_frames, self.config)
        targets = clip_targets(pair, start, self.n_frames, self.config)
        return torch.from_numpy(x), {h: torch.from_numpy(v) for h, v in targets.items()}, gain
