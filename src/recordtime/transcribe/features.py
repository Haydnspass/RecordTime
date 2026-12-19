"""Causal log-mel features: frame ``t`` only uses audio up to time ``t * hop``.

Offline STFTs centre their window on the frame time and so look half a window ahead.
Here each window *ends* at the frame time, so the features can be computed live, one
hop at a time, with exactly the same values as offline.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


@dataclass(frozen=True)
class FeatureConfig:
    """Frontend settings."""

    sample_rate: int = 16_000
    hop: int = 160
    """Samples per frame: 10 ms at 16 kHz."""
    n_fft: int = 1024
    """Window length; 64 ms resolves semitones from about 70 Hz up."""
    n_mels: int = 229
    f_min: float = 30.0
    f_max: float = 8000.0

    @property
    def frame_rate(self) -> float:
        """Frames per second."""
        return self.sample_rate / self.hop

    def n_frames(self, n_samples: int) -> int:
        """Frames for ``n_samples`` of audio: one per hop, the first at time 0."""
        return n_samples // self.hop + 1


def _hz_to_mel(f: NDArray[np.float64] | float) -> NDArray[np.float64]:
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


@cache
def mel_filterbank(config: FeatureConfig) -> NDArray[np.float32]:
    """Triangular mel filters, shape ``(n_mels, n_fft // 2 + 1)``, area-normalized."""
    n_bins = config.n_fft // 2 + 1
    freqs = np.linspace(0.0, config.sample_rate / 2, n_bins)
    mels = np.linspace(_hz_to_mel(config.f_min), _hz_to_mel(config.f_max), config.n_mels + 2)
    edges = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    lower, centre, upper = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    up = (freqs - lower) / (centre - lower)
    down = (upper - freqs) / (upper - centre)
    bank = np.maximum(0.0, np.minimum(up, down))
    bank *= 2.0 / (upper - lower)
    return bank.astype(np.float32)


def log_mel(
    audio: NDArray[np.floating], config: FeatureConfig | None = None
) -> NDArray[np.float32]:
    """Causal log-mel spectrogram, shape ``(n_frames, n_mels)``.

    Frame ``t`` is computed from the ``n_fft`` samples ending at sample ``t * hop``
    (zeros before the start).
    """
    config = config or FeatureConfig()
    x = np.asarray(audio, dtype=np.float32)
    n_frames = config.n_frames(len(x))
    padded = np.concatenate([np.zeros(config.n_fft, np.float32), x])
    # window for frame t covers padded[t*hop + 1 : t*hop + n_fft + 1], i.e. ends at t*hop
    starts = np.arange(n_frames) * config.hop + 1
    idx = starts[:, None] + np.arange(config.n_fft)[None, :]
    frames = padded[np.minimum(idx, len(padded) - 1)]
    frames[idx >= len(padded)] = 0.0
    window = np.hanning(config.n_fft).astype(np.float32)
    power = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
    mel = power @ mel_filterbank(config).T
    return np.log(mel + 1e-6).astype(np.float32)
