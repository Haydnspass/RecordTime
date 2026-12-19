"""Acoustic augmentation: room reverb, microphone colouring, background noise, gain.

Every transform keeps the direct sound at its original sample position, so the
ground-truth note times of a rendered performance stay exact after augmentation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import signal

if TYPE_CHECKING:
    from numpy.typing import NDArray

_LN1000 = np.log(1000.0)


@dataclass(frozen=True)
class AugmentConfig:
    """Ranges that augmentation parameters are drawn from (uniformly)."""

    p_room: float = 0.9
    rt60_s: tuple[float, float] = (0.2, 1.5)
    """Reverberation time of the synthetic room."""
    direct_to_reverb_db: tuple[float, float] = (-3.0, 15.0)
    """Close mic: high; distant mic in a live room: low."""
    predelay_s: tuple[float, float] = (0.003, 0.03)
    """Gap between the direct sound and the first reflections."""

    p_eq: float = 0.9
    n_eq_bands: tuple[int, int] = (1, 4)
    eq_gain_db: tuple[float, float] = (-9.0, 9.0)
    eq_freq_hz: tuple[float, float] = (80.0, 8000.0)
    p_highpass: float = 0.5
    highpass_hz: tuple[float, float] = (30.0, 150.0)
    p_lowpass: float = 0.3
    lowpass_hz: tuple[float, float] = (3000.0, 10000.0)

    p_noise: float = 0.9
    snr_db: tuple[float, float] = (15.0, 50.0)
    noise_slope: tuple[float, float] = (0.0, 2.0)
    """Noise colour as spectral slope beta (power ~ 1/f^beta): 0 white, 1 pink, 2 brown."""

    gain_db: tuple[float, float] = (-18.0, 0.0)
    """Final level relative to full scale peak."""


def synthetic_room_ir(
    sample_rate: int,
    rt60_s: float,
    rng: np.random.Generator,
    *,
    direct_to_reverb_db: float = 6.0,
    predelay_s: float = 0.01,
) -> NDArray[np.float64]:
    """Impulse response of a synthetic room: a direct impulse plus a noise tail.

    The direct sound is at index 0 (no delay). The tail decays exponentially, with high
    frequencies decaying twice as fast as lows, as in real rooms.
    """
    n = int((predelay_s + 1.2 * rt60_s) * sample_rate) + 1
    t = np.arange(n) / sample_rate
    noise = rng.standard_normal(n)
    sos_lo = signal.butter(2, 2000, "low", fs=sample_rate, output="sos")
    low = signal.sosfilt(sos_lo, noise)
    high = noise - low
    tail = low * np.exp(-_LN1000 * t / rt60_s) + high * np.exp(-_LN1000 * t / (0.5 * rt60_s))
    tail[t < predelay_s] = 0.0
    tail_energy = float(np.sum(tail**2))
    if tail_energy > 0:
        tail *= np.sqrt(10 ** (-direct_to_reverb_db / 10) / tail_energy)
    ir = tail
    ir[0] = 1.0
    return ir


def _peaking_sos(freq: float, gain_db: float, q: float, sample_rate: int) -> NDArray[np.float64]:
    """RBJ audio-EQ-cookbook peaking filter as one second-order section."""
    a = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * freq / sample_rate
    alpha = np.sin(w0) / (2 * q)
    b = np.array([1 + alpha * a, -2 * np.cos(w0), 1 - alpha * a])
    den = np.array([1 + alpha / a, -2 * np.cos(w0), 1 - alpha / a])
    return np.concatenate([b / den[0], den / den[0]])[None, :]


def colored_noise(n: int, beta: float, rng: np.random.Generator) -> NDArray[np.float64]:
    """Unit-RMS noise with power spectrum ~ 1/f^beta."""
    spectrum = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    f[0] = f[1] if n > 1 else 1.0
    noise = np.fft.irfft(spectrum / f ** (beta / 2), n)
    return noise / (np.sqrt(np.mean(noise**2)) + 1e-12)


def _active_rms(audio: NDArray[np.float64], sample_rate: int) -> float:
    """RMS over the louder half of 50 ms frames, so long silences don't skew the SNR."""
    frame = max(1, round(0.05 * sample_rate))
    n = len(audio) // frame * frame
    if n == 0:
        return float(np.sqrt(np.mean(audio**2))) if len(audio) else 0.0
    energy = np.mean(audio[:n].reshape(-1, frame) ** 2, axis=1)
    loud = energy[energy >= np.median(energy)]
    return float(np.sqrt(np.mean(loud)))


def augment_audio(
    audio: NDArray[np.floating],
    sample_rate: int,
    config: AugmentConfig | None = None,
    rng: np.random.Generator | int | None = None,
) -> tuple[NDArray[np.float32], dict[str, Any]]:
    """Apply a random acoustic chain: room -> mic EQ / filters -> noise -> gain.

    Returns:
        The augmented audio (same length as the input) and a dict with the sampled
        parameters, for logging and reproducibility.
    """
    config = config or AugmentConfig()
    rng = np.random.default_rng(rng)
    x = np.asarray(audio, dtype=np.float64)
    info: dict[str, Any] = {"config": asdict(config)}

    if rng.random() < config.p_room:
        room = {
            "rt60_s": float(rng.uniform(*config.rt60_s)),
            "direct_to_reverb_db": float(rng.uniform(*config.direct_to_reverb_db)),
            "predelay_s": float(rng.uniform(*config.predelay_s)),
        }
        ir = synthetic_room_ir(sample_rate, rng=rng, **room)
        x = signal.fftconvolve(x, ir)[: len(x)]
        info["room"] = room

    sos: list[NDArray[np.float64]] = []
    if rng.random() < config.p_eq:
        bands = [
            {
                "freq_hz": min(
                    float(np.exp(rng.uniform(*np.log(config.eq_freq_hz)))), 0.45 * sample_rate
                ),
                "gain_db": float(rng.uniform(*config.eq_gain_db)),
                "q": float(rng.uniform(0.5, 3.0)),
            }
            for _ in range(int(rng.integers(config.n_eq_bands[0], config.n_eq_bands[1] + 1)))
        ]
        sos += [_peaking_sos(b["freq_hz"], b["gain_db"], b["q"], sample_rate) for b in bands]
        info["eq"] = bands
    if rng.random() < config.p_highpass:
        hp = float(rng.uniform(*config.highpass_hz))
        sos.append(signal.butter(2, hp, "high", fs=sample_rate, output="sos"))
        info["highpass_hz"] = hp
    if rng.random() < config.p_lowpass:
        lp = min(float(rng.uniform(*config.lowpass_hz)), 0.45 * sample_rate)
        sos.append(signal.butter(2, lp, "low", fs=sample_rate, output="sos"))
        info["lowpass_hz"] = lp
    if sos:
        x = signal.sosfilt(np.concatenate(sos), x)

    if rng.random() < config.p_noise and len(x):
        snr = float(rng.uniform(*config.snr_db))
        beta = float(rng.uniform(*config.noise_slope))
        x = x + colored_noise(len(x), beta, rng) * _active_rms(x, sample_rate) * 10 ** (-snr / 20)
        info["noise"] = {"snr_db": snr, "slope": beta}

    gain = float(rng.uniform(*config.gain_db))
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 0:
        x *= 10 ** (gain / 20) / peak
    info["gain_db"] = gain
    return x.astype(np.float32), info
