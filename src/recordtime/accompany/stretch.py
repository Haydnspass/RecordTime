"""Streaming time-stretching at constant pitch, to play an accompaniment with a soloist.

A :class:`Stretcher` plays a source recording (e.g. a minus-one track) block by block,
at a rate that may change with every block, and can jump anywhere in it::

    s = PhaseVocoder(audio, 44100)  # audio: (n,) or (n, channels)
    s.seek(start_sample)
    while playing:
        out = s.process(512, rate)  # (512, channels) float32; rate 0.5 = half speed
        heard = s.position  # source sample being heard now

Both stretchers are frame-based overlap-add engines with a fixed synthesis hop ``hop``;
the analysis hop is ``rate * hop``, chosen afresh for every frame:

* :class:`PhaseVocoder` (default) - phase vocoder with identity phase locking
  (Laroche & Dolson 1999) and peak tracking: each spectral peak's phase is advanced
  by its measured frequency, and the bins around it keep their phase relation to the
  peak, so partials stay coherent and sound less "phasey". Channels share one phase
  rotation (computed on their sum), which keeps the stereo image. Transients (a broad
  rise in spectral energy) reset the phases to the analysis phases, which keeps attacks
  sharp. At rate 1 it reconstructs the source exactly.
* :class:`Wsola` - waveform-similarity overlap-add: each frame is taken from near its
  nominal position, wherever it best continues the previous one. Cheap and free of
  phasiness, but on dense orchestral sound it repeats or drops bits of transients and
  makes sustained chords warble.

Rate changes take effect at the next frame. A seek starts the next frame at the new
position, with phases reset; the overlap-add mixes the tails of the old frames with the
new ones, so a seek is a crossfade of ``frame - hop`` samples, never a hard cut.

Latency (:attr:`Stretcher.latency`): a block's rate or a seek shapes the frames computed
for that block. Up to ``hop - 1`` samples computed earlier are played first, then the
first new frame fades in; its centre is heard ``frame // 2`` samples later. For the
phase vocoder at 44.1/48 kHz (frame 2048, hop 512) that is at most 1535 samples, 35 ms
at 44.1 kHz.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import deque
from enum import StrEnum
from typing import TYPE_CHECKING

import numpy as np
from scipy import fft as sfft

if TYPE_CHECKING:
    from numpy.typing import NDArray

MIN_RATE = 0.25
MAX_RATE = 2.0
"""Rates are clipped to this range (with ``hop = frame / 4`` the phase vocoder can
still tell a partial's frequency apart from its neighbours' up to rate 2)."""


class Method(StrEnum):
    """Stretching algorithm."""

    pv = "pv"
    wsola = "wsola"


def frame_size(sample_rate: int, seconds: float) -> int:
    """Power of two closest to ``seconds`` at ``sample_rate`` (at least 64)."""
    return max(64, 2 ** round(math.log2(seconds * sample_rate)))


def _hann(n: int) -> NDArray[np.float32]:
    """Periodic Hann window (sums to a constant under overlap-add at ``n / 2``)."""
    return (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(np.float32)


class Stretcher(ABC):
    """Block-based playback of a source at a variable rate and constant pitch.

    Args:
        source: Audio, ``(n,)`` or ``(n, channels)``; kept as float32.
        sample_rate: Its sample rate (only used to report times).
        frame: Frame length in samples.
        hop: Synthesis hop in samples; must divide ``frame``.
    """

    def __init__(
        self, source: NDArray[np.floating], sample_rate: int, frame: int, hop: int
    ) -> None:
        src = np.asarray(source, dtype=np.float32)
        if src.ndim == 1:
            src = src[:, None]
        if src.ndim != 2 or not src.shape[1]:
            msg = f"source must be (n,) or (n, channels), got shape {src.shape}"
            raise ValueError(msg)
        if frame % hop or frame < 2 * hop:
            msg = f"hop {hop} must divide frame {frame} at least twice"
            raise ValueError(msg)
        self.source = np.ascontiguousarray(src)
        self.sample_rate = sample_rate
        self.frame = frame
        self.hop = hop
        self.window = _hann(frame)
        self.rate = 1.0
        self._gain = np.float32(1.0 / self._overlap_sum())
        self.seek(0, crossfade=False)

    # ------------------------------------------------------------------ public

    @property
    def channels(self) -> int:
        """Number of channels."""
        return self.source.shape[1]

    @property
    def latency(self) -> int:
        """Worst-case delay, in output samples, from a block's rate or seek to hearing it.

        That is when the centre of the first frame computed for the block is played.
        """
        return self.hop - 1 + self.frame // 2

    @property
    def position(self) -> float:
        """Source position (in samples) of the next output sample, as heard."""
        clock = self._clock
        if not self._centres:
            return self._origin
        out_c, src_c, rate = self._centres[0]
        for oc, sc, r in self._centres:
            if oc > clock:
                break
            out_c, src_c, rate = oc, sc, r
        return src_c + (clock - out_c) * rate

    @property
    def finished(self) -> bool:
        """The whole source has been played."""
        return self.position >= len(self.source)

    def seek(self, sample: float, *, crossfade: bool = True) -> None:
        """Continue playback from source position ``sample``.

        Args:
            sample: New source position, in samples (may be fractional).
            crossfade: Fade from what is playing now into the new position over
                ``frame - hop`` samples. Without it the stretcher starts afresh: the
                next output sample is exactly ``sample`` (the frames around it are
                computed and their lead-in dropped).
        """
        self._next = float(sample)
        self._fresh = True
        if crossfade and self._clock:
            return
        self._ola = np.zeros((self.frame, self.channels), dtype=np.float32)
        self._ready = np.zeros((0, self.channels), dtype=np.float32)
        self._ready_pos = 0
        self._finalized = 0
        """Output samples (incl. dropped lead-in) moved out of the overlap-add buffer."""
        self._clock = 0
        """Output index of the next sample to be returned (same count as ``_finalized``)."""
        self._centres: deque[tuple[float, float, float]] = deque(maxlen=self.frame // self.hop + 2)
        """(output index, source position, rate) of recent frame centres."""
        self._origin = float(sample)
        self._preroll = self.frame // self.hop - 1
        self._next -= self._preroll * self.hop
        self._reset_state()

    def process(self, n: int, rate: float | None = None) -> NDArray[np.float32]:
        """The next ``n`` output samples, ``(n, channels)``.

        Args:
            n: Number of samples.
            rate: Playback rate for the frames this block needs (source seconds per
                output second, clipped to [``MIN_RATE``, ``MAX_RATE``]); ``None`` keeps
                the last rate.
        """
        if rate is not None:
            self.rate = float(np.clip(rate, MIN_RATE, MAX_RATE))
        out = np.empty((n, self.channels), dtype=np.float32)
        k = 0
        while k < n:
            avail = len(self._ready) - self._ready_pos
            if not avail:
                self._advance()
                continue
            take = min(n - k, avail)
            out[k : k + take] = self._ready[self._ready_pos : self._ready_pos + take]
            self._ready_pos += take
            k += take
        self._clock += n
        return out

    # ------------------------------------------------------------------ engine

    def _advance(self) -> None:
        """Compute one frame and move ``hop`` finished samples to the ready buffer."""
        rate = 1.0 if self._preroll else self.rate
        start = round(self._next)
        frame, used = self._synthesize(start, rate)
        self._fresh = False
        self._ola += frame
        self._centres.append((self._finalized + self.frame / 2, used + self.frame / 2, rate))
        self._next += rate * self.hop
        done = self._ola[: self.hop] * self._gain
        self._ola[: -self.hop] = self._ola[self.hop :]
        self._ola[-self.hop :] = 0.0
        self._finalized += self.hop
        if self._preroll:
            self._preroll -= 1
            self._clock += self.hop
        else:
            self._ready = done
            self._ready_pos = 0

    def _read(self, start: int, length: int) -> NDArray[np.float32]:
        """Source samples ``[start, start + length)``, zero outside the source."""
        n = len(self.source)
        if start >= 0 and start + length <= n:
            return self.source[start : start + length]
        out = np.zeros((length, self.channels), dtype=np.float32)
        a, b = max(start, 0), min(start + length, n)
        if b > a:
            out[a - start : b - start] = self.source[a:b]
        return out

    @abstractmethod
    def _overlap_sum(self) -> float:
        """Constant sum of the overlapping frame weights (window or window squared)."""

    @abstractmethod
    def _reset_state(self) -> None:
        """Forget per-frame state after a hard seek."""

    @abstractmethod
    def _synthesize(self, start: int, rate: float) -> tuple[NDArray[np.float32], int]:
        """The windowed output frame for nominal source start ``start``.

        Returns:
            The frame, ``(frame, channels)``, and the source start actually used.
        """


class PhaseVocoder(Stretcher):
    """Phase vocoder with identity phase locking, peak tracking and transient resets.

    Args:
        source: Audio, ``(n,)`` or ``(n, channels)``.
        sample_rate: Its sample rate.
        frame: Frame length; default ~46 ms (2048 at 44.1/48 kHz).
        transient_threshold: Fraction of bins (above ~150 Hz) whose magnitude must rise
            by 3 dB from one frame to the next to count as a transient; ``None`` turns
            transient handling off.
    """

    def __init__(
        self,
        source: NDArray[np.floating],
        sample_rate: int,
        *,
        frame: int | None = None,
        transient_threshold: float | None = 0.35,
    ) -> None:
        frame = frame or frame_size(sample_rate, 0.046)
        self.transient_threshold = transient_threshold
        n_bins = frame // 2 + 1
        self._omega = 2 * np.pi * np.arange(n_bins) / frame
        self._band = slice(max(1, round(150 * frame / sample_rate)), n_bins)
        self.transients = 0
        """Number of phase resets at transients so far."""
        super().__init__(source, sample_rate, frame, frame // 4)

    def _overlap_sum(self) -> float:
        w2 = self.window.astype(np.float64) ** 2
        return float(w2.reshape(-1, self.hop).sum(axis=0).mean())

    def _reset_state(self) -> None:
        n_bins = self.frame // 2 + 1
        self._prev_start = 0
        self._phase = np.zeros(n_bins)
        """Analysis phase of the channel sum in the previous frame."""
        self._synth = np.zeros(n_bins)
        """Synthesis phase of the channel sum in the previous frame (wrapped)."""
        self._owner = np.arange(n_bins)
        """Peak bin that owned each bin in the previous frame."""
        self._mag = np.zeros(n_bins, dtype=np.float32)
        self._rise = 1.0
        self._since_reset = 0

    def _synthesize(self, start: int, rate: float) -> tuple[NDArray[np.float32], int]:
        del rate  # the analysis hop is measured from the frame starts
        x = self._read(start, self.frame) * self.window[:, None]
        spec = sfft.rfft(sfft.ifftshift(x, axes=0), axis=0)  # zero-phase frames
        mix = spec.sum(axis=1)
        mag = np.abs(mix)
        phase = np.angle(mix).astype(np.float64)
        peaks = _peaks(mag)
        bins = np.arange(len(mag))
        if len(peaks):
            region = np.searchsorted((peaks[:-1] + peaks[1:]) / 2, bins, side="right")
            owner = peaks[region]
        else:
            region, owner = np.zeros(len(mag), dtype=np.intp), bins

        reset = self._fresh or self._is_transient(mag)
        if reset or not len(peaks):
            theta = np.zeros(len(mag))
            self.transients += not self._fresh and len(peaks) > 0
            self._since_reset = 0
        else:
            hop_a = max(start - self._prev_start, 1)
            prev = self._owner[peaks]  # the previous frame's peak this one continues
            omega = self._omega[peaks]
            dphi = phase[peaks] - self._phase[prev] - omega * hop_a
            dphi -= 2 * np.pi * np.round(dphi / (2 * np.pi))
            advanced = self._synth[prev] + (omega + dphi / hop_a) * self.hop
            theta = (advanced - phase[peaks])[region]
            self._since_reset += 1

        synth = phase + theta
        self._synth = synth - 2 * np.pi * np.round(synth / (2 * np.pi))
        self._phase = phase
        self._owner = owner
        self._mag = mag
        self._prev_start = start
        rotation = np.exp(1j * theta).astype(np.complex64)
        y = sfft.irfft(spec * rotation[:, None], n=self.frame, axis=0)
        return sfft.fftshift(y, axes=0) * self.window[:, None], start

    def _is_transient(self, mag: NDArray[np.float32]) -> bool:
        """A broad, sudden rise in energy compared with the previous frame (a 'hit')."""
        if self.transient_threshold is None:
            return False
        band = self._band
        floor = 1e-4 * float(mag[band].max(initial=0.0)) + 1e-9
        rise = float(np.mean((mag[band] > 1.4125 * self._mag[band]) & (mag[band] > floor)))
        prev, self._rise = self._rise, rise
        return rise > self.transient_threshold and rise > prev and self._since_reset >= 2


def _peaks(mag: NDArray[np.floating]) -> NDArray[np.intp]:
    """Bins larger than their two neighbours on either side."""
    m = mag
    c = m[2:-2]
    is_peak = (c > m[1:-3]) & (c >= m[3:-1]) & (c > m[:-4]) & (c >= m[4:])
    is_peak &= c > 1e-7 * float(m.max(initial=0.0))
    return np.flatnonzero(is_peak) + 2


class Wsola(Stretcher):
    """Waveform-similarity overlap-add.

    Args:
        source: Audio, ``(n,)`` or ``(n, channels)``.
        sample_rate: Its sample rate.
        frame: Frame length; default ~23 ms (1024 at 44.1/48 kHz). Hop is half of it.
        tolerance: How far (samples) a frame may move from its nominal position;
            default half a frame.
    """

    def __init__(
        self,
        source: NDArray[np.floating],
        sample_rate: int,
        *,
        frame: int | None = None,
        tolerance: int | None = None,
    ) -> None:
        frame = frame or frame_size(sample_rate, 0.023)
        self.tolerance = tolerance if tolerance is not None else frame // 2
        self._fft_len = sfft.next_fast_len(2 * frame + 2 * self.tolerance, real=True)
        lag = np.arange(-self.tolerance, self.tolerance + 1) / max(self.tolerance, 1)
        self._bias = 1e-3 * lag**2
        super().__init__(source, sample_rate, frame, frame // 2)

    def _overlap_sum(self) -> float:
        w = self.window.astype(np.float64)
        return float(w.reshape(-1, self.hop).sum(axis=0).mean())

    def _reset_state(self) -> None:
        self._prev = 0

    def _synthesize(self, start: int, rate: float) -> tuple[NDArray[np.float32], int]:
        del rate
        used = start
        if not self._fresh and self.tolerance:
            tol, n = self.tolerance, self.frame
            target = self._read(self._prev + self.hop, n).sum(axis=1)
            region = self._read(start - tol, n + 2 * tol).sum(axis=1)
            spec = sfft.rfft(region, self._fft_len) * np.conj(sfft.rfft(target, self._fft_len))
            corr = sfft.irfft(spec, self._fft_len)[: 2 * tol + 1]
            energy = np.cumsum(np.r_[0.0, region.astype(np.float64) ** 2])
            energy = energy[n : n + 2 * tol + 1] - energy[: 2 * tol + 1]
            score = corr / np.sqrt(energy + 1e-9)
            score -= self._bias * (np.abs(score).max() + 1e-9)  # ties go to the nominal spot
            used = start - tol + int(np.argmax(score))
        self._prev = used
        return self._read(used, self.frame) * self.window[:, None], used


def make_stretcher(
    source: NDArray[np.floating], sample_rate: int, method: Method | str = Method.pv
) -> Stretcher:
    """A stretcher with default settings for ``method``."""
    if Method(method) is Method.wsola:
        return Wsola(source, sample_rate)
    return PhaseVocoder(source, sample_rate)


def render(
    stretcher: Stretcher,
    rate: float | NDArray[np.floating],
    n_out: int,
    *,
    block: int = 512,
    seeks: dict[int, float] | None = None,
) -> NDArray[np.float32]:
    """Play ``n_out`` samples block by block (for offline listening and tests).

    Args:
        stretcher: Where to play from (its current position).
        rate: A fixed rate, or one rate per block.
        n_out: Output samples.
        block: Block size.
        seeks: ``{block index: source sample}``: seek before that block.
    """
    n_blocks = -(-n_out // block)
    rates = np.broadcast_to(np.asarray(rate, dtype=np.float64), (n_blocks,))
    out = np.empty((n_blocks * block, stretcher.channels), dtype=np.float32)
    for b in range(n_blocks):
        if seeks and b in seeks:
            stretcher.seek(seeks[b])
        out[b * block : (b + 1) * block] = stretcher.process(block, float(rates[b]))
    return out[:n_out]


def realtime_factor(
    method: Method | str = Method.pv,
    *,
    sample_rate: int = 44100,
    channels: int = 2,
    block: int = 512,
    seconds: float = 20.0,
    seed: int = 0,
) -> float:
    """Seconds of output per second of compute, on noise, with a new rate every block."""
    import time  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    n = round(seconds * sample_rate)
    source = (0.1 * rng.standard_normal((2 * n, channels))).astype(np.float32)
    stretcher = make_stretcher(source, sample_rate, method)
    rates = rng.uniform(0.5, 2.0, size=-(-n // block))
    t0 = time.perf_counter()
    render(stretcher, rates, n, block=block)
    return seconds / (time.perf_counter() - t0)
