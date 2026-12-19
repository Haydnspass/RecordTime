"""Offline alignment of an accompaniment recording (e.g. a minus-one track) to a score.

The result is a :class:`BarMap`: where each bar starts in the recording, the tempo of
the recording there, and how sure the alignment is. A live player uses it to stretch
the recording to the soloist.

Method:

* Score side: chroma of the accompaniment's notes (no synthesis), on a grid of
  ``frames_per_quarter`` frames per quarter note.
* Recording side: chroma from a long-window STFT, plus loudness.
* A silence channel lets rests in the accompaniment meet silence (or count-in taps)
  in the recording; silence before the first and after the last sound is trimmed.
* Dynamic time warping with diagonal, horizontal and vertical steps. Inside an
  accompaniment rest the recording carries no evidence of the soloist's timing, so
  the bars there are spread evenly over the silence that ends at the re-entry.
* Bars the recording passes in almost no time are reported as candidate cuts
  (e.g. the optional cuts many concerto editions mark).
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import signal

from recordtime.score import Score

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

BAR_MAP_VERSION = 1


@dataclass(frozen=True)
class AlignConfig:
    """Alignment settings; the defaults suit whole movements of 10-20 minutes."""

    sample_rate: int = 22050
    """Recording is resampled to this rate before analysis."""
    hop: int = 4096
    """Recording frame hop in samples (~0.19 s at 22.05 kHz)."""
    n_fft: int = 8192
    """STFT window; long, for pitch resolution in the bass."""
    frames_per_quarter: int = 2
    """Score frames per quarter note."""
    silence_db: float = -45.0
    """Frames quieter than this (relative to the loudest frame) count as silence."""
    min_hz: float = 55.0
    max_hz: float = 5000.0
    jump_penalty: float = 4.0
    """Cost of a cut (a jump ahead in the score), in quarters of complete mismatch."""
    min_jump_quarters: float = 2.0
    """Shorter skips are left to ordinary warping."""


@dataclass(frozen=True)
class BarGrid:
    """Bars of a score: their printed numbers and start positions in quarters."""

    numbers: tuple[str, ...]
    start: NDArray[np.float64]
    end: float
    """End of the last bar, in quarters."""

    def __post_init__(self) -> None:
        if len(self.numbers) != len(self.start) or not len(self.numbers):
            msg = "need one start position per bar number, and at least one bar"
            raise ValueError(msg)
        if np.any(np.diff(self.start) <= 0) or self.end <= self.start[-1]:
            msg = "bar starts must increase and end after the last bar start"
            raise ValueError(msg)

    @classmethod
    def regular(cls, n_bars: int, quarters_per_bar: float = 4.0, first: int = 1) -> BarGrid:
        """Equal bars numbered from ``first`` (handy for tests and simple scores)."""
        start = np.arange(n_bars, dtype=np.float64) * quarters_per_bar
        numbers = tuple(str(first + i) for i in range(n_bars))
        return cls(numbers, start, n_bars * quarters_per_bar)

    def __len__(self) -> int:
        return len(self.numbers)

    def length(self, i: int) -> float:
        """Length of bar ``i`` in quarters."""
        nxt = self.start[i + 1] if i + 1 < len(self) else self.end
        return float(nxt - self.start[i])


@dataclass(frozen=True)
class BarTiming:
    """Where one bar starts in the recording."""

    bar: str
    """Printed bar number."""
    position: float
    """Bar start in the score, in quarters."""
    start: float
    """Bar start in the recording, in seconds."""
    qpm: float | None
    """Recording tempo over this bar, quarters per minute (None if it has no length)."""
    confidence: float | None
    """0 (doubtful) to 1 (clear match); None where the accompaniment rests."""
    accompaniment_rests: bool
    """The accompaniment is silent for (almost) the whole bar."""
    skipped: bool = False
    """The recording leaves this bar out (a cut); ``start`` is where it jumps."""


@dataclass(frozen=True)
class Cut:
    """Bars the recording seems to skip."""

    first_bar: str
    last_bar: str
    at: float
    """Recording time of the jump, in seconds."""


@dataclass(frozen=True)
class BarMap:
    """Bar-by-bar map from a score to one recording."""

    audio: str
    """File name of the recording."""
    duration: float
    """Recording length in seconds."""
    lead_in: float
    """Silence (or count-in) before the first sound, in seconds."""
    bars: tuple[BarTiming, ...]
    cuts: tuple[Cut, ...] = ()
    parts: tuple[str, ...] = ()
    """Score parts the recording was aligned to."""
    config: dict[str, Any] = field(default_factory=dict)

    def seconds_at(self, quarters: float | NDArray[np.float64]) -> NDArray[np.float64]:
        """Recording time of score positions, interpolated within bars."""
        pos = np.array([b.position for b in self.bars])
        start = np.array([b.start for b in self.bars])
        return np.interp(quarters, pos, start)

    def low_confidence(self, threshold: float = 0.2) -> list[str]:
        """Bars worth a listen: the accompaniment plays but matches poorly."""
        return [b.bar for b in self.bars if b.confidence is not None and b.confidence < threshold]

    def to_json(self, path: str | Path) -> None:
        """Write the map as JSON."""
        data = {"version": BAR_MAP_VERSION, **asdict(self)}
        Path(path).write_text(json.dumps(data, indent=1))

    @classmethod
    def from_json(cls, path: str | Path) -> BarMap:
        """Read a map written by :meth:`to_json`."""
        data = json.loads(Path(path).read_text())
        if data.pop("version", None) != BAR_MAP_VERSION:
            msg = f"{path}: not a version {BAR_MAP_VERSION} bar map"
            raise ValueError(msg)
        return cls(
            audio=data["audio"],
            duration=data["duration"],
            lead_in=data["lead_in"],
            bars=tuple(BarTiming(**b) for b in data["bars"]),
            cuts=tuple(Cut(**c) for c in data["cuts"]),
            parts=tuple(data["parts"]),
            config=data["config"],
        )


def load_parts(path: str | Path, parts: Sequence[str] | None = None) -> tuple[Score, BarGrid]:
    """Notes of some parts of a score file, and the bars of its first part.

    Args:
        path: MusicXML (or anything partitura reads with parts and measures).
        parts: Part ids or names (e.g. ``P2`` or ``Piano II``); ``None`` takes all parts.

    Repeats are not unfolded; positions follow the written score order.
    """
    from recordtime._compat import import_partitura  # noqa: PLC0415  (slow import)

    pt = import_partitura()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, module=r"partitura\..*")
        loaded = pt.load_score(str(path))
    available = list(loaded.parts)
    if parts:
        chosen = [p for p in available if p.id in parts or p.part_name in parts]
        if len(chosen) != len(set(parts)):
            names = ", ".join(f"{p.id} ({p.part_name})" for p in available)
            msg = f"unknown part in {list(parts)}; the score has {names}"
            raise ValueError(msg)
    else:
        chosen = available
    onset, duration, pitch = [], [], []
    for p in chosen:
        na = p.note_array()
        onset.append(na["onset_quarter"])
        duration.append(na["duration_quarter"])
        pitch.append(na["pitch"])
    score = Score.from_arrays(
        np.concatenate(onset), np.concatenate(duration), np.concatenate(pitch), name=Path(path).stem
    )
    ref = chosen[0]
    measures = list(ref.iter_all(pt.score.Measure))
    if not measures:
        msg = f"{path}: no bars in part {ref.id}"
        raise ValueError(msg)
    start = np.array([ref.quarter_map(m.start.t).item() for m in measures], dtype=np.float64)
    end = float(ref.quarter_map(measures[-1].end.t).item())
    numbers = tuple(str(m.number) for m in measures)
    return score, BarGrid(numbers, start, end)


# --------------------------------------------------------------------------- features


def score_chroma(score: Score, n_frames: int, frames_per_quarter: int) -> NDArray[np.float32]:
    """Pitch-class activity of the score, one column per frame, onsets emphasized."""
    chroma = np.zeros((12, n_frames), dtype=np.float32)
    for on, dur, pitch in zip(score.onset, score.duration, score.pitch, strict=True):
        a = min(int(on * frames_per_quarter), n_frames - 1)
        b = min(max(a + 1, int((on + dur) * frames_per_quarter)), n_frames)
        chroma[pitch % 12, a:b] += 1.0
        chroma[pitch % 12, a] += 1.0
    return chroma


def resample(audio: NDArray[np.floating], rate: int, target: int) -> NDArray[np.float32]:
    """Polyphase resampling to ``target`` Hz."""
    if rate == target:
        return np.asarray(audio, dtype=np.float32)
    g = math.gcd(rate, target)
    return signal.resample_poly(audio, target // g, rate // g).astype(np.float32)


def audio_chroma(
    audio: NDArray[np.floating], config: AlignConfig
) -> tuple[NDArray[np.float32], NDArray[np.float64]]:
    """Chroma and loudness (dB re the loudest frame) of audio at ``config.sample_rate``.

    Frame ``k`` is centred at ``k * hop`` samples.
    """
    x = np.asarray(audio, dtype=np.float64)
    pad = config.n_fft // 2
    x = np.pad(x, (pad, pad + config.hop))
    n_frames = 1 + (len(x) - config.n_fft) // config.hop
    window = signal.windows.hann(config.n_fft, sym=False)
    freqs = np.fft.rfftfreq(config.n_fft, 1 / config.sample_rate)
    band = (freqs >= config.min_hz) & (freqs <= config.max_hz)
    pitch_class = (np.round(12 * np.log2(freqs[band] / 440.0) + 69).astype(int)) % 12
    mapping = np.zeros((12, int(band.sum())), dtype=np.float64)
    mapping[pitch_class, np.arange(band.sum())] = 1.0
    chroma = np.empty((12, n_frames), dtype=np.float32)
    energy = np.empty(n_frames, dtype=np.float64)
    block = 512
    for b0 in range(0, n_frames, block):
        idx = np.arange(b0, min(b0 + block, n_frames))
        frames = np.lib.stride_tricks.sliding_window_view(x, config.n_fft)[idx * config.hop]
        spec = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
        chroma[:, idx] = (mapping @ spec[:, band].T).astype(np.float32)
        energy[idx] = np.mean(frames**2, axis=1)
    loudness = 10 * np.log10(energy + 1e-12)
    return chroma, loudness - loudness.max()


def features(chroma: NDArray[np.floating], silent: NDArray[np.bool_]) -> NDArray[np.float32]:
    """Unit-norm, log-compressed chroma with a 13th 'silence' channel."""
    c = np.log1p(10 * chroma / (chroma.max() + 1e-12))
    c = c / (np.linalg.norm(c, axis=0, keepdims=True) + 1e-9)
    c = c * ~silent
    return np.vstack([c, silent[None].astype(np.float64)]).astype(np.float32)


# --------------------------------------------------------------------------- warping


def dtw_path(
    cost: NDArray[np.floating], *, jump_penalty: float | None = None, min_jump: int = 2
) -> NDArray[np.intp]:
    """Cheapest monotone path from ``(0, 0)`` to the last cell.

    Steps ``(1, 1)``, ``(1, 0)`` and ``(0, 1)`` cost the cell they enter. With
    ``jump_penalty`` the path may also jump from ``(k, j - 1)`` to ``(i, j)`` for any
    ``k <= i - min_jump``, paying the penalty: rows skipped in one step (a cut).

    Each row is filled at once: with ``A[j] = C[i, j] + min(predecessors in earlier
    rows)`` and ``S`` the running sum of row ``i``,
    ``D[i, j] = S[j] + min_{k<=j} (A[k] - S[k])``.

    Returns:
        ``(n, 2)`` array of (row, column) pairs from start to end. A jump shows as
        consecutive pairs whose rows differ by more than one.
    """
    n, m = cost.shape
    acc = np.empty((n, m), dtype=np.float64)
    acc[0] = np.cumsum(cost[0])
    jumps = jump_penalty is not None
    jump_from = np.full((n, m) if jumps else (0, 0), -1, dtype=np.int32)
    best = np.full(m, np.inf)  # min over rows k <= i - min_jump of acc[k]
    best_row = np.full(m, -1, dtype=np.int32)
    for i in range(1, n):
        c = cost[i].astype(np.float64)
        prev = acc[i - 1]
        base = np.minimum(prev, np.r_[np.inf, prev[:-1]])
        if jumps and i < n - 1:  # never jump straight to the end
            k = i - min_jump
            if k >= 0:
                better = acc[k] < best
                best[better] = acc[k][better]
                best_row[better] = k
            via_jump = np.r_[np.inf, best[:-1]] + jump_penalty
            use = via_jump < base
            base = np.where(use, via_jump, base)
            jump_from[i] = np.where(use, np.r_[-1, best_row[:-1]], -1)
        a = c + base
        s = np.cumsum(c)
        acc[i] = s + np.minimum.accumulate(a - s)
    path = [(n - 1, m - 1)]
    i, j = n - 1, m - 1
    while i or j:
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            options = [acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1]]
            k = int(jump_from[i, j]) if jumps else -1
            options.append(acc[k, j - 1] + float(jump_penalty or 0) if k >= 0 else np.inf)
            step = int(np.argmin(options))
            i, j = ((i - 1, j - 1), (i - 1, j), (i, j - 1), (k, j - 1))[step]
        path.append((i, j))
    return np.array(path[::-1], dtype=np.intp)


# --------------------------------------------------------------------------- bar map


def align_recording(
    score: Score,
    bars: BarGrid,
    audio: NDArray[np.floating],
    sample_rate: int,
    *,
    config: AlignConfig | None = None,
    name: str = "",
    parts: Sequence[str] = (),
) -> BarMap:
    """Align a recording of the accompaniment to ``score`` and map every bar.

    Args:
        score: The notes the recording plays (e.g. the orchestra part, or its
            piano reduction).
        bars: Bar grid of the score (see :func:`load_parts`).
        audio: Mono recording.
        sample_rate: Its sample rate.
        config: Alignment settings.
        name: Recording name stored in the map.
        parts: Score parts used, stored in the map.
    """
    cfg = config or AlignConfig()
    fpq = cfg.frames_per_quarter
    frame_s = cfg.hop / cfg.sample_rate
    y = resample(audio, sample_rate, cfg.sample_rate)
    duration = len(y) / cfg.sample_rate

    chroma_a, loudness = audio_chroma(y, cfg)
    silent_a = loudness < cfg.silence_db
    sounding = np.flatnonzero(~silent_a)
    if not len(sounding):
        msg = "the recording is silent"
        raise ValueError(msg)
    a0, a1 = int(sounding[0]), int(sounding[-1]) + 1

    n_s = math.ceil(bars.end * fpq) + 1
    chroma_s = score_chroma(score, n_s, fpq)
    silent_s = chroma_s.sum(axis=0) == 0

    x_feat = features(chroma_s, silent_s)
    y_feat = features(chroma_a[:, a0:a1], silent_a[a0:a1])
    cost = 1.0 - x_feat.T @ y_feat
    path = dtw_path(
        cost,
        jump_penalty=cfg.jump_penalty * fpq,
        min_jump=max(2, round(cfg.min_jump_quarters * fpq)),
    )

    first = np.full(n_s, -1, dtype=np.intp)
    for s, a in path[::-1]:
        first[s] = a
    for s in range(n_s - 2, -1, -1):  # rows a jump skipped: the jump's landing time
        if first[s] < 0:
            first[s] = first[s + 1]
    s2t = (first + a0) * frame_s
    jumped = [
        (int(r0), int(r1)) for r0, r1 in zip(path[:-1, 0], path[1:, 0], strict=True) if r1 - r0 > 1
    ]
    path_cost = cost[path[:, 0], path[:, 1]]

    starts, costs, rests, skipped = [], [], [], []
    for i in range(len(bars)):
        f0 = int(bars.start[i] * fpq)
        skipped.append(any(r0 < f0 < r1 for r0, r1 in jumped))
        f1 = max(f0 + 1, min(n_s - 1, int((bars.start[i] + bars.length(i)) * fpq)))
        starts.append(float(s2t[f0]))
        on_bar = (path[:, 0] >= f0) & (path[:, 0] < f1)
        costs.append(float(path_cost[on_bar].mean()) if on_bar.any() else math.nan)
        rests.append(bool(silent_s[f0:f1].mean() > 0.9))
    end_time = float(s2t[-1])

    _spread_rests(starts, rests, bars, silent_a, frame_s)

    cost_arr = np.array(costs)
    playing = cost_arr[~np.array(rests) & ~np.array(skipped) & ~np.isnan(cost_arr)]
    lo, hi = np.percentile(playing, [10, 95]) if len(playing) else (0.0, 1.0)
    timings = []
    for i in range(len(bars)):
        nxt = starts[i + 1] if i + 1 < len(bars) else end_time
        span = 0.0 if skipped[i] else nxt - starts[i]
        conf = None
        if not rests[i] and not skipped[i]:
            conf = round(float(np.clip(1 - (costs[i] - lo) / max(hi - lo, 1e-9), 0, 1)), 2)
        timings.append(
            BarTiming(
                bar=bars.numbers[i],
                position=float(bars.start[i]),
                start=round(starts[i], 3),
                qpm=round(bars.length(i) / span * 60, 1) if span > 0 else None,
                confidence=conf,
                accompaniment_rests=rests[i],
                skipped=skipped[i],
            )
        )
    return BarMap(
        audio=name,
        duration=round(duration, 3),
        lead_in=round(a0 * frame_s, 3),
        bars=tuple(timings),
        cuts=tuple(_cuts(timings)),
        parts=tuple(parts),
        config=asdict(cfg),
    )


def _spread_rests(
    starts: list[float],
    rests: list[bool],
    bars: BarGrid,
    silent: NDArray[np.bool_],
    frame_s: float,
) -> None:
    """Spread runs of resting bars evenly over the silence that ends at the re-entry."""
    i = 0
    while i < len(bars):
        if not rests[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(bars) and rests[j + 1]:
            j += 1
        if j + 1 < len(bars):
            reentry = starts[j + 1]
            f = round(reentry / frame_s) - 2
            if 0 < f < len(silent) and silent[f]:
                while f > 0 and silent[f - 1]:
                    f -= 1
                silence_start = f * frame_s
            else:
                silence_start = starts[i]
            begin = max(silence_start, starts[i - 1] if i else 0.0)
            begin = min(begin, reentry)
            q0, q1 = bars.start[i], bars.start[j + 1]
            for k in range(i, j + 1):
                starts[k] = begin + (reentry - begin) * float((bars.start[k] - q0) / (q1 - q0))
        i = j + 1


def _cuts(timings: list[BarTiming]) -> list[Cut]:
    """Runs of skipped bars."""
    cuts: list[Cut] = []
    run: list[BarTiming] = []
    for t in [*timings, None]:
        if t is not None and t.skipped:
            run.append(t)
        elif run:
            cuts.append(Cut(run[0].bar, run[-1].bar, run[0].start))
            run = []
    return cuts
