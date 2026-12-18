"""Measure how long after note-on a renderer's notes become audible.

Sampled pianos rarely sound exactly at note-on: samples can start with a short silent
lead-in, and bass notes build up slowly. Labels use note-on times, so without
correction the audio is systematically late by a delay that depends on the instrument,
pitch and velocity. We measure that delay on a pitch x velocity grid and the renderer
schedules each note earlier by it, so sound starts at the labelled time.

The onset of a note is where its envelope first reaches :data:`ONSET_THRESHOLD_DB`
below the note's own peak.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import maximum_filter1d

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from numpy.typing import ArrayLike, NDArray

    from recordtime.audio.render import Renderer

ONSET_THRESHOLD_DB = -30.0
"""Onset = first time the envelope reaches this level relative to the note's peak."""
MIN_PEAK_DBFS = -60.0
"""Notes quieter than this are too close to the noise floor to time reliably."""

DEFAULT_PITCHES = tuple(range(21, 109))
"""Every piano key: sampled pianos pitch-shift samples between keys, which changes the delay."""
DEFAULT_VELOCITIES = (16, 32, 48, 64, 80, 96, 112, 127)
_SPACING_S = 1.0
_HOLD_S = 0.3
_PEAK_WINDOW_S = 0.25


@dataclass(frozen=True, eq=False)
class OnsetDelayTable:
    """Delay (seconds) from note-on to audible onset, on a pitch x velocity grid."""

    pitches: NDArray[np.float64]
    velocities: NDArray[np.float64]
    delays: NDArray[np.float64]
    """Shape ``(len(pitches), len(velocities))``; no missing values."""
    meta: dict[str, object]

    def __post_init__(self) -> None:
        if self.delays.shape != (len(self.pitches), len(self.velocities)):
            msg = "delays must have shape (len(pitches), len(velocities))"
            raise ValueError(msg)
        if not np.all(np.isfinite(self.delays)):
            msg = "delays must be finite; fill gaps before building the table"
            raise ValueError(msg)

    def __call__(self, pitch: ArrayLike, velocity: ArrayLike) -> NDArray[np.float64]:
        """Interpolated delays; pitch and velocity are clipped to the measured range."""
        p = np.clip(np.asarray(pitch, dtype=np.float64), self.pitches[0], self.pitches[-1])
        v = np.clip(np.asarray(velocity, dtype=np.float64), self.velocities[0], self.velocities[-1])
        interp = RegularGridInterpolator((self.pitches, self.velocities), self.delays)
        return interp(np.stack(np.broadcast_arrays(p, v), axis=-1))

    def save(self, path: Path) -> None:
        """Write the table as JSON."""
        path.write_text(
            json.dumps(
                {
                    "pitches": self.pitches.tolist(),
                    "velocities": self.velocities.tolist(),
                    "delays_s": self.delays.tolist(),
                    "meta": self.meta,
                },
                indent=1,
            )
        )

    @classmethod
    def load(cls, path: Path) -> OnsetDelayTable:
        """Read a table written by :meth:`save`."""
        data = json.loads(path.read_text())
        return cls(
            np.asarray(data["pitches"], dtype=np.float64),
            np.asarray(data["velocities"], dtype=np.float64),
            np.asarray(data["delays_s"], dtype=np.float64),
            dict(data.get("meta", {})),
        )


def _fill_row(row: NDArray[np.float64]) -> None:
    """In place: replace non-finite entries by the nearest finite one."""
    ok = np.flatnonzero(np.isfinite(row))
    if 0 < len(ok) < len(row):
        missing = np.flatnonzero(~np.isfinite(row))
        row[missing] = row[ok[np.abs(missing[:, None] - ok[None, :]).argmin(axis=1)]]


def _fill_gaps(delays: NDArray[np.float64]) -> NDArray[np.float64]:
    """Fill unmeasurable points from the nearest velocity, then the nearest pitch."""
    out = delays.copy()
    for i in range(out.shape[0]):
        _fill_row(out[i, :])
    for j in range(out.shape[1]):
        _fill_row(out[:, j])
    if not np.all(np.isfinite(out)):
        msg = "no note was loud enough to measure; check the renderer's gain"
        raise RuntimeError(msg)
    return out


def onset_envelope(audio: NDArray[np.floating], sample_rate: int) -> NDArray[np.float64]:
    """1 ms peak envelope used for onset timing."""
    return maximum_filter1d(
        np.abs(np.asarray(audio, dtype=np.float64)), max(1, sample_rate // 1000)
    )


def note_onset_delay(
    audio: NDArray[np.floating],
    sample_rate: int,
    note_on_s: float,
    *,
    threshold_db: float = ONSET_THRESHOLD_DB,
    min_peak_dbfs: float = MIN_PEAK_DBFS,
    envelope: NDArray[np.float64] | None = None,
) -> float:
    """Delay of one isolated note's audible onset after ``note_on_s`` (``nan`` if too quiet).

    Uses a 1 ms peak envelope (pass ``envelope`` from :func:`onset_envelope` to reuse it
    for many notes); the note's peak is searched in the first 250 ms.
    """
    env = onset_envelope(audio, sample_rate) if envelope is None else envelope
    start = max(0, round((note_on_s - 0.005) * sample_rate))
    stop = round((note_on_s + _PEAK_WINDOW_S) * sample_rate)
    window = env[start:stop]
    if not len(window):
        return float("nan")
    peak = float(window.max())
    if peak <= 10 ** (min_peak_dbfs / 20):
        return float("nan")
    level = peak * 10 ** (threshold_db / 20)
    if window[0] >= level:  # still ringing from something earlier
        return float("nan")
    first = int(np.argmax(window >= level))
    return (start + first) / sample_rate - note_on_s


def measure_onset_delays(
    renderer: Renderer,
    sample_rate: int = 44_100,
    *,
    pitches: tuple[int, ...] = DEFAULT_PITCHES,
    velocities: tuple[int, ...] = DEFAULT_VELOCITIES,
    meta: Mapping[str, object] | None = None,
) -> OnsetDelayTable:
    """Render isolated notes on a pitch x velocity grid and time their onsets.

    All notes go into one render (one second apart), so a large SoundFont is loaded once.
    The renderer must not compensate onsets itself while being measured.
    """
    grid = [(p, v) for p in pitches for v in velocities]
    onsets = _SPACING_S * (1 + np.arange(len(grid)))
    notes = np.array(
        [(t, t + _HOLD_S, p, v) for t, (p, v) in zip(onsets, grid, strict=True)],
        dtype=np.float64,
    )
    audio = renderer.render(notes, sample_rate)
    env = onset_envelope(audio, sample_rate)
    delays = np.array([note_onset_delay(audio, sample_rate, t, envelope=env) for t in onsets])
    table = _fill_gaps(delays.reshape(len(pitches), len(velocities)))
    return OnsetDelayTable(
        np.asarray(pitches, dtype=np.float64),
        np.asarray(velocities, dtype=np.float64),
        table,
        {
            "threshold_db": ONSET_THRESHOLD_DB,
            "sample_rate": sample_rate,
            "n_unmeasurable": int(np.sum(~np.isfinite(delays))),
            **(meta or {}),
        },
    )
