"""Symbolic score model: notes and onset events, positioned in quarter notes."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

#: Onsets closer than this (in quarters) are merged into one score event (a chord).
DEFAULT_EVENT_TOLERANCE = 1e-3


@dataclass(frozen=True, slots=True)
class ScoreEvent:
    """All notes of the score that start at the same position (a chord or single note)."""

    position: float
    """Onset in quarters."""
    pitches: tuple[int, ...]
    """MIDI pitches sounding from this onset, sorted ascending."""
    note_indices: tuple[int, ...]
    """Indices into :attr:`Score.pitch` and friends, in the same order as ``pitches``."""


@dataclass(frozen=True, eq=False)
class Score:
    """A monophonic-or-polyphonic score as flat, onset-sorted note arrays.

    Use :func:`load_score` to read MusicXML / MEI / MIDI, or :meth:`from_arrays` to
    build one directly (handy for tests and synthetic data).
    """

    onset: NDArray[np.float64]
    """Note onsets in quarters, sorted ascending."""
    duration: NDArray[np.float64]
    """Note durations in quarters."""
    pitch: NDArray[np.int16]
    """MIDI pitch per note."""
    name: str = ""
    event_tolerance: float = field(default=DEFAULT_EVENT_TOLERANCE, repr=False)

    def __post_init__(self) -> None:
        n = len(self.onset)
        if len(self.duration) != n or len(self.pitch) != n:
            msg = "onset, duration and pitch must have the same length"
            raise ValueError(msg)
        if n and np.any(np.diff(self.onset) < 0):
            msg = "onsets must be sorted; use Score.from_arrays to sort automatically"
            raise ValueError(msg)
        if np.any(self.duration < 0):
            msg = "durations must be non-negative"
            raise ValueError(msg)

    @classmethod
    def from_arrays(
        cls,
        onset: ArrayLike,
        duration: ArrayLike,
        pitch: ArrayLike,
        *,
        name: str = "",
    ) -> Score:
        """Build a score from unsorted note arrays (sorted by onset, then pitch)."""
        onset_arr = np.asarray(onset, dtype=np.float64)
        duration_arr = np.asarray(duration, dtype=np.float64)
        pitch_arr = np.asarray(pitch, dtype=np.int16)
        order = np.lexsort((pitch_arr, onset_arr))
        return cls(onset_arr[order], duration_arr[order], pitch_arr[order], name=name)

    def __len__(self) -> int:
        return len(self.onset)

    @property
    def end(self) -> float:
        """Position in quarters where the last note ends."""
        if not len(self):
            return 0.0
        return float(np.max(self.onset + self.duration))

    @cached_property
    def events(self) -> tuple[ScoreEvent, ...]:
        """Notes grouped into onset events, in score order."""
        if not len(self):
            return ()
        breaks = np.flatnonzero(np.diff(self.onset) > self.event_tolerance) + 1
        groups = np.split(np.arange(len(self)), breaks)
        return tuple(
            ScoreEvent(
                position=float(self.onset[g[0]]),
                pitches=tuple(int(p) for p in self.pitch[g]),
                note_indices=tuple(int(i) for i in g),
            )
            for g in groups
        )

    @cached_property
    def event_positions(self) -> NDArray[np.float64]:
        """Onset position of every event, in quarters."""
        return np.array([e.position for e in self.events], dtype=np.float64)

    @cached_property
    def event_bass(self) -> NDArray[np.int16]:
        """Lowest pitch sounding at each event, counting notes still held from earlier."""
        bass = np.full(len(self.events), np.iinfo(np.int16).max, dtype=np.int16)
        positions = self.event_positions
        first = np.searchsorted(positions, self.onset - self.event_tolerance, side="left")
        last = np.searchsorted(positions, self.onset + self.duration - self.event_tolerance)
        for i, j, pitch in zip(first, np.maximum(last, first + 1), self.pitch, strict=True):
            bass[i:j] = np.minimum(bass[i:j], pitch)
        return bass

    @cached_property
    def note_event_index(self) -> NDArray[np.intp]:
        """For every note, the index of the event it belongs to."""
        idx = np.empty(len(self), dtype=np.intp)
        for i, event in enumerate(self.events):
            idx[list(event.note_indices)] = i
        return idx

    def slice(self, start: float, end: float) -> Score:
        """Notes with ``start <= onset < end`` (positions unchanged)."""
        mask = (self.onset >= start) & (self.onset < end)
        return Score(
            self.onset[mask],
            self.duration[mask],
            self.pitch[mask],
            name=self.name,
            event_tolerance=self.event_tolerance,
        )


def load_score(path: str | Path) -> Score:
    """Load a score file (MusicXML, MEI, Humdrum, MIDI, ...) via partitura.

    Repeats are not unfolded; positions follow the written score order.
    """
    from recordtime._compat import import_partitura  # noqa: PLC0415  (slow import)

    pt = import_partitura()

    path = Path(path)
    with warnings.catch_warnings():
        # partitura announces each MIDI inference step ("pitch spelling", ...) as a warning
        warnings.filterwarnings("ignore", category=UserWarning, module=r"partitura\..*")
        loaded = pt.load_score(str(path))
    notes = loaded.note_array()
    return Score.from_arrays(
        notes["onset_quarter"],
        notes["duration_quarter"],
        notes["pitch"],
        name=path.stem,
    )
