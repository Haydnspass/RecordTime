"""Ground-truth score trajectories: where in the score a performer is at every moment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True, eq=False)
class Segment:
    """A stretch of continuous playing: score position increases monotonically with time.

    Between segments the performer is silent (stopped); a new segment may start anywhere
    in the score, which is how restarts and jumps are represented.
    """

    time: NDArray[np.float64]
    """Strictly increasing sample times in seconds."""
    position: NDArray[np.float64]
    """Non-decreasing score positions in quarters, one per sample time."""

    def __post_init__(self) -> None:
        if self.time.shape != self.position.shape or self.time.ndim != 1:
            msg = "time and position must be 1-D arrays of equal length"
            raise ValueError(msg)
        if len(self.time) < 2:
            msg = "a segment needs at least two samples"
            raise ValueError(msg)
        if np.any(np.diff(self.time) <= 0):
            msg = "segment times must be strictly increasing"
            raise ValueError(msg)
        if np.any(np.diff(self.position) < 0):
            msg = "segment positions must be non-decreasing"
            raise ValueError(msg)

    @property
    def start_time(self) -> float:
        """Time the segment starts, in seconds."""
        return float(self.time[0])

    @property
    def end_time(self) -> float:
        """Time the segment ends, in seconds."""
        return float(self.time[-1])

    @property
    def start_position(self) -> float:
        """Score position where playing (re)starts, in quarters."""
        return float(self.position[0])

    @property
    def end_position(self) -> float:
        """Score position where playing stops, in quarters."""
        return float(self.position[-1])


@dataclass(frozen=True, eq=False)
class Trajectory:
    """Ordered, non-overlapping segments of playing."""

    segments: tuple[Segment, ...]

    def __post_init__(self) -> None:
        for a, b in zip(self.segments, self.segments[1:], strict=False):
            if b.start_time < a.end_time:
                msg = "segments must be ordered in time and must not overlap"
                raise ValueError(msg)

    @property
    def duration(self) -> float:
        """Time of the end of the last segment, in seconds."""
        return self.segments[-1].end_time if self.segments else 0.0

    def segment_index(self, t: ArrayLike) -> NDArray[np.intp]:
        """Index of the segment active at each time, or ``-1`` while not playing."""
        t_arr = np.atleast_1d(np.asarray(t, dtype=np.float64))
        out = np.full(t_arr.shape, -1, dtype=np.intp)
        for k, seg in enumerate(self.segments):
            out[(t_arr >= seg.start_time) & (t_arr <= seg.end_time)] = k
        return out

    def position_at(self, t: ArrayLike) -> NDArray[np.float64]:
        """Score position (quarters) at each time; ``nan`` while not playing."""
        t_arr = np.atleast_1d(np.asarray(t, dtype=np.float64))
        out = np.full(t_arr.shape, np.nan)
        active = self.segment_index(t_arr)
        for k, s in enumerate(self.segments):
            mask = active == k
            out[mask] = np.interp(t_arr[mask], s.time, s.position)
        return out

    def tempo_at(self, t: ArrayLike) -> NDArray[np.float64]:
        """Local tempo in quarters per second at each time; ``nan`` while not playing."""
        t_arr = np.atleast_1d(np.asarray(t, dtype=np.float64))
        out = np.full(t_arr.shape, np.nan)
        active = self.segment_index(t_arr)
        for k, s in enumerate(self.segments):
            mask = active == k
            slope = np.diff(s.position) / np.diff(s.time)
            j = np.searchsorted(s.time, t_arr[mask], side="right") - 1
            out[mask] = slope[np.clip(j, 0, len(slope) - 1)]
        return out

    def to_arrays(self) -> dict[str, NDArray[np.float64] | NDArray[np.intp]]:
        """Flatten into arrays (``time``, ``position``, ``segment``) for saving with numpy."""
        return {
            "time": np.concatenate([s.time for s in self.segments]),
            "position": np.concatenate([s.position for s in self.segments]),
            "segment": np.concatenate(
                [np.full(len(s.time), k, dtype=np.intp) for k, s in enumerate(self.segments)]
            ),
        }

    @classmethod
    def from_arrays(cls, time: ArrayLike, position: ArrayLike, segment: ArrayLike) -> Trajectory:
        """Inverse of :meth:`to_arrays`."""
        time_arr = np.asarray(time, dtype=np.float64)
        pos_arr = np.asarray(position, dtype=np.float64)
        seg_arr = np.asarray(segment)
        return cls(
            tuple(
                Segment(time_arr[seg_arr == k], pos_arr[seg_arr == k]) for k in np.unique(seg_arr)
            )
        )
