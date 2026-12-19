"""Map a score position and tempo to a place and rate in the accompaniment recording.

A thin adapter between the score-domain accompaniment controller (which decides where
the accompaniment should be, in quarters, and how fast, in quarters per second) and
the :class:`~recordtime.accompany.stretch.Stretcher` (which plays the recording). It
holds no state: through the :class:`~recordtime.accompany.align.BarMap` it turns
position ``q`` into recording seconds and tempo ``qps`` into a stretch rate
``qps / recording_qps(q)``. All methods take scalars or arrays.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

    from recordtime.accompany.align import BarMap


class Steer:
    """Score position and tempo to recording time and stretch rate, via a bar map.

    Within a bar the recording is taken to run at a steady tempo. Bars the recording
    skips (cuts) last no time: positions in them map to the jump, and their tempo is
    infinite, so the rate there is 0 (the stretcher holds at its minimum rate).

    Args:
        bar_map: Bar map of the recording.
    """

    def __init__(self, bar_map: BarMap) -> None:
        self._pos = np.array([b.position for b in bar_map.bars], dtype=np.float64)
        self._start = np.array([b.start for b in bar_map.bars], dtype=np.float64)
        last = bar_map.bars[-1].qpm
        spq = np.diff(self._start) / np.diff(self._pos)
        tail = 60.0 / last if last else (spq[-1] if len(spq) else 0.5)
        self._spq = np.r_[spq, tail]
        """Recording seconds per quarter in each bar."""

    def source_seconds(self, position: ArrayLike) -> NDArray[np.float64]:
        """Recording time of score positions (quarters)."""
        q = np.asarray(position, dtype=np.float64)
        i = self._bar(q)
        return self._start[i] + (q - self._pos[i]) * self._spq[i]

    def recording_qps(self, position: ArrayLike) -> NDArray[np.float64]:
        """Tempo of the recording at score positions, in quarters per second."""
        spq = self._spq[self._bar(np.asarray(position, dtype=np.float64))]
        with np.errstate(divide="ignore"):
            return 1.0 / spq

    def rate(self, position: ArrayLike, qps: ArrayLike) -> NDArray[np.float64]:
        """Stretch rate that plays the recording at ``qps`` around ``position``."""
        spq = self._spq[self._bar(np.asarray(position, dtype=np.float64))]
        return np.asarray(qps, dtype=np.float64) * spq

    def _bar(self, q: NDArray[np.float64]) -> NDArray[np.intp]:
        return np.clip(np.searchsorted(self._pos, q, side="right") - 1, 0, None)
