"""Turn the follower's output into commands for the stretcher.

The follower reports where the soloist is (score position in quarters) and how fast
they play (QPM). Through the :class:`~recordtime.accompany.align.BarMap` that becomes
a target time in the accompaniment recording and a playback rate: the soloist's tempo
over the recording's tempo at that spot. Small position errors are closed by nudging
the rate for a while; only large ones (a restart or a jump) seek.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from recordtime.accompany.align import BarMap


@dataclass(frozen=True)
class SteerConfig:
    """How hard to chase the soloist."""

    seek_threshold: float = 1.0
    """Seek when the recording is off by more than this (seconds of recording)."""
    horizon: float = 2.0
    """Close smaller errors over about this many seconds."""
    max_correction: float = 0.25
    """The rate may differ from the soloist's tempo by at most this fraction."""
    latency: float = 0.0
    """Seconds until a command is heard (e.g. ``stretcher.latency / sample_rate``);
    seeks aim this much ahead."""


@dataclass(frozen=True)
class Command:
    """What the stretcher should do now."""

    rate: float
    """Playback rate (recording seconds per second)."""
    seek: float | None
    """Recording time to jump to, in seconds, or ``None`` to keep playing."""
    target: float
    """Recording time matching the soloist now, in seconds."""
    error: float
    """``target`` minus what is heard, in seconds."""


class Steer:
    """Map follower output (quarters, QPM) to recording time and playback rate.

    Args:
        bar_map: Bar map of the recording.
        config: Chasing settings.
    """

    def __init__(self, bar_map: BarMap, config: SteerConfig | None = None) -> None:
        self.config = config or SteerConfig()
        self._pos = np.array([b.position for b in bar_map.bars], dtype=np.float64)
        self._start = np.array([b.start for b in bar_map.bars], dtype=np.float64)
        last = bar_map.bars[-1].qpm
        spq = np.diff(self._start) / np.diff(self._pos)
        tail = 60.0 / last if last else (spq[-1] if len(spq) else 0.5)
        self._spq = np.r_[spq, tail]
        """Recording seconds per quarter in each bar."""

    def seconds_at(self, position: float) -> float:
        """Recording time of a score position (quarters)."""
        i = self._bar(position)
        return float(self._start[i] + (position - self._pos[i]) * self._spq[i])

    def seconds_per_quarter(self, position: float) -> float:
        """Recording tempo at a score position, as seconds per quarter."""
        return float(self._spq[self._bar(position)])

    def update(self, position: float, qpm: float, heard: float) -> Command:
        """Command for the stretcher.

        Args:
            position: Soloist's score position, in quarters.
            qpm: Soloist's tempo.
            heard: Recording time being heard now (``stretcher.position / sample_rate``).
        """
        cfg = self.config
        base = qpm / 60.0 * self.seconds_per_quarter(position)
        target = self.seconds_at(position)
        error = target - heard
        if abs(error) > cfg.seek_threshold:
            return Command(base, target + base * cfg.latency, target, error)
        lo, hi = base * (1 - cfg.max_correction), base * (1 + cfg.max_correction)
        rate = float(np.clip(base + error / cfg.horizon, lo, hi))
        return Command(rate, None, target, error)

    def _bar(self, position: float) -> int:
        return int(np.clip(np.searchsorted(self._pos, position, side="right") - 1, 0, None))
