"""A naive sequential follower: a floor that any real follower must beat."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from recordtime.midi import read_midi_notes
from recordtime.score import load_score

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray


def run_sequential(
    score_file: Path,
    performance_file: Path,
    *,
    chord_window_s: float = 0.05,
    qpm: float | None = None,
    soundfont: Path | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Assume every performed chord is the next score event.

    Onsets closer than ``chord_window_s`` count as one chord. There is no pitch matching
    at all, so missed, extra and wrong notes and every jump throw it off for good.
    ``qpm`` and ``soundfont`` are accepted for a uniform follower interface and ignored.

    Returns:
        ``(report_times, report_positions)`` as for any follower.
    """
    del qpm, soundfont
    score = load_score(score_file)
    onsets = np.sort(read_midi_notes(performance_file)[:, 0])
    if not len(onsets):
        return np.zeros(0), np.zeros(0)
    starts = onsets[np.concatenate([[True], np.diff(onsets) > chord_window_s])]
    positions = score.event_positions
    n = min(len(starts), len(positions))
    times = np.concatenate([starts[:n], starts[n:]])
    reported = np.concatenate([positions[:n], np.full(len(starts) - n, positions[-1])])
    return times, reported
