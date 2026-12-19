"""Repeated passages in a score, and educated guesses when a restart is ambiguous.

During continuous playing a follower knows which occurrence of a repeated passage it is
in. After a jump it does not: the first notes after a restart may match several places in
the score. This module finds those places up front (:func:`repeated_sections`,
:func:`equivalent_events`) and ranks them by how practising players usually restart
(:func:`restart_prior`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike, NDArray

    from recordtime.score import Score


@dataclass(frozen=True)
class RepeatedSection:
    """Two stretches of the score whose chords (exact pitches) are identical."""

    first: int
    """Index of the first event of the earlier occurrence."""
    second: int
    """Index of the first event of the later occurrence."""
    n_events: int
    first_span: tuple[float, float]
    """Score positions (quarters) covered by the earlier occurrence."""
    second_span: tuple[float, float]

    @property
    def quarters(self) -> float:
        """Length of the repeated stretch in quarters."""
        return self.first_span[1] - self.first_span[0]


def event_ids(score: Score) -> NDArray[np.int64]:
    """An integer per event; equal ids mean the same set of pitches."""
    keys = [tuple(sorted(e.pitches)) for e in score.events]
    lookup: dict[tuple[int, ...], int] = {}
    return np.array([lookup.setdefault(k, len(lookup)) for k in keys], dtype=np.int64)


def _event_end(score: Score, k: int) -> float:
    positions = score.event_positions
    return float(positions[k + 1]) if k + 1 < len(positions) else float(score.end)


def repeated_sections(
    score: Score, *, min_events: int = 8, min_quarters: float = 4.0
) -> list[RepeatedSection]:
    """All maximal repeats of at least ``min_events`` events and ``min_quarters``.

    A repeat is maximal when it cannot be extended at either end. Overlapping
    occurrences (a passage repeated immediately, e.g. a repeated bar) are included.
    """
    ids = event_ids(score)
    positions = score.event_positions
    n = len(ids)
    out = []
    for d in range(1, n):
        equal = ids[:-d] == ids[d:]
        if not equal.any():
            continue
        # runs of True along this diagonal
        padded = np.concatenate([[False], equal, [False]])
        edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
        for run_start, run_stop in zip(edges[::2], edges[1::2], strict=True):
            start, length = int(run_start), int(run_stop - run_start)
            if length < min_events:
                continue
            first_span = (float(positions[start]), _event_end(score, start + length - 1))
            if first_span[1] - first_span[0] < min_quarters:
                continue
            second_span = (float(positions[start + d]), _event_end(score, start + d + length - 1))
            out.append(RepeatedSection(int(start), int(start + d), length, first_span, second_span))
    return sorted(out, key=lambda r: (r.first, r.second))


def equivalent_events(score: Score, event: int, *, context: int = 4) -> NDArray[np.intp]:
    """Events that sound the same as ``event`` given the ``context`` events before it.

    Includes ``event`` itself. If the result has more than one entry, a follower that has
    only heard those ``context`` events cannot tell the positions apart.
    """
    ids = event_ids(score)
    c = min(context, event + 1)
    window = ids[event - c + 1 : event + 1]
    candidates = np.flatnonzero(ids == ids[event])
    keep = [j for j in candidates if j >= c - 1 and np.array_equal(ids[j - c + 1 : j + 1], window)]
    return np.array(keep, dtype=np.intp)


def context_signatures(score: Score, *, context: int = 4) -> NDArray[np.int64]:
    """An id per event for its last ``context`` events; equal ids sound the same.

    Events with fewer than ``context`` predecessors get unique ids.
    """
    ids = event_ids(score)
    n = len(ids)
    out = -1 - np.arange(n, dtype=np.int64)  # unique negatives by default
    if n >= context:
        windows = np.lib.stride_tricks.sliding_window_view(ids, context)
        _, inverse = np.unique(windows, axis=0, return_inverse=True)
        out[context - 1 :] = inverse.ravel()
    return out


def ambiguous_events(score: Score, *, context: int = 4) -> NDArray[np.bool_]:
    """Which events have a look-alike elsewhere, given ``context`` events before them."""
    ids = event_ids(score)
    n = len(ids)
    if n < context:
        return np.zeros(n, dtype=bool)
    # hash each window of `context` ids; equal windows give equal rows
    windows = np.lib.stride_tricks.sliding_window_view(ids, context)
    _, inverse, counts = np.unique(windows, axis=0, return_inverse=True, return_counts=True)
    out = np.zeros(n, dtype=bool)
    out[context - 1 :] = counts[inverse.ravel()] > 1
    return out


def phrase_starts(score: Score, *, gap_factor: float = 1.5) -> NDArray[np.bool_]:
    """Events that likely begin a phrase: after a rest or after a long held event.

    An event starts a phrase if the time since the previous event is at least
    ``gap_factor`` times the median gap around it, or if nothing sounds just before it.
    """
    positions = score.event_positions
    n = len(positions)
    out = np.zeros(n, dtype=bool)
    if n == 0:
        return out
    out[0] = True
    gaps = np.diff(positions)
    for k in range(1, n):
        local = gaps[max(0, k - 5) : k + 4]
        if gaps[k - 1] >= gap_factor * float(np.median(local)):
            out[k] = True
    # rests: no note still sounding when the event starts
    ends = score.onset + score.duration
    latest_end = np.maximum.accumulate(ends)
    first_note = np.searchsorted(score.onset, positions, side="left")
    prev_end = np.where(first_note > 0, latest_end[np.maximum(first_note - 1, 0)], -np.inf)
    out |= prev_end < positions - 1e-6
    return out


def restart_prior(
    score: Score,
    candidates: ArrayLike,
    *,
    last_position: float | None,
    recent_starts: Sequence[float] = (),
    back_scale_q: float = 16.0,
    forward_scale_q: float = 4.0,
    p_far: float = 0.05,
    recent_weight: float = 2.0,
    phrase_weight: float = 2.0,
) -> NDArray[np.float64]:
    """Probability of each candidate restart position, from how players practise.

    Args:
        score: The score.
        candidates: Candidate positions (quarters), e.g. the occurrences of a repeat.
        last_position: Where the player stopped (``None`` at the start of a session).
        recent_starts: Positions the player restarted from earlier in the session.
        back_scale_q: Typical distance of going back, in quarters.
        forward_scale_q: Typical distance of skipping forward (rarer, shorter).
        p_far: Floor for restarts far from the stopping point.
        recent_weight: Extra weight for restarting where the player restarted recently.
        phrase_weight: Extra weight for phrase beginnings.

    Returns:
        Probabilities over ``candidates`` (summing to one).
    """
    q = np.atleast_1d(np.asarray(candidates, dtype=np.float64))
    if not len(q):
        return q
    if last_position is None:
        w = np.ones_like(q)
    else:
        back = last_position - q
        near = np.where(
            back >= 0, np.exp(-back / back_scale_q), np.exp(back / forward_scale_q) * 0.5
        )
        w = near + p_far
    for start in recent_starts:
        w *= 1 + (recent_weight - 1) * np.exp(-np.abs(q - start) / 2.0)
    starts = phrase_starts(score)
    k = np.clip(np.searchsorted(score.event_positions, q - 1e-9), 0, len(starts) - 1)
    w *= np.where(starts[k] & np.isclose(score.event_positions[k], q), phrase_weight, 1.0)
    return w / w.sum()
