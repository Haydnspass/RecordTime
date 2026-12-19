"""Structured playing mistakes: difficulty, incomplete chords, fumbles and corrections."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from recordtime.score import Score
    from recordtime.simulate.config import ErrorConfig
    from recordtime.simulate.practice import Passage

_DENSITY_WINDOW_Q = 1.0


def note_density(score: Score) -> NDArray[np.float64]:
    """Notes per quarter around each note (score onsets within +-1 quarter)."""
    on = score.onset
    lo = np.searchsorted(on, on - _DENSITY_WINDOW_Q, side="left")
    hi = np.searchsorted(on, on + _DENSITY_WINDOW_Q, side="left")
    return (hi - lo) / (2 * _DENSITY_WINDOW_Q)


def difficulty(density: NDArray[np.float64], qps: float, err: ErrorConfig) -> NDArray[np.float64]:
    """Mistake-rate multiplier from notes per second at the played tempo."""
    if err.difficulty_exponent == 0:
        return np.ones_like(density)
    nps = np.maximum(density * qps, 1e-6)
    return np.clip((nps / err.difficulty_ref_nps) ** err.difficulty_exponent, *err.difficulty_clip)


def plan_mistakes(
    score: Score,
    notes: NDArray[np.intp],
    factor: NDArray[np.float64],
    err: ErrorConfig,
    rng: np.random.Generator,
    *,
    forced_wrong_events: frozenset[int] = frozenset(),
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Which of ``notes`` (score note indices, onset-sorted) are missed or wrong.

    ``factor`` is the per-note difficulty multiplier. Events in ``forced_wrong_events``
    get one wrong note (if none of their notes is wrong already).
    """
    n = len(notes)
    p = np.minimum(factor, 1 / max(err.p_miss + err.p_wrong, 1e-9))
    miss = rng.random(n) < err.p_miss * p
    wrong = rng.random(n) < err.p_wrong * p
    events = score.note_event_index[notes]
    event_ids, first = np.unique(events, return_index=True)
    event_factor = factor[first]

    # Incomplete chords: drop inner voices first.
    for e, f in zip(event_ids, event_factor, strict=True):
        members = np.flatnonzero(events == e)
        if len(members) < 3 or rng.random() >= min(err.p_chord_incomplete * f, 1.0):
            continue
        by_pitch = members[np.argsort(score.pitch[notes[members]])]
        inner = by_pitch[1:-1]
        k = int(rng.integers(1, min(err.chord_drop_max, len(inner)) + 1))
        miss[rng.choice(inner, size=k, replace=False)] = True

    # Fumbles: bursts of consecutive events with many misses and wrong notes.
    fumbled = np.zeros(len(event_ids), dtype=bool)
    for k, f in enumerate(event_factor):
        if rng.random() < min(err.p_fumble * f, 1.0):
            length = int(rng.integers(err.fumble_events[0], err.fumble_events[1] + 1))
            fumbled[k : k + length] = True
    in_fumble = np.isin(events, event_ids[fumbled])
    miss |= in_fumble & (rng.random(n) < err.fumble_p_miss)
    wrong |= in_fumble & (rng.random(n) < err.fumble_p_wrong)

    # The cause of a correction: a wrong note in the event before it.
    for e in forced_wrong_events:
        members = np.flatnonzero((events == e) & ~miss)
        if len(members) and not wrong[members].any():
            wrong[rng.choice(members)] = True
    wrong &= ~miss
    return miss, wrong


def insert_corrections(
    score: Score,
    passage: Passage,
    factor_at_event: NDArray[np.float64],
    err: ErrorConfig,
    rng: np.random.Generator,
) -> tuple[list[Passage], set[int]]:
    """Split a passage where the player stops and replays a few events.

    Returns the pieces (the first keeps the passage's pause) and the score events whose
    wrong note caused a correction.
    """
    positions = score.event_positions
    ids = np.flatnonzero((positions >= passage.start) & (positions < passage.end))
    pieces: list[Passage] = []
    forced: set[int] = set()
    start = passage.start
    pause = passage.pause_before_s
    for j in range(1, len(ids) - 1):  # never at the first or last event
        e = int(ids[j])
        if positions[e] <= start or rng.random() >= min(err.p_correction * factor_at_event[e], 1.0):
            continue
        pieces.append(
            replace(passage, start=start, end=float(positions[e + 1]), pause_before_s=pause)
        )
        if rng.random() < err.p_wrong_before_correction:
            forced.add(e)
        back = int(rng.integers(err.correction_back[0], err.correction_back[1] + 1))
        first_allowed = int(np.searchsorted(positions, start))
        start = float(positions[max(e - back, first_allowed)])
        pause = float(rng.uniform(*err.correction_pause_s))
    pieces.append(replace(passage, start=start, pause_before_s=pause))
    return pieces, forced
