"""Plan which passages of a score get played, in which order, as in a practice session."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from recordtime.score import Score
    from recordtime.simulate.config import PracticeConfig


@dataclass(frozen=True, slots=True)
class Passage:
    """One stretch of continuous playing."""

    start: float
    """Score position where playing starts (an event onset), in quarters."""
    end: float
    """Score position where playing stops, in quarters (exclusive for note onsets)."""
    tempo_scale: float = 1.0
    """Multiplier on the base tempo, < 1 for slow practice."""
    pause_before_s: float = 0.0
    """Silence before this passage starts."""


def _snap_to_event(positions: np.ndarray, target: float) -> float:
    """Latest event position at or before ``target`` (players restart at a note)."""
    i = int(np.searchsorted(positions, target + 1e-9, side="right")) - 1
    return float(positions[max(i, 0)])


def plan_passages(score: Score, config: PracticeConfig, rng: np.random.Generator) -> list[Passage]:
    """Split a score into the passages a performer plays.

    In ``performance`` mode this is the whole score. In ``practice`` mode the performer
    plays passages of random length, stops, and restarts a little earlier (or sometimes
    later), with pauses in between and some passages played slowly, until the end of the
    score is reached or ``max_passages`` is hit.
    """
    events = score.event_positions
    if not len(events):
        return []
    first, score_end = float(events[0]), score.end
    if config.mode == "performance":
        return [Passage(first, score_end)]

    passages: list[Passage] = []
    start = first
    for _ in range(config.max_passages):
        length = max(config.min_passage, rng.exponential(config.mean_passage))
        end = min(start + length, score_end)
        scale = rng.uniform(*config.slow_scale) if rng.random() < config.p_slow else 1.0
        pause = rng.uniform(*config.pause_s) if passages else 0.0
        passages.append(Passage(start, end, scale, pause))
        if end >= score_end:
            break
        if rng.random() < config.p_skip_forward:
            target = end + rng.uniform(*config.skip_forward)
            if target >= events[-1]:
                break
        else:
            target = end - rng.uniform(*config.jump_back)
        start = _snap_to_event(events, max(target, first))
    return passages
