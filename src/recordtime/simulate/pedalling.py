"""Generate sustain pedal events for a simulated passage."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from recordtime.score import Score
    from recordtime.simulate.config import PedalConfig

_MIN_DOWN_S = 0.02


class _Timing(Protocol):
    def time(self, q: NDArray[np.float64]) -> NDArray[np.float64]: ...


def plan_pedal(
    score: Score,
    event_ids: NDArray[np.intp],
    timing: _Timing,
    config: PedalConfig,
    rng: np.random.Generator,
    *,
    end_time: float,
) -> list[tuple[float, int]]:
    """Pedal events ``(time, cc_value)`` for one passage, ending with the pedal up.

    The pedal goes down just after the first event, is changed (lifted and pressed again)
    just after events where the bass note changes or the pedal has been held for too
    long, and is lifted when the passage stops at ``end_time``.
    """
    if not len(event_ids) or rng.random() >= config.p_pedal:
        return []
    max_hold = float(rng.uniform(*config.max_hold))
    positions = score.event_positions[event_ids]
    times = timing.time(positions)
    bass = score.event_bass[event_ids]

    last_down = float(times[0] + rng.uniform(*config.lift_delay_s))
    events: list[tuple[float, int]] = [(last_down, 127)]
    last_change = float(positions[0])
    for k in range(1, len(event_ids)):
        bass_changed = bass[k] != bass[k - 1] and rng.random() < config.p_change_on_bass
        if not (bass_changed or positions[k] - last_change >= max_hold):
            continue
        up = float(times[k] + rng.uniform(*config.lift_delay_s))
        if up + config.lift_duration_s[1] >= end_time:
            break  # the passage stops before this change could finish
        if up <= last_down + _MIN_DOWN_S:
            continue  # previous change is still in progress
        down = up + float(rng.uniform(*config.lift_duration_s))
        events += [(up, 0), (down, 127)]
        last_down, last_change = down, float(positions[k])
    events.append((max(end_time, last_down + _MIN_DOWN_S), 0))
    return events
