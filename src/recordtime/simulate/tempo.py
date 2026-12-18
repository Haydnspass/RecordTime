"""Tempo curves and the mapping from score position to performance time."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

    from recordtime.simulate.config import TempoConfig


def sample_tempo_curve(
    start: float,
    end: float,
    base_qps: float,
    config: TempoConfig,
    rng: np.random.Generator,
    *,
    score_end: float | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Sample a smooth tempo curve between two score positions.

    Log-tempo follows an Ornstein-Uhlenbeck process over score position, so rubato is
    smooth and mean-reverting. If ``score_end`` lies within the range, a final
    ritardando is applied towards it.

    Args:
        start: First score position (quarters).
        end: Last score position (quarters); must be greater than ``start``.
        base_qps: Mean tempo in quarters per second.
        config: Rubato and ritardando parameters.
        rng: Random generator.
        score_end: Position where the piece ends, for the final ritardando.

    Returns:
        ``(positions, qps)``: grid positions (including both ends) and tempo in
        quarters per second at each.
    """
    if end <= start:
        msg = f"end ({end}) must be greater than start ({start})"
        raise ValueError(msg)
    n = max(2, int(np.ceil((end - start) / config.grid)) + 1)
    positions = np.linspace(start, end, n)
    step = positions[1] - positions[0]

    a = np.exp(-step / config.rubato_length)
    noise = rng.standard_normal(n) * config.rubato_sigma * np.sqrt(1 - a * a)
    log_dev = np.empty(n)
    log_dev[0] = rng.standard_normal() * config.rubato_sigma
    for i in range(1, n):
        log_dev[i] = a * log_dev[i - 1] + noise[i]

    qps = base_qps * np.exp(log_dev)
    if score_end is not None and config.final_ritardando > 0:
        rit_start = score_end - config.ritardando_length
        progress = np.clip((positions - rit_start) / config.ritardando_length, 0.0, 1.0)
        qps *= 1.0 - config.final_ritardando * progress**2
    return positions, qps


def position_to_time(positions: ArrayLike, qps: ArrayLike) -> NDArray[np.float64]:
    """Integrate a tempo curve: time (s, starting at 0) at which each grid position is reached.

    Uses the trapezoidal rule on seconds-per-quarter, which is exact for piecewise-linear
    inverse tempo.
    """
    pos = np.asarray(positions, dtype=np.float64)
    spq = 1.0 / np.asarray(qps, dtype=np.float64)
    dt = np.diff(pos) * 0.5 * (spq[1:] + spq[:-1])
    return np.concatenate([[0.0], np.cumsum(dt)])
