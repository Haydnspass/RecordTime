"""Metrics for score followers against a ground-truth trajectory.

A follower reports ``(time, position)`` pairs while it runs. We evaluate it causally: at
any evaluation time we use the latest report made at or before that time, so a slow
follower is penalized for its latency.

Position errors in quarters are converted to seconds with the local ground-truth tempo,
which makes errors comparable across slow and fast passages (``50 ms`` means the same to
an accompanist whatever the tempo).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

    from recordtime.trajectory import Trajectory

DEFAULT_THRESHOLDS_S = (0.05, 0.1, 0.3)


@dataclass(frozen=True)
class FollowerReport:
    """Summary of how well a follower tracked one performance."""

    n_eval: int
    """Number of evaluation instants (ground-truth note onsets or a regular grid)."""
    abs_error_s: NDArray[np.float64] = field(repr=False)
    """Absolute error at each evaluation instant, in seconds."""
    within: dict[float, float]
    """Fraction of evaluation instants with error below each threshold (seconds)."""
    median_error_s: float
    mean_error_s: float
    recovery_s: NDArray[np.float64] = field(repr=False)
    """Per restart/jump (every segment after the first): time until the follower is back
    within ``recovery_threshold_s`` and stays there for ``recovery_hold_s``; ``inf`` if
    never."""

    @property
    def median_recovery_s(self) -> float:
        """Median recovery time over all restarts (``nan`` without restarts)."""
        return float(np.median(self.recovery_s)) if len(self.recovery_s) else float("nan")

    def summary(self) -> dict[str, float]:
        """Flat dict of scalar metrics, for logging and tables."""
        out = {
            "n_eval": float(self.n_eval),
            "median_error_ms": 1e3 * self.median_error_s,
            "mean_error_ms": 1e3 * self.mean_error_s,
            "median_recovery_s": self.median_recovery_s,
        }
        out.update({f"within_{round(t * 1e3)}ms": v for t, v in self.within.items()})
        return out


def latest_report(
    report_times: ArrayLike, report_positions: ArrayLike, t: ArrayLike
) -> NDArray[np.float64]:
    """Position the follower had reported at each time ``t`` (``nan`` before its first report)."""
    rt = np.asarray(report_times, dtype=np.float64)
    rp = np.asarray(report_positions, dtype=np.float64)
    t_arr = np.atleast_1d(np.asarray(t, dtype=np.float64))
    idx = np.searchsorted(rt, t_arr, side="right") - 1
    out = np.full(t_arr.shape, np.nan)
    valid = idx >= 0
    out[valid] = rp[idx[valid]]
    return out


def error_seconds(
    truth: Trajectory,
    report_times: ArrayLike,
    report_positions: ArrayLike,
    eval_times: ArrayLike,
) -> NDArray[np.float64]:
    """Absolute follower error in seconds at each evaluation time (``nan`` if not playing).

    Before the follower's first report the error is ``inf``.
    """
    t = np.atleast_1d(np.asarray(eval_times, dtype=np.float64))
    true_pos = truth.position_at(t)
    qps = truth.tempo_at(t)
    pred = latest_report(report_times, report_positions, t)
    err = np.abs(pred - true_pos) / np.maximum(qps, 1e-6)
    err[np.isnan(pred) & ~np.isnan(true_pos)] = np.inf
    return err


def _recovery_times(
    truth: Trajectory,
    *,
    report_times: NDArray[np.float64],
    report_positions: NDArray[np.float64],
    threshold_s: float,
    hold_s: float,
    step_s: float,
) -> NDArray[np.float64]:
    out = []
    for seg in truth.segments[1:]:
        grid = np.arange(seg.start_time, seg.end_time, step_s)
        ok = error_seconds(truth, report_times, report_positions, grid) <= threshold_s
        hold = max(1, round(hold_s / step_s))
        recovered = np.inf
        # First index from which ``hold`` consecutive samples are all within threshold.
        run = 0
        for i, good in enumerate(ok):
            run = run + 1 if good else 0
            if run >= hold:
                recovered = grid[i - hold + 1] - seg.start_time
                break
        out.append(recovered)
    return np.array(out, dtype=np.float64)


def evaluate_follower(
    truth: Trajectory,
    report_times: ArrayLike,
    report_positions: ArrayLike,
    *,
    eval_times: ArrayLike | None = None,
    thresholds_s: tuple[float, ...] = DEFAULT_THRESHOLDS_S,
    recovery_threshold_s: float = 0.1,
    recovery_hold_s: float = 1.0,
    step_s: float = 0.01,
) -> FollowerReport:
    """Evaluate follower reports against the ground truth.

    Args:
        truth: Ground-truth trajectory.
        report_times: Times of the follower's reports (s), ascending.
        report_positions: Reported score positions (quarters).
        eval_times: Instants to score at, typically the performed note onsets. Defaults to
            a regular ``step_s`` grid over all playing time.
        thresholds_s: Error thresholds for the ``within`` fractions.
        recovery_threshold_s: Error below which the follower counts as on track again.
        recovery_hold_s: How long it must stay on track to count as recovered.
        step_s: Grid resolution for default evaluation and recovery search.
    """
    rt = np.asarray(report_times, dtype=np.float64)
    rp = np.asarray(report_positions, dtype=np.float64)
    if eval_times is None:
        eval_times = np.concatenate(
            [np.arange(s.start_time, s.end_time, step_s) for s in truth.segments]
        )
    err = error_seconds(truth, rt, rp, eval_times)
    err = err[~np.isnan(err)]
    finite = err[np.isfinite(err)]
    return FollowerReport(
        n_eval=len(err),
        abs_error_s=err,
        within={t: float(np.mean(err <= t)) if len(err) else float("nan") for t in thresholds_s},
        median_error_s=float(np.median(err)) if len(err) else float("nan"),
        mean_error_s=float(np.mean(finite)) if len(finite) else float("nan"),
        recovery_s=_recovery_times(
            truth,
            report_times=rt,
            report_positions=rp,
            threshold_s=recovery_threshold_s,
            hold_s=recovery_hold_s,
            step_s=step_s,
        ),
    )
