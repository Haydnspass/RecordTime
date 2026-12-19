"""Metrics for score followers against a ground-truth trajectory.

A follower reports ``(time, position)`` pairs while it runs. We evaluate it causally: at
any evaluation time we use the latest report made at or before that time, so a slow
follower is penalized for its latency.

Position errors in quarters are converted to seconds with the local ground-truth tempo,
which makes errors comparable across slow and fast passages (``50 ms`` means the same to
an accompanist whatever the tempo).

Evaluation instants are usually note onsets, and a follower can react to a note only
after it sounds. ``grace_s`` sets how long after each instant the follower's report is
read (the ground truth is still taken at the instant). Without it, whether a report made
for that very onset counts would depend on sub-millisecond rounding.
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
    *,
    grace_s: float = 0.0,
) -> NDArray[np.float64]:
    """Absolute follower error in seconds at each evaluation time (``nan`` if not playing).

    The report is read ``grace_s`` after each time. Before the follower's first report the
    error is ``inf``.
    """
    t = np.atleast_1d(np.asarray(eval_times, dtype=np.float64))
    true_pos = truth.position_at(t)
    qps = truth.tempo_at(t)
    pred = latest_report(report_times, report_positions, t + grace_s)
    err = np.abs(pred - true_pos) / np.maximum(qps, 1e-6)
    err[np.isnan(pred) & ~np.isnan(true_pos)] = np.inf
    return err


def _recovery_times(
    truth: Trajectory,
    *,
    report_times: NDArray[np.float64],
    report_positions: NDArray[np.float64],
    eval_times: NDArray[np.float64] | None,
    threshold_s: float,
    hold_s: float,
    step_s: float,
    grace_s: float,
) -> NDArray[np.float64]:
    """Per segment after the first: time from its start until the follower is on track.

    On track means every evaluation instant from then on, for ``hold_s``, has an error
    within ``threshold_s``. With note onsets as instants, a follower that reports once per
    note is judged when it can be right, not in the gaps between notes.
    """
    out = []
    for seg in truth.segments[1:]:
        if eval_times is None:
            t = np.arange(seg.start_time, seg.end_time, step_s)
        else:
            t = eval_times[(eval_times >= seg.start_time) & (eval_times < seg.end_time)]
        ok = error_seconds(truth, report_times, report_positions, t, grace_s=grace_s) <= threshold_s
        # first good instant with no bad instant during the following hold_s
        bad_times = t[~ok]
        recovered = np.inf
        for ti in t[ok]:
            j = np.searchsorted(bad_times, ti, side="right")
            if j == len(bad_times) or bad_times[j] > ti + hold_s:
                recovered = ti - seg.start_time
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
    grace_s: float = 0.0,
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
        grace_s: Reaction allowance: reports are read this long after each instant.
    """
    rt = np.asarray(report_times, dtype=np.float64)
    rp = np.asarray(report_positions, dtype=np.float64)
    given = None if eval_times is None else np.sort(np.asarray(eval_times, dtype=np.float64))
    if given is None:
        instants = np.concatenate(
            [np.arange(s.start_time, s.end_time, step_s) for s in truth.segments]
        )
    else:
        instants = given
    err = error_seconds(truth, rt, rp, instants, grace_s=grace_s)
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
            eval_times=given,
            threshold_s=recovery_threshold_s,
            hold_s=recovery_hold_s,
            step_s=step_s,
            grace_s=grace_s,
        ),
    )
