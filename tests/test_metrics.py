from __future__ import annotations

import numpy as np
import pytest

from recordtime.evaluation import error_seconds, evaluate_follower, latest_report
from recordtime.trajectory import Segment, Trajectory


@pytest.fixture
def truth() -> Trajectory:
    # 2 quarters per second, a pause, then a restart from position 4
    return Trajectory(
        (
            Segment(np.array([0.0, 10.0]), np.array([0.0, 20.0])),
            Segment(np.array([12.0, 20.0]), np.array([4.0, 20.0])),
        )
    )


def test_latest_report_is_causal():
    out = latest_report([1.0, 2.0], [10.0, 20.0], [0.5, 1.0, 1.5, 3.0])
    np.testing.assert_array_equal(out, [np.nan, 10.0, 10.0, 20.0])


def test_perfect_follower(truth: Trajectory):
    t = np.arange(0, 20, 0.01)
    pos = truth.position_at(t)
    m = ~np.isnan(pos)
    eval_t = np.array([1.0, 5.0, 13.0, 19.0])
    report = evaluate_follower(truth, t[m], pos[m], eval_times=eval_t)
    assert report.n_eval == 4
    assert report.median_error_s == pytest.approx(0.0, abs=1e-9)
    assert report.within[0.05] == 1.0


def test_position_offset_converts_to_seconds(truth: Trajectory):
    t = np.arange(0, 20, 0.01)
    pos = truth.position_at(t) + 0.2  # 0.2 quarters at 2 q/s = 100 ms
    m = ~np.isnan(pos)
    err = error_seconds(truth, t[m], pos[m], [1.0, 15.0])
    np.testing.assert_allclose(err, 0.1)
    assert np.isnan(error_seconds(truth, t[m], pos[m], [11.0])[0])  # pause: not scored
    assert np.isinf(error_seconds(truth, [5.0], [10.0], [1.0])[0])  # before first report


def test_recovery_after_restart(truth: Trajectory):
    t = np.arange(0, 20, 0.01)
    pos = truth.position_at(t)
    m = ~np.isnan(pos)
    t, pos = t[m], pos[m]
    # Follower keeps going from the old position for 2 s after the restart, then snaps.
    lost = (t >= 12.0) & (t < 14.0)
    pos = pos.copy()
    pos[lost] = 20.0
    report = evaluate_follower(truth, t, pos)
    assert report.recovery_s == pytest.approx([2.0], abs=0.02)
    assert report.summary()["median_recovery_s"] == pytest.approx(2.0, abs=0.02)

    never = pos.copy()
    never[t >= 12.0] = 0.0
    assert np.isinf(evaluate_follower(truth, t, never).recovery_s[0])


def test_grace_reads_reports_after_the_instant():
    truth = Trajectory((Segment(np.array([0.0, 10.0]), np.array([0.0, 10.0])),))
    # the follower reports each beat 5 ms after it happens
    times = np.arange(10) + 0.005
    positions = np.arange(10.0)
    eval_times = np.arange(1, 10, dtype=np.float64)
    strict = error_seconds(truth, times, positions, eval_times)
    np.testing.assert_allclose(strict, 1.0)
    graced = error_seconds(truth, times, positions, eval_times, grace_s=0.01)
    np.testing.assert_allclose(graced, 0.0)
    report = evaluate_follower(truth, times, positions, eval_times=eval_times, grace_s=0.01)
    assert report.within[0.05] == 1.0


def test_recovery_is_judged_at_onsets():
    # two passages; the follower reports once per note (every 0.5 s), exactly right
    seg1 = Segment(np.array([0.0, 5.0]), np.array([0.0, 10.0]))
    seg2 = Segment(np.array([6.0, 11.0]), np.array([0.0, 10.0]))  # jump back to the start
    truth = Trajectory((seg1, seg2))
    onsets = np.r_[np.arange(0, 5, 0.5), np.arange(6, 11, 0.5)]
    positions = truth.position_at(onsets)
    # after the restart it needs two notes to find its place
    lost = (onsets >= 6) & (onsets < 7)
    reported = np.where(lost, 10.0, positions)
    report = evaluate_follower(truth, onsets, reported, eval_times=onsets, grace_s=0.01)
    np.testing.assert_allclose(report.recovery_s, [1.0])
    # on a dense grid, the held position between notes never stays within 100 ms
    dense = evaluate_follower(truth, onsets, reported, grace_s=0.01)
    assert np.isinf(dense.recovery_s[0])
