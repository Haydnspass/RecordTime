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
