from __future__ import annotations

import numpy as np
import pytest

from recordtime.trajectory import Segment, Trajectory


@pytest.fixture
def two_segments() -> Trajectory:
    return Trajectory(
        (
            Segment(np.array([0.0, 2.0]), np.array([0.0, 4.0])),  # 2 quarters/s
            Segment(np.array([3.0, 5.0]), np.array([2.0, 3.0])),  # restart back at 2, 0.5 q/s
        )
    )


def test_position_and_tempo(two_segments: Trajectory):
    t = np.array([0.0, 1.0, 2.5, 4.0, 6.0])
    np.testing.assert_allclose(two_segments.position_at(t), [0.0, 2.0, np.nan, 2.5, np.nan])
    np.testing.assert_allclose(two_segments.tempo_at(t), [2.0, 2.0, np.nan, 0.5, np.nan])
    np.testing.assert_array_equal(two_segments.segment_index(t), [0, 0, -1, 1, -1])
    assert two_segments.duration == 5.0


def test_roundtrip_arrays(two_segments: Trajectory):
    again = Trajectory.from_arrays(**two_segments.to_arrays())
    t = np.linspace(0, 5, 51)
    np.testing.assert_array_equal(again.position_at(t), two_segments.position_at(t))


def test_stall_allowed_but_time_must_increase():
    Segment(np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 1.0]))  # hesitation: ok
    with pytest.raises(ValueError, match="strictly increasing"):
        Segment(np.array([0.0, 0.0]), np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="non-decreasing"):
        Segment(np.array([0.0, 1.0]), np.array([1.0, 0.0]))
    with pytest.raises(ValueError, match="at least two"):
        Segment(np.array([0.0]), np.array([0.0]))


def test_overlapping_segments_rejected():
    a = Segment(np.array([0.0, 2.0]), np.array([0.0, 1.0]))
    b = Segment(np.array([1.0, 3.0]), np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="overlap"):
        Trajectory((a, b))
