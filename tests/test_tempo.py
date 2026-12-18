from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from recordtime.simulate import TempoConfig
from recordtime.simulate.tempo import position_to_time, sample_tempo_curve


@given(
    qps=st.floats(0.2, 10.0),
    length=st.floats(0.5, 200.0),
)
def test_constant_tempo_integrates_exactly(qps: float, length: float):
    pos = np.linspace(0.0, length, 17)
    t = position_to_time(pos, np.full_like(pos, qps))
    np.testing.assert_allclose(t, pos / qps, rtol=1e-9, atol=1e-12)


@given(seed=st.integers(0, 2**32 - 1), start=st.floats(0, 100), length=st.floats(0.1, 50))
def test_tempo_curve_positive_and_time_increasing(seed: int, start: float, length: float):
    rng = np.random.default_rng(seed)
    pos, qps = sample_tempo_curve(start, start + length, 1.5, TempoConfig(), rng)
    assert pos[0] == start
    assert pos[-1] == pytest.approx(start + length)
    assert np.all(qps > 0)
    assert np.all(np.diff(position_to_time(pos, qps)) > 0)


def test_no_rubato_gives_base_tempo():
    cfg = TempoConfig(rubato_sigma=0.0, final_ritardando=0.0)
    _, qps = sample_tempo_curve(0, 10, 2.0, cfg, np.random.default_rng(0))
    np.testing.assert_allclose(qps, 2.0)


def test_final_ritardando_slows_down_at_the_end():
    cfg = TempoConfig(rubato_sigma=0.0, final_ritardando=0.5, ritardando_length=4.0)
    pos, qps = sample_tempo_curve(0, 16, 2.0, cfg, np.random.default_rng(0), score_end=16)
    assert qps[pos < 12] == pytest.approx(2.0)
    assert qps[-1] == pytest.approx(1.0)


def test_rubato_has_configured_spread():
    cfg = TempoConfig(rubato_sigma=0.1, rubato_length=2.0, final_ritardando=0.0)
    _, qps = sample_tempo_curve(0, 5000, 1.0, cfg, np.random.default_rng(1))
    assert np.std(np.log(qps)) == pytest.approx(0.1, rel=0.15)


def test_invalid_range():
    with pytest.raises(ValueError, match="greater"):
        sample_tempo_curve(1, 1, 1.0, TempoConfig(), np.random.default_rng(0))
