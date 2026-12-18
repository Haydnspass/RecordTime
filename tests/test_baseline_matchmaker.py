from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from recordtime.evaluation import evaluate_follower
from recordtime.simulate import SimulationConfig, simulate_performance

if TYPE_CHECKING:
    from pathlib import Path

    from recordtime import Score

pytestmark = [
    pytest.mark.baseline,
    pytest.mark.filterwarnings("ignore::RuntimeWarning"),  # upstream HMM takes log(0)
]


def test_matchmaker_follows_clean_midi_performance(
    tmp_path: Path, toy_score: Score, toy_score_midi: Path
):
    pytest.importorskip("matchmaker")
    from recordtime.baselines.matchmaker import run_matchmaker

    perf = simulate_performance(toy_score, SimulationConfig.performance(), rng=0)
    perf_path = tmp_path / "perf.mid"
    perf.to_midi(perf_path)

    times, positions = run_matchmaker(toy_score_midi, perf_path, input_type="midi")
    assert len(times) > 0
    assert np.all((positions >= 0) & (positions <= toy_score.end))

    report = evaluate_follower(perf.trajectory, times, positions, eval_times=perf.notes["onset"])
    assert report.within[0.3] > 0.5
