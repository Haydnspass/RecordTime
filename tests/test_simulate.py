from __future__ import annotations

import itertools
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest

from recordtime.midi import read_midi_notes
from recordtime.simulate import (
    ErrorConfig,
    NoteKind,
    PracticeConfig,
    SimulationConfig,
    TempoConfig,
    TimingConfig,
    plan_passages,
    simulate_performance,
)
from recordtime.trajectory import Trajectory

if TYPE_CHECKING:
    from pathlib import Path

    from recordtime import Score

DEADPAN = SimulationConfig(
    tempo=TempoConfig(base_qpm=60.0, base_qpm_sigma=0.0, rubato_sigma=0.0, final_ritardando=0.0),
    timing=TimingConfig(onset_jitter_s=0.0, chord_spread_s=0.0, articulation=(1.0, 1.0)),
)


def test_deadpan_performance_is_exact(toy_score: Score):
    perf = simulate_performance(toy_score, DEADPAN, rng=0)
    assert len(perf.notes) == len(toy_score)
    assert np.all(perf.notes["kind"] == NoteKind.CORRECT)
    # 60 QPM: one quarter per second
    np.testing.assert_allclose(perf.notes["onset"], toy_score.onset[perf.notes["score_index"]])
    t = np.linspace(0, 31.9, 200)
    np.testing.assert_allclose(perf.trajectory.position_at(t), t, atol=1e-9)
    np.testing.assert_allclose(perf.trajectory.tempo_at(t), 1.0)


def test_seed_is_reproducible(toy_score: Score):
    cfg = SimulationConfig.practice()
    a = simulate_performance(toy_score, cfg, rng=42)
    b = simulate_performance(toy_score, cfg, rng=42)
    c = simulate_performance(toy_score, cfg, rng=43)
    np.testing.assert_array_equal(a.notes, b.notes)
    assert not np.array_equal(a.notes["onset"], c.notes["onset"][: len(a.notes)])


@pytest.mark.parametrize("seed", range(5))
def test_notes_follow_ground_truth(toy_score: Score, seed: int):
    perf = simulate_performance(toy_score, SimulationConfig.practice(), rng=seed)
    notes = perf.notes
    assert np.all(np.diff(notes["onset"]) >= 0)
    assert np.all(notes["offset"] > notes["onset"])
    assert notes["onset"].min() >= 0.0
    played = notes[notes["kind"] != NoteKind.EXTRA]
    truth = perf.trajectory.position_at(played["onset"])
    target = toy_score.onset[played["score_index"]]
    # Timing noise is tens of ms; at ~1 quarter/s the position error must be small.
    assert np.nanmedian(np.abs(truth - target)) < 0.1
    assert np.mean(np.abs(truth - target) < 0.25) > 0.95


def test_practice_session_restarts(toy_score: Score):
    cfg = replace(
        SimulationConfig.practice(),
        session=PracticeConfig(mode="practice", mean_passage=6.0, p_skip_forward=0.0),
    )
    perf = simulate_performance(toy_score, cfg, rng=3)
    assert len(perf.passages) > 2
    segs = perf.trajectory.segments
    assert len(segs) == len(perf.passages)
    # restarts jump back
    assert any(b.start_position < a.end_position for a, b in itertools.pairwise(segs))
    # pauses between segments
    assert all(b.start_time > a.end_time for a, b in itertools.pairwise(segs))


def test_passages_start_on_events_and_stay_in_score(toy_score: Score):
    rng = np.random.default_rng(0)
    for _ in range(20):
        passages = plan_passages(toy_score, PracticeConfig(mode="practice"), rng)
        assert passages[0].start == 0.0
        assert passages[-1].end <= toy_score.end
        for p in passages:
            assert p.start in toy_score.event_positions
            assert p.end > p.start
    assert len(plan_passages(toy_score, PracticeConfig(), rng)) == 1


def test_error_rates(toy_score: Score):
    cfg = replace(DEADPAN, errors=ErrorConfig(p_miss=0.1, p_wrong=0.1, p_extra=0.2))
    n_notes = n_missed = n_wrong = n_extra = 0
    for seed in range(40):
        perf = simulate_performance(toy_score, cfg, rng=seed)
        n_notes += len(toy_score)
        n_missed += len(perf.missed)
        n_wrong += int(np.sum(perf.notes["kind"] == NoteKind.WRONG))
        n_extra += int(np.sum(perf.notes["kind"] == NoteKind.EXTRA))
    assert n_missed / n_notes == pytest.approx(0.1, abs=0.02)
    assert n_wrong / (n_notes - n_missed) == pytest.approx(0.1, abs=0.02)
    assert n_extra / (40 * len(toy_score.events)) == pytest.approx(0.2, abs=0.03)


def test_hesitation_stalls_position(toy_score: Score):
    cfg = replace(DEADPAN, errors=ErrorConfig(p_hesitation=0.2, hesitation_s=(1.0, 1.0)))
    perf = simulate_performance(toy_score, cfg, rng=1)
    n_hes = round(perf.duration - toy_score.end)  # each hesitation adds exactly 1 s
    assert n_hes > 0
    seg = perf.trajectory.segments[0]
    stalls = np.sum(np.diff(seg.position) == 0)
    assert stalls == n_hes
    # notes still land exactly on the trajectory
    np.testing.assert_allclose(
        perf.trajectory.position_at(perf.notes["onset"]),
        toy_score.onset[perf.notes["score_index"]],
        atol=1e-9,
    )


def test_save_roundtrip(tmp_path: Path, toy_score: Score):
    perf = simulate_performance(toy_score, SimulationConfig.practice(), rng=0)
    midi_path, npz_path = perf.save(tmp_path / "out", "take")
    data = np.load(npz_path)
    np.testing.assert_array_equal(data["notes"], perf.notes)
    traj = Trajectory.from_arrays(
        data["trajectory_time"], data["trajectory_position"], data["trajectory_segment"]
    )
    assert len(traj.segments) == len(perf.trajectory.segments)
    midi = read_midi_notes(midi_path)
    assert len(midi) == len(perf.notes)
    np.testing.assert_allclose(midi[:, 0], perf.notes["onset"], atol=1e-3)


def test_hesitation_just_before_a_passage_end():
    """Regression: a hesitation past the last tempo-grid point gave duplicate times."""
    from recordtime import Score

    rng = np.random.default_rng(0)
    onset = np.cumsum(rng.uniform(0.05, 0.7, 200))  # irregular positions, off any grid
    score = Score.from_arrays(onset, np.full(200, 0.1), rng.integers(40, 90, 200))
    cfg = SimulationConfig.practice(100.0)
    cfg = replace(cfg, errors=replace(cfg.errors, p_hesitation=0.5))
    for seed in range(40):
        perf = simulate_performance(score, cfg, rng=seed)
        for seg in perf.trajectory.segments:
            assert np.all(np.diff(seg.time) > 0)


def test_hesitation_on_a_grid_point_up_to_rounding():
    """Regression: an event at -2.8e-17 next to grid point 0.0 gave duplicate times."""
    from recordtime.simulate.performance import _segment_samples

    grid = np.array([-0.0625, 0.0, 0.0625, 0.125])
    grid_time = np.array([0.0, 0.1, 0.2, 0.3])
    times, positions = _segment_samples(grid, grid_time, {-2.7755575615628914e-17: 0.5})
    assert np.all(np.diff(times) > 0)
    assert np.all(np.diff(positions) >= 0)
    np.testing.assert_allclose(times, [0.0, 0.1, 0.6, 0.7, 0.8])


def test_passage_end_on_a_grid_point_up_to_rounding():
    """Regression: a passage ending at 1.4e-17 next to grid point 0.0."""
    from recordtime.simulate.performance import _up_to

    grid = np.array([-0.125, -0.0625, 0.0, 0.0625])
    grid_time = np.array([0.0, 0.1, 0.2, 0.3])
    q, t = _up_to(grid, grid_time, 1.3877787807814457e-17)
    np.testing.assert_allclose(q, [-0.125, -0.0625, 0.0], atol=1e-12)
    assert np.all(np.diff(t) > 0)
