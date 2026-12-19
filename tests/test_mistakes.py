from __future__ import annotations

import itertools
from dataclasses import replace
from typing import Any

import numpy as np

from recordtime import Score
from recordtime.simulate import (
    ErrorConfig,
    NoteKind,
    SimulationConfig,
    TempoConfig,
    simulate_performance,
)
from recordtime.simulate.mistakes import difficulty, note_density

STEADY = SimulationConfig(
    tempo=TempoConfig(base_qpm=60.0, base_qpm_sigma=0.0, rubato_sigma=0.0, final_ritardando=0.0)
)


def chord_score(n: int = 40, size: int = 4, step: float = 1.0) -> Score:
    onset = np.repeat(np.arange(n) * step, size)
    pitch = np.tile(48 + 4 * np.arange(size), n) + np.repeat(np.arange(n) % 5, size)
    return Score.from_arrays(onset, np.full(len(onset), step), pitch)


def with_errors(**kwargs: Any) -> SimulationConfig:
    return replace(STEADY, errors=ErrorConfig(**kwargs))


def test_incomplete_chords_drop_inner_voices():
    score = chord_score()
    perf = simulate_performance(score, with_errors(p_chord_incomplete=1.0), rng=0)
    missed = perf.missed
    events = score.note_event_index[missed]
    per_chord = np.bincount(events, minlength=len(score.events))
    assert np.all((per_chord >= 1) & (per_chord <= 2))  # every chord, 1-2 notes
    for e in range(len(score.events)):
        pitches = score.pitch[np.asarray(score.events[e].note_indices)]
        lost = score.pitch[missed[events == e]]
        assert pitches.min() not in lost
        assert pitches.max() not in lost


def test_difficulty_scales_with_notes_per_second():
    slow = chord_score(size=1, step=1.0)
    fast = chord_score(size=1, step=0.125)
    err = ErrorConfig(difficulty_exponent=1.0, difficulty_ref_nps=4.0)
    f_slow = difficulty(note_density(slow), 1.0, err)
    f_fast = difficulty(note_density(fast), 1.0, err)
    assert np.median(f_fast) > 4 * np.median(f_slow)
    assert np.all(difficulty(note_density(fast), 1.0, ErrorConfig()) == 1.0)  # off by default
    # and mistakes follow it
    cfg = with_errors(p_miss=0.02, difficulty_exponent=1.0, difficulty_ref_nps=4.0)
    rates = []
    for score in (slow, fast):
        missed = sum(len(simulate_performance(score, cfg, rng=s).missed) for s in range(20))
        rates.append(missed / (20 * len(score)))
    assert rates[1] > 3 * rates[0]


def test_fumbles_cluster_mistakes():
    score = chord_score(n=400, size=1)
    perf = simulate_performance(score, with_errors(p_fumble=0.02, fumble_p_miss=0.6), rng=1)
    missed = np.sort(perf.missed)
    assert len(missed) > 0
    gaps = np.diff(missed)
    assert np.mean(gaps <= 2) > 0.4  # misses come in bursts, not spread uniformly


def test_corrections_jump_back_after_a_wrong_note():
    score = chord_score(n=60, size=2)
    cfg = with_errors(p_correction=0.1, p_wrong_before_correction=1.0, correction_back=(0, 3))
    perf = simulate_performance(score, cfg, rng=2)
    segs = perf.trajectory.segments
    assert len(segs) > 2
    played = perf.notes[perf.notes["score_index"] >= 0]
    for a, b in itertools.pairwise(segs):
        # a segment ends at the event after the last one played (events are 1 quarter apart)
        stop_event = int(np.searchsorted(score.event_positions, a.position[-1])) - 1
        back_events = score.event_positions[stop_event] - b.position[0]
        assert 0 <= back_events <= 3 + 1e-9  # restart 0-3 events before the last one played
        # the last event before the stop had a wrong note
        notes_of_event = played[
            np.isin(played["score_index"], score.events[stop_event].note_indices)
        ]
        assert np.any(notes_of_event["kind"] == NoteKind.WRONG)
        assert b.start_time - a.end_time >= 0.15 - 1e-9


def test_practice_has_more_mistakes_than_performance(toy_score: Score):
    def rate(cfg: SimulationConfig) -> float:
        perfs = [simulate_performance(toy_score, cfg, rng=s) for s in range(30)]
        bad = sum(len(p.missed) + int(np.sum(p.notes["kind"] != NoteKind.CORRECT)) for p in perfs)
        return bad / sum(len(p.notes) + len(p.missed) for p in perfs)

    assert rate(SimulationConfig.practice()) > 3 * rate(SimulationConfig.performance())
