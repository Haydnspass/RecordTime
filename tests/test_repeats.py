from __future__ import annotations

import numpy as np
from typer.testing import CliRunner

from recordtime import Score
from recordtime.cli import app
from recordtime.midi import write_score_midi
from recordtime.repeats import (
    ambiguous_events,
    equivalent_events,
    phrase_starts,
    repeated_sections,
    restart_prior,
)


def repeat_score() -> Score:
    """A 16-event phrase, a different 8-event bridge, the phrase again (eighth notes)."""
    phrase = [60, 62, 64, 65, 67, 65, 64, 62, 60, 64, 67, 72, 67, 64, 60, 55]
    bridge = [70, 69, 68, 67, 66, 65, 64, 63]
    pitches = np.array(phrase + bridge + phrase)
    onsets = np.arange(len(pitches)) * 0.5
    return Score.from_arrays(onsets, np.full(len(pitches), 0.5), pitches)


def test_repeated_sections_finds_the_repeat():
    score = repeat_score()
    reps = repeated_sections(score, min_events=8, min_quarters=4)
    assert len(reps) == 1
    r = reps[0]
    assert (r.first, r.second, r.n_events) == (0, 24, 16)
    assert r.first_span == (0.0, 8.0)
    assert r.second_span == (12.0, 20.0)
    assert r.quarters == 8.0
    assert repeated_sections(score, min_events=17) == []


def test_equivalent_and_ambiguous_events():
    score = repeat_score()
    np.testing.assert_array_equal(equivalent_events(score, 30, context=4), [6, 30])
    # inside the bridge nothing looks alike
    np.testing.assert_array_equal(equivalent_events(score, 20, context=4), [20])
    amb = ambiguous_events(score, context=4)
    assert amb[3:16].all()
    assert not amb[16:24].any()
    assert amb[27:].all()


def test_phrase_starts_after_rests_and_long_notes():
    onset = np.array([0.0, 0.5, 1.0, 3.0, 3.5, 4.0])
    duration = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])  # rest between 1.5 and 3.0
    score = Score.from_arrays(onset, duration, np.array([60, 62, 64, 65, 67, 69]))
    np.testing.assert_array_equal(phrase_starts(score), [True, False, False, True, False, False])


def test_restart_prior():
    score = repeat_score()
    candidates = np.array([0.0, 12.0])  # the two occurrences of the phrase
    # stopped late in the second occurrence: going back a little beats going back far
    p = restart_prior(score, candidates, last_position=18.0, phrase_weight=1.0)
    assert p[1] > 1.5 * p[0]
    assert np.isclose(p.sum(), 1.0)
    # the piece's very beginning is a phrase start, the second occurrence is not here
    with_phrases = restart_prior(score, candidates, last_position=18.0)
    assert with_phrases[0] > p[0]
    # but if the player keeps restarting at the beginning, that wins
    p = restart_prior(score, candidates, last_position=18.0, recent_starts=[0.0, 0.0, 0.0])
    assert p[0] > p[1]
    # no history: only the phrase-start bonus differs
    np.testing.assert_allclose(restart_prior(score, candidates, last_position=None), [2 / 3, 1 / 3])
    assert len(restart_prior(score, [], last_position=1.0)) == 0


def test_info_warns_about_repeats(tmp_path):
    score = repeat_score()
    path = tmp_path / "r.mid"
    write_score_midi(score.onset, score.duration, score.pitch, path)
    result = CliRunner().invoke(app, ["info", str(path)])
    assert result.exit_code == 0, result.output
    assert "1 repeated passage" in result.output
    assert "0.0-8.0 = 12.0-20.0" in result.output


def test_repeat_confusions_are_counted(tmp_path):
    from recordtime.benchmark.runner import _repeat_confusions

    score = repeat_score()
    path = tmp_path / "r.mid"
    write_score_midi(score.onset, score.duration, score.pitch, path)
    true_q = np.array([14.0, 15.0, 10.0, 11.0])
    # first two: follower thinks it is in the first occurrence (2.0 / 3.0); then a plain
    # error inside the bridge, then correct
    reported = np.array([2.0, 3.0, 9.0, 11.0])
    assert _repeat_confusions(path, true_q, reported) == 0.5
