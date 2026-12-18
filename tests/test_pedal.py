from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest

from recordtime import Score
from recordtime.audio import AdditivePiano, AdditivePianoConfig
from recordtime.midi import read_midi_pedal, write_midi
from recordtime.pedal import (
    as_pedal,
    next_release_after,
    pedal_down_at,
    sounding_offsets,
)
from recordtime.simulate import PedalConfig, SimulationConfig, simulate_performance

if TYPE_CHECKING:
    from pathlib import Path

SR = 16_000


def arpeggio_score(n_bars: int = 8) -> Score:
    """Arpeggiated eighths over a half-note bass that changes every two quarters."""
    bass_on = np.arange(0, 2 * n_bars, 2.0)
    bass = np.resize([36, 43, 41, 38], len(bass_on))
    arp_on = np.arange(0, 2 * n_bars, 0.5)
    arp = bass.repeat(4) + np.tile([24, 28, 31, 36], len(bass_on))
    return Score.from_arrays(
        np.r_[arp_on, bass_on],
        np.r_[np.full(len(arp_on), 0.5), np.full(len(bass_on), 2.0)],
        np.r_[arp, bass],
    )


def test_pedal_queries():
    pedal = as_pedal([[1.0, 127], [2.0, 0], [3.0, 100], [4.0, 10]])
    np.testing.assert_array_equal(
        pedal_down_at(pedal, [0.5, 1.0, 1.5, 2.5, 3.5, 5.0]),
        [False, True, True, False, True, False],
    )
    np.testing.assert_array_equal(
        next_release_after(pedal, [0.0, 2.0, 3.5, 4.5]), [2, 4, 4, np.inf]
    )
    assert len(as_pedal(None)) == 0
    assert not pedal_down_at(as_pedal(None), [1.0])[0]
    assert np.isinf(next_release_after(as_pedal(None), [1.0])[0])


def test_sounding_offsets():
    pedal = as_pedal([[1.0, 127], [3.0, 0]])
    onset = np.array([0.0, 0.5, 1.2, 2.0, 3.5])
    offset = np.array([0.4, 1.5, 1.4, 2.2, 3.8])
    pitch = np.array([60, 62, 64, 64, 65])
    out = sounding_offsets(onset, offset, pitch, pedal)
    # released before the pedal: unchanged; released under the pedal: until pedal up;
    # re-struck key (64 at 2.0) ends the earlier 64; after the pedal: unchanged
    np.testing.assert_allclose(out, [0.4, 3.0, 2.0, 3.0, 3.8])


def test_event_bass_counts_held_notes():
    score = arpeggio_score(2)
    np.testing.assert_array_equal(score.event_bass, [36] * 4 + [43] * 4)


def test_simulated_pedal_changes_with_the_bass():
    score = arpeggio_score()
    cfg = replace(
        SimulationConfig.performance(),
        pedal=PedalConfig(p_pedal=1.0, p_change_on_bass=1.0, max_hold=(100, 100)),
    )
    perf = simulate_performance(score, cfg, rng=0)
    p = perf.pedal
    assert np.all(np.diff(p["time"]) > 0)
    down = p["value"] >= 64
    assert down[0]
    assert not down[-1]
    assert np.all(down[::2])
    assert not np.any(down[1::2])  # strictly alternating
    bass_changes = int(np.sum(np.diff(score.event_bass) != 0))
    assert int(np.sum(down)) == bass_changes + 1
    # the pedal is lifted shortly *after* each bass change sounds
    change_positions = score.event_positions[1:][np.diff(score.event_bass) != 0]
    change_times = perf.trajectory.segments[0].time[
        np.searchsorted(perf.trajectory.segments[0].position, change_positions)
    ]
    lifts = p["time"][~down][:-1]
    assert np.all((lifts - change_times > 0.0) & (lifts - change_times < 0.2))
    # sounding offsets extend some notes beyond their key release
    assert np.any(perf.sounding_offsets > perf.notes["offset"] + 0.1)


def test_no_pedal_and_practice_stops():
    score = arpeggio_score()
    off = replace(SimulationConfig.performance(), pedal=PedalConfig(p_pedal=0.0))
    assert len(simulate_performance(score, off, rng=0).pedal) == 0

    practice = simulate_performance(score, SimulationConfig.practice(), rng=4)
    p = practice.pedal
    for seg in practice.trajectory.segments:
        # pedal is up whenever the player has stopped
        gap_start = seg.end_time + 0.05
        if gap_start < practice.duration:
            assert not pedal_down_at(p, gap_start)[0]


def test_midi_roundtrip_with_pedal(tmp_path: Path):
    perf = simulate_performance(arpeggio_score(), SimulationConfig.performance(), rng=1)
    path = tmp_path / "p.mid"
    perf.to_midi(path)
    pedal = read_midi_pedal(path)
    np.testing.assert_array_equal(pedal["value"], perf.pedal["value"])
    np.testing.assert_allclose(pedal["time"], perf.pedal["time"], atol=1e-3)
    write_midi(perf.notes, tmp_path / "nopedal.mid")
    assert len(read_midi_pedal(tmp_path / "nopedal.mid")) == 0


def test_additive_synth_sustains_with_pedal():
    synth = AdditivePiano(AdditivePianoConfig(hammer_noise=0.0, release_s=0.1))
    notes = np.array([[0.0, 0.2, 60, 100]])
    dry = synth.render(notes, SR)
    wet = synth.render(notes, SR, pedal=as_pedal([[0.1, 127], [1.0, 0]]))
    window = slice(int(0.5 * SR), int(0.9 * SR))
    assert np.max(np.abs(dry[window]), initial=0.0) < 1e-3
    assert np.sqrt(np.mean(wet[window] ** 2)) > 1e-2
    assert len(wet) > len(dry)


@pytest.mark.parametrize("seed", range(3))
def test_pedal_is_deterministic(seed: int):
    score = arpeggio_score()
    a = simulate_performance(score, SimulationConfig.practice(), rng=seed)
    b = simulate_performance(score, SimulationConfig.practice(), rng=seed)
    np.testing.assert_array_equal(a.pedal, b.pedal)
