from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from recordtime.audio import AdditivePiano, AdditivePianoConfig, OnsetDelayTable
from recordtime.audio.calibration import (
    measure_onset_delays,
    note_onset_delay,
    onset_envelope,
)
from recordtime.audio.notes import as_render_notes

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

SR = 16_000
PITCHES = (36, 48, 60, 72, 84)
VELOCITIES = (40, 80, 120)


class DelayedPiano:
    """Additive piano whose notes sound late by a known, pitch-dependent delay."""

    def __init__(self, delay_s: float = 0.0, per_octave_s: float = 0.0) -> None:
        self.synth = AdditivePiano(AdditivePianoConfig(hammer_noise=0.0))
        self.delay_s, self.per_octave_s = delay_s, per_octave_s

    def delay(self, pitch: NDArray) -> NDArray:
        return self.delay_s + self.per_octave_s * (pitch - 60) / 12

    def render(self, notes: NDArray, sample_rate: int, pedal=None) -> NDArray[np.float32]:
        notes = as_render_notes(notes)
        shifted = notes.copy()
        d = self.delay(notes["pitch"].astype(float))
        shifted["onset"] += d
        shifted["offset"] += d
        return self.synth.render(shifted, sample_rate)


def test_measures_known_delays():
    piano = DelayedPiano(delay_s=0.012, per_octave_s=0.004)
    table = measure_onset_delays(piano, SR, pitches=PITCHES, velocities=VELOCITIES)
    expected = piano.delay(np.asarray(PITCHES, dtype=float))[:, None]
    np.testing.assert_allclose(
        table.delays, np.broadcast_to(expected, table.delays.shape), atol=0.002
    )
    assert table.meta["n_unmeasurable"] == 0
    # interpolation between grid points
    assert table(66, 100) == pytest.approx(piano.delay(np.array(66.0)), abs=0.002)
    # clipped outside the measured range
    assert table(10, 1) == pytest.approx(table.delays[0, 0])


def test_quiet_and_ringing_notes_are_not_timed():
    synth = AdditivePiano()
    audio = synth.render(np.array([[0.1, 0.5, 60, 100]]), SR)
    assert np.isnan(note_onset_delay(audio * 1e-5, SR, 0.1))  # below the noise floor
    assert np.isnan(note_onset_delay(audio, SR, 0.2))  # previous note still sounding
    env = onset_envelope(audio, SR)
    assert note_onset_delay(audio, SR, 0.1, envelope=env) == pytest.approx(0.0, abs=0.002)


def test_gaps_are_filled_from_neighbours():
    class QuietLowVelocity(DelayedPiano):
        def render(self, notes, sample_rate, pedal=None):
            notes = as_render_notes(notes)
            audio = super().render(notes, sample_rate, pedal)
            # silence every note played at the lowest velocity
            for n in notes[notes["velocity"] == VELOCITIES[0]]:
                i = round(n["onset"] * sample_rate)
                audio[i : i + round(0.6 * sample_rate)] = 0.0
            return audio

    table = measure_onset_delays(
        QuietLowVelocity(delay_s=0.01), SR, pitches=PITCHES, velocities=VELOCITIES
    )
    assert table.meta["n_unmeasurable"] == len(PITCHES)
    np.testing.assert_allclose(table.delays[:, 0], table.delays[:, 1])


def test_table_save_load_and_validation(tmp_path: Path):
    table = OnsetDelayTable(
        np.array([21.0, 108.0]), np.array([1.0, 127.0]), np.full((2, 2), 0.01), {"a": 1}
    )
    path = tmp_path / "t.json"
    table.save(path)
    again = OnsetDelayTable.load(path)
    np.testing.assert_array_equal(again.delays, table.delays)
    assert again.meta == {"a": 1}
    with pytest.raises(ValueError, match="shape"):
        OnsetDelayTable(np.array([1.0]), np.array([1.0, 2.0]), np.zeros((2, 2)), {})
    with pytest.raises(ValueError, match="finite"):
        OnsetDelayTable(np.array([1.0]), np.array([1.0]), np.array([[np.nan]]), {})
