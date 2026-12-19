from __future__ import annotations

import numpy as np
import pytest

from recordtime import Score, load_score
from recordtime.audio.fluid import fluidsynth_available


def test_from_arrays_sorts_by_onset_then_pitch():
    s = Score.from_arrays([1.0, 0.0, 0.0], [1, 1, 1], [60, 64, 48])
    np.testing.assert_array_equal(s.onset, [0.0, 0.0, 1.0])
    np.testing.assert_array_equal(s.pitch, [48, 64, 60])


def test_events_group_simultaneous_notes(toy_score: Score):
    assert len(toy_score.events) == 64  # one event per eighth note
    first = toy_score.events[0]
    assert first.position == 0.0
    assert len(first.pitches) == 2  # melody + bass
    assert list(first.pitches) == sorted(first.pitches)
    # every note belongs to exactly one event
    covered = sorted(i for e in toy_score.events for i in e.note_indices)
    assert covered == list(range(len(toy_score)))
    np.testing.assert_array_equal(
        toy_score.event_positions[toy_score.note_event_index], toy_score.onset
    )


def test_events_merge_within_tolerance():
    s = Score.from_arrays([0.0, 0.0005, 0.5], [1, 1, 1], [60, 64, 67])
    assert [len(e.pitches) for e in s.events] == [2, 1]


def test_end_and_slice(toy_score: Score):
    assert toy_score.end == 32.0
    part = toy_score.slice(4.0, 8.0)
    assert part.onset.min() >= 4.0
    assert part.onset.max() < 8.0
    assert len(Score.from_arrays([], [], []).events) == 0


@pytest.mark.parametrize(
    ("onset", "duration", "pitch", "match"),
    [
        ([0.0, 1.0], [1.0], [60, 62], "same length"),
        ([1.0, 0.0], [1.0, 1.0], [60, 62], "sorted"),
        ([0.0], [-1.0], [60], "non-negative"),
    ],
)
def test_validation(onset, duration, pitch, match):
    with pytest.raises(ValueError, match=match):
        Score(np.array(onset), np.array(duration), np.array(pitch, dtype=np.int16))


def test_load_score_from_midi_roundtrip(toy_score: Score, toy_score_midi):
    loaded = load_score(toy_score_midi)
    assert loaded.name == "toy"
    np.testing.assert_allclose(loaded.onset, toy_score.onset, atol=1e-6)
    np.testing.assert_array_equal(loaded.pitch, toy_score.pitch)


def test_partitura_import_does_not_download():
    """partitura must not fetch its SoundFont on import, even when fluidsynth is present."""
    import subprocess
    import sys

    code = (
        "import socket, sys\n"
        "def deny(*a, **k): raise SystemExit('network access during import')\n"
        "socket.create_connection = deny\n"
        "socket.socket.connect = deny\n"
        "import types; sys.modules['fluidsynth'] = types.ModuleType('fluidsynth')\n"
        "sys.modules['fluidsynth'].Synth = object\n"
        "from recordtime._compat import import_partitura\n"
        "import_partitura()\n"
        "assert sys.modules['fluidsynth'].Synth is object\n"
        "print('ok')\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().endswith("ok")


@pytest.mark.skipif(not fluidsynth_available(), reason="needs pyfluidsynth and libfluidsynth")
def test_partitura_fluidsynth_is_switched_on_and_off(tmp_path):
    from recordtime._compat import import_partitura, partitura_fluidsynth

    import_partitura()
    from partitura.io import exportaudio
    from partitura.utils import fluidsynth as pt_fluidsynth

    before = (pt_fluidsynth.HAS_FLUIDSYNTH, exportaudio.save_wav_fluidsynth.__defaults__)
    soundfont = tmp_path / "piano.sf2"
    with partitura_fluidsynth(soundfont):
        assert pt_fluidsynth.HAS_FLUIDSYNTH
        assert exportaudio.HAS_FLUIDSYNTH
        assert str(soundfont) in (exportaudio.save_wav_fluidsynth.__defaults__ or ())
        assert str(soundfont) in (pt_fluidsynth.synthesize_fluidsynth.__defaults__ or ())
    assert (pt_fluidsynth.HAS_FLUIDSYNTH, exportaudio.save_wav_fluidsynth.__defaults__) == before
