from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from typer.testing import CliRunner

from recordtime.audio import (
    AdditivePiano,
    AdditivePianoConfig,
    AugmentConfig,
    FluidSynthPiano,
    as_render_notes,
    augment_audio,
    default_soundfont,
    fluidsynth_available,
    load_audio,
    render_notes,
    synthetic_room_ir,
)
from recordtime.cli import app
from recordtime.simulate import SimulationConfig, simulate_performance

if TYPE_CHECKING:
    from pathlib import Path

    from recordtime import Score

SR = 16_000


def notes_of(*rows: tuple[float, float, int, int]) -> np.ndarray:
    return as_render_notes(np.array(rows, dtype=np.float64))


def first_onset_s(audio: np.ndarray, sample_rate: int, threshold: float = 0.05) -> float:
    """Time where the absolute signal first exceeds a fraction of its peak."""
    idx = np.flatnonzero(np.abs(audio) >= threshold * np.abs(audio).max())[0]
    return idx / sample_rate


# ----------------------------------------------------------------------------- notes


def test_as_render_notes_accepts_columns_and_structured():
    cols = np.array([[1.0, 0.5, 60, 200], [0.0, 1.0, 62, 64]])  # offset < onset, vel > 127
    notes = as_render_notes(cols)
    assert notes["onset"].tolist() == [0.0, 1.0]
    assert notes["offset"][1] == 1.0  # clamped to onset
    assert notes["velocity"][1] == 127
    np.testing.assert_array_equal(as_render_notes(notes), notes)


# ----------------------------------------------------------------------------- synth


def test_synth_onset_is_sample_accurate():
    audio = AdditivePiano().render(notes_of((0.5, 1.0, 60, 90)), SR)
    assert np.all(audio[: int(0.5 * SR)] == 0.0)
    assert first_onset_s(audio, SR) == pytest.approx(0.5, abs=0.003)


def test_synth_pitch_and_release():
    cfg = AdditivePianoConfig(inharmonicity=0.0, hammer_noise=0.0, release_s=0.1)
    audio = AdditivePiano(cfg).render(notes_of((0.0, 0.5, 69, 100)), SR)
    seg = audio[int(0.05 * SR) : int(0.45 * SR)]
    spectrum = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    peak_hz = np.fft.rfftfreq(len(seg), 1 / SR)[np.argmax(spectrum)]
    assert peak_hz == pytest.approx(440.0, abs=5.0)
    # dampers: almost silent once the release has passed
    tail = audio[int(0.62 * SR) :]
    assert np.max(np.abs(tail), initial=0.0) < 1e-3


def test_synth_velocity_and_determinism():
    synth = AdditivePiano(seed=3)
    both = synth.render(notes_of((0.0, 0.3, 60, 30), (1.0, 1.3, 60, 120)), SR)
    soft = np.sqrt(np.mean(both[: int(0.2 * SR)] ** 2))
    loud = np.sqrt(np.mean(both[SR : int(1.2 * SR)] ** 2))
    assert loud > 2 * soft
    np.testing.assert_array_equal(
        both, AdditivePiano(seed=3).render(notes_of((0.0, 0.3, 60, 30), (1.0, 1.3, 60, 120)), SR)
    )
    assert AdditivePiano().render(notes_of(), SR).size == 0


def test_random_timbres_are_valid():
    rng = np.random.default_rng(0)
    for _ in range(5):
        audio = AdditivePiano(AdditivePianoConfig.sample(rng)).render(
            notes_of((0.1, 0.4, 40, 80), (0.1, 0.4, 100, 80)), SR
        )
        assert np.all(np.isfinite(audio))
        assert np.abs(audio).max() == pytest.approx(0.9)


# ----------------------------------------------------------------------------- augmentation


def test_room_ir_keeps_direct_sound_first():
    ir = synthetic_room_ir(SR, 0.8, np.random.default_rng(0), direct_to_reverb_db=6.0)
    assert ir[0] == 1.0
    assert np.argmax(np.abs(ir)) == 0
    assert np.sum(ir[1:] ** 2) == pytest.approx(10 ** (-6 / 10), rel=1e-6)


def test_augmentation_preserves_timing_and_length():
    dry = AdditivePiano().render(notes_of((0.5, 1.0, 60, 90), (1.5, 2.0, 64, 90)), SR)
    for seed in range(5):
        wet, info = augment_audio(dry, SR, AugmentConfig(snr_db=(60, 60)), rng=seed)
        assert wet.shape == dry.shape
        assert wet.dtype == np.float32
        assert np.all(np.isfinite(wet))
        # direct sound is not delayed: the onset stays put (filters add < 3 ms group delay)
        assert first_onset_s(wet, SR, 0.2) == pytest.approx(0.5, abs=0.004)
        assert "gain_db" in info


def test_noise_level_matches_snr():
    tone = np.sin(2 * np.pi * 220 * np.arange(SR * 2) / SR).astype(np.float32)
    cfg = AugmentConfig(
        p_room=0,
        p_eq=0,
        p_highpass=0,
        p_lowpass=0,
        p_noise=1,
        snr_db=(20, 20),
        noise_slope=(0, 0),
        gain_db=(0, 0),
    )
    wet, info = augment_audio(tone, SR, cfg, rng=0)
    assert info["noise"]["snr_db"] == 20
    scale = float(np.dot(wet, tone) / np.dot(tone, tone))  # noise is uncorrelated
    noise = wet / scale - tone
    snr = 10 * np.log10(np.mean(tone**2) / np.mean(noise**2))
    assert snr == pytest.approx(20, abs=1.5)


def test_augmentation_is_reproducible():
    dry = AdditivePiano().render(notes_of((0.1, 0.5, 60, 90)), SR)
    a, _ = augment_audio(dry, SR, rng=7)
    b, _ = augment_audio(dry, SR, rng=7)
    np.testing.assert_array_equal(a, b)


# ----------------------------------------------------------------------------- end to end


def test_render_simulated_performance(tmp_path: Path, toy_score: Score):
    perf = simulate_performance(toy_score, SimulationConfig.performance(), rng=0)
    rendered = render_notes(
        perf.notes, AdditivePiano(), sample_rate=SR, augment=AugmentConfig(), rng=0
    )
    assert rendered.duration >= perf.notes["onset"].max()
    assert rendered.info["renderer"] == "AdditivePiano"
    path = rendered.save(tmp_path / "take.flac")
    audio, sr = load_audio(path)
    assert sr == SR
    assert len(audio) == len(rendered.audio)
    assert path.with_suffix(".json").is_file()


def test_cli_render(tmp_path: Path, toy_score_midi: Path):
    runner = CliRunner()
    sim = tmp_path / "sim"
    assert (
        runner.invoke(app, ["simulate", str(toy_score_midi), str(sim), "--n", "2"]).exit_code == 0
    )
    out = tmp_path / "audio"
    result = runner.invoke(
        app,
        ["render", str(sim), "--out", str(out), "--sr", "16000", "--format", "wav"],
        env={"RECORDTIME_SOUNDFONT": ""},
    )
    assert result.exit_code == 0, result.output
    assert sorted(p.suffix for p in out.iterdir()) == [".json", ".json", ".wav", ".wav"]


# ----------------------------------------------------------------------------- fluidsynth

needs_fluidsynth = pytest.mark.skipif(
    not (fluidsynth_available() and default_soundfont()),
    reason="needs the FluidSynth library and $RECORDTIME_SOUNDFONT",
)


@needs_fluidsynth
def test_fluidsynth_onsets_are_compensated(tmp_path: Path):
    from recordtime.audio.calibration import note_onset_delay
    from recordtime.audio.fluid import clear_calibration_cache

    soundfont = default_soundfont()
    assert soundfont is not None
    link = tmp_path / soundfont.name  # calibration is cached next to the SoundFont
    link.symlink_to(soundfont)
    clear_calibration_cache()

    notes = notes_of((0.5, 0.8, 60, 100), (1.5, 1.8, 40, 70), (2.5, 2.8, 84, 110))
    piano = FluidSynthPiano(link)
    audio = piano.render(notes, SR)
    assert piano.calibration_path.is_file()
    assert np.abs(audio).max() > 0.01
    for onset in notes["onset"]:
        # residual comes from interpolating between velocity layers
        assert note_onset_delay(audio, SR, float(onset)) == pytest.approx(0.0, abs=0.006)

    raw = FluidSynthPiano(link, onset_delays=None).render(notes, SR)
    raw_err = [abs(note_onset_delay(raw, SR, float(t))) for t in notes["onset"]]
    comp_err = [abs(note_onset_delay(audio, SR, float(t))) for t in notes["onset"]]
    assert np.mean(comp_err) <= np.mean(raw_err) + 5e-4


@needs_fluidsynth
def test_fluidsynth_sustain_pedal():
    from recordtime.pedal import as_pedal

    soundfont = default_soundfont()
    assert soundfont is not None
    piano = FluidSynthPiano(soundfont)
    notes = notes_of((0.2, 0.4, 60, 100))
    dry = piano.render(notes, SR)
    wet = piano.render(notes, SR, pedal=as_pedal([[0.3, 127], [1.5, 0]]))
    window = slice(int(0.8 * SR), int(1.3 * SR))
    rms = lambda a: float(np.sqrt(np.mean(a[window] ** 2)))  # noqa: E731
    assert rms(wet) > 3 * rms(dry)


def test_fluidsynth_missing_soundfont(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        FluidSynthPiano(tmp_path / "missing.sf2")


@pytest.mark.parametrize("sample_rate", [8000, 11025])
def test_augmentation_is_stable_at_low_sample_rates(sample_rate: int):
    rng = np.random.default_rng(0)
    audio = rng.normal(0, 0.1, sample_rate * 2)
    for seed in range(20):
        out, _ = augment_audio(audio, sample_rate, AugmentConfig(), np.random.default_rng(seed))
        assert np.all(np.isfinite(out))
        assert np.max(np.abs(out)) < 10
