from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import soundfile as sf
from hypothesis import given, settings
from hypothesis import strategies as st
from typer.testing import CliRunner

from recordtime.accompany import (
    BarMap,
    BarTiming,
    PhaseVocoder,
    Steer,
    SteerConfig,
    Wsola,
)
from recordtime.accompany.stretch import (
    MAX_RATE,
    MIN_RATE,
    frame_size,
    realtime_factor,
    render,
)
from recordtime.cli import app

if TYPE_CHECKING:
    from pathlib import Path

SR = 44100
StretcherClass = type[PhaseVocoder] | type[Wsola]
METHODS: list[StretcherClass] = [PhaseVocoder, Wsola]
RATES = [0.5, 0.75, 1.25, 2.0]


def tone(freqs: list[float], seconds: float, amps: list[float] | None = None) -> np.ndarray:
    t = np.arange(round(seconds * SR)) / SR
    amps = amps or [1.0] * len(freqs)
    out = np.zeros_like(t)
    for i, (f, a) in enumerate(zip(freqs, amps, strict=True)):
        out += a * np.sin(2 * np.pi * f * t + i)
    return out


def spectrum(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pad = 8 * len(y)
    mag = np.abs(np.fft.rfft(y * np.hanning(len(y)), pad))
    return np.fft.rfftfreq(pad, 1 / SR), mag


def dominant(y: np.ndarray) -> float:
    freqs, mag = spectrum(y)
    return float(freqs[np.argmax(mag)])


def middle(y: np.ndarray, margin: int = 4096) -> np.ndarray:
    return y[margin:-margin]


@pytest.mark.parametrize("cls", METHODS)
@pytest.mark.parametrize("rate", RATES)
def test_sine_keeps_its_pitch(cls: StretcherClass, rate: float):
    s = cls(0.5 * tone([440.0], 3.0), SR)
    y = render(s, rate, SR)[:, 0]
    assert dominant(middle(y)) == pytest.approx(440.0, abs=1.0)


@pytest.mark.parametrize("cls", METHODS)
@pytest.mark.parametrize("rate", RATES)
def test_harmonic_tone_keeps_its_partials(cls: StretcherClass, rate: float):
    f0 = 196.0
    harmonics = [f0 * k for k in range(1, 7)]
    s = cls(0.15 * tone(harmonics, 3.0, [1.0, 0.7, 0.5, 0.35, 0.25, 0.2]), SR)
    y = middle(render(s, rate, SR)[:, 0])
    freqs, mag = spectrum(y)
    assert dominant(y) == pytest.approx(f0, abs=1.0)
    for h in harmonics:  # every partial is still a peak, where it was
        near = (freqs > h - 20) & (freqs < h + 20)
        assert freqs[near][np.argmax(mag[near])] == pytest.approx(h, abs=1.5)


@pytest.mark.parametrize("cls", METHODS)
def test_stereo_channels_stay_apart(cls: StretcherClass):
    x = np.stack([0.5 * tone([440.0], 2.0), 0.5 * tone([660.0], 2.0)], axis=1)
    y = render(cls(x, SR), 0.8, SR)
    assert y.shape == (SR, 2)
    assert y.dtype == np.float32
    for ch, f in enumerate((440.0, 660.0)):
        freqs, mag = spectrum(middle(y[:, ch]))
        other = 1100.0 - f
        assert dominant(middle(y[:, ch])) == pytest.approx(f, abs=1.0)
        assert mag[np.argmin(np.abs(freqs - other))] < 0.01 * mag.max()


@pytest.mark.parametrize("cls", METHODS)
@pytest.mark.parametrize("rate", RATES)
def test_duration_scales_as_one_over_rate(cls: StretcherClass, rate: float):
    n_src = 2 * SR
    s = cls(0.3 * tone([330.0, 550.0], n_src / SR), SR)
    n_out = 0
    while not s.finished:
        s.process(256, rate)
        n_out += 256
    # a fresh start plays its first half frame at the source's own pace
    expected = (n_src - (1 - rate) * s.frame / 2) / rate
    assert n_out == pytest.approx(expected, abs=s.hop + 256)


@pytest.mark.parametrize("cls", METHODS)
@pytest.mark.parametrize("rate", RATES)
def test_position_follows_the_rate(cls: StretcherClass, rate: float):
    s = cls(np.zeros(5 * SR, dtype=np.float32), SR)
    s.seek(SR)
    assert s.position == SR
    s.process(SR, rate)
    expected = SR + rate * SR + (1 - rate) * s.frame / 2
    assert s.position == pytest.approx(expected, abs=1)


@pytest.mark.parametrize("cls", METHODS)
def test_rate_one_reproduces_the_source(cls: StretcherClass):
    rng = np.random.default_rng(0)
    x = (0.3 * tone([220.0, 330.0], 1.0) + 0.05 * rng.standard_normal(SR)).astype(np.float32)
    y = render(cls(x, SR), 1.0, SR // 2)[:, 0]
    np.testing.assert_allclose(y, x[: SR // 2], atol=1e-5)


@pytest.mark.parametrize("cls", METHODS)
@settings(max_examples=10, deadline=None)
@given(rates=st.lists(st.floats(MIN_RATE * 2, MAX_RATE), min_size=20, max_size=40))
def test_rate_changes_are_click_free(cls: StretcherClass, rates: list[float]):
    amp, f = 0.5, 440.0
    s = cls(amp * tone([f], 12.0), SR)
    y = render(s, np.array(rates), 512 * len(rates), block=512)[:, 0]
    sine_step = amp * 2 * np.pi * f / SR  # largest step of the sine itself
    assert np.abs(np.diff(y)).max() < 1.5 * sine_step
    assert np.abs(middle(y)).max() < 1.2 * amp


@pytest.mark.parametrize("cls", METHODS)
def test_seeks_crossfade_without_clicks(cls: StretcherClass):
    amp = 0.5
    x = np.r_[amp * tone([440.0], 2.0), amp * tone([660.0], 2.0)[::-1]].astype(np.float32)
    s = cls(x, SR)
    targets = {20: 3.1 * SR, 40: 0.37 * SR, 60: 2.6 * SR, 61: 1.2 * SR}
    y = render(s, 1.1, 512 * 80, seeks=targets)[:, 0]
    sine_step = amp * 2 * np.pi * 660.0 / SR
    assert np.abs(np.diff(y)).max() < 1.5 * sine_step
    # after a seek the stretcher plays from the new spot
    s.seek(0.5 * SR)
    s.process(s.frame, 1.0)
    assert s.position == pytest.approx(0.5 * SR + s.frame, abs=s.hop)
    assert dominant(s.process(4096, 1.0)[:, 0]) == pytest.approx(440.0, abs=3.0)


@pytest.mark.parametrize("cls", METHODS)
def test_hard_seek_starts_exactly_there(cls: StretcherClass):
    x = tone([300.0, 450.0], 2.0).astype(np.float32) * 0.2
    s = cls(x, SR)
    s.seek(12345, crossfade=False)
    np.testing.assert_allclose(s.process(4096, 1.0)[:, 0], x[12345 : 12345 + 4096], atol=1e-5)


@pytest.mark.parametrize("cls", METHODS)
@pytest.mark.parametrize("rate", [0.7, 1.6])
def test_block_size_does_not_matter_at_a_fixed_rate(cls: StretcherClass, rate: float):
    rng = np.random.default_rng(1)
    x = 0.3 * tone([261.6, 329.6, 392.0], 2.0) + 0.02 * rng.standard_normal(2 * SR)
    n = SR
    ref = render(cls(x, SR), rate, n, block=n)
    s = cls(x, SR)
    sizes = rng.integers(1, 2000, size=200)
    parts, total = [], 0
    for size in sizes:
        parts.append(s.process(int(size), rate))
        total += size
        if total >= n:
            break
    np.testing.assert_allclose(np.concatenate(parts)[:n], ref, atol=1e-6)


@pytest.mark.parametrize("cls", METHODS)
def test_block_size_barely_matters_for_a_rate_ramp(cls: StretcherClass):
    x = 0.3 * tone([261.6, 392.0], 6.0)

    def play(block: int) -> tuple[float, np.ndarray]:
        s = cls(x, SR)
        out = [s.process(block, 0.6 + 0.8 * s.position / len(x)) for _ in range(3 * SR // block)]
        return s.position, np.concatenate(out)[:, 0]

    pos_small, y_small = play(128)
    pos_big, y_big = play(1024)
    assert pos_small == pytest.approx(pos_big, abs=0.02 * SR)  # WSOLA frames may move ±12 ms
    assert np.sqrt(np.mean(y_small**2)) == pytest.approx(np.sqrt(np.mean(y_big**2)), rel=0.05)


def test_phase_vocoder_resets_phases_at_hits():
    rng = np.random.default_rng(2)
    x = 0.1 * tone([220.0], 4.0)
    for k in range(1, 4):  # three noise bursts on a quiet tone
        a = k * SR
        x[a : a + 2000] += rng.standard_normal(2000) * np.exp(-np.arange(2000) / 300)
    s = PhaseVocoder(x, SR)
    render(s, 0.8, 4 * SR)
    assert s.transients == 3
    quiet = PhaseVocoder(x, SR, transient_threshold=None)
    render(quiet, 0.8, 4 * SR)
    assert quiet.transients == 0


def test_latency_is_a_few_tens_of_ms():
    for sample_rate in (44100, 48000):
        s = PhaseVocoder(np.zeros(1000), sample_rate)
        assert s.frame == 2048
        assert 0.02 < s.latency / sample_rate < 0.04
        assert Wsola(np.zeros(1000), sample_rate).latency < s.latency
    assert frame_size(22050, 0.046) == 1024


def test_bad_input_is_rejected():
    with pytest.raises(ValueError, match="source"):
        PhaseVocoder(np.zeros((2, 3, 4)), SR)
    with pytest.raises(ValueError, match="hop"):
        PhaseVocoder(np.zeros(100), SR, frame=1002)


@pytest.mark.parametrize("method", ["pv", "wsola"])
def test_faster_than_realtime(method: str):
    # ~35x (pv) and ~70x (wsola) on an M1 with 512-sample blocks; generous for CI
    assert realtime_factor(method, seconds=3.0, block=256) > 5


# --------------------------------------------------------------------------- steering


def bar_map() -> BarMap:
    """Four 4/4 bars: 2 s, 2 s, 1 s and 2 s long in the recording, 1 s lead-in."""
    starts = [1.0, 3.0, 5.0, 6.0]
    qpms = [120.0, 120.0, 240.0, 120.0]
    bars = tuple(
        BarTiming(str(i + 1), 4.0 * i, s, q, 1.0, accompaniment_rests=False)
        for i, (s, q) in enumerate(zip(starts, qpms, strict=True))
    )
    return BarMap("rec.wav", 9.0, 1.0, bars)


def test_steer_maps_quarters_to_recording_time():
    steer = Steer(bar_map())
    assert steer.seconds_at(0.0) == 1.0
    assert steer.seconds_at(6.0) == 4.0
    assert steer.seconds_at(10.0) == 5.5
    assert steer.seconds_at(14.0) == 7.0  # last bar from its tempo
    assert steer.seconds_per_quarter(9.0) == 0.25


def test_steer_rate_is_soloist_over_recording_tempo():
    steer = Steer(bar_map())
    on_time = steer.update(2.0, 90.0, heard=2.0)
    assert on_time.seek is None
    assert on_time.rate == pytest.approx(0.75)  # 90 QPM against the recording's 120
    fast_bar = steer.update(9.0, 120.0, heard=5.25)
    assert fast_bar.rate == pytest.approx(0.5)  # the recording plays this bar at 240


def test_steer_nudges_small_errors_and_seeks_big_ones():
    steer = Steer(bar_map(), SteerConfig(seek_threshold=1.0, horizon=2.0, latency=0.1))
    behind = steer.update(2.0, 120.0, heard=1.8)  # recording lags by 0.2 s
    assert behind.seek is None
    assert behind.rate == pytest.approx(1.1)
    ahead = steer.update(2.0, 120.0, heard=2.9)
    assert ahead.rate == pytest.approx(0.75)  # clipped to -25 %
    restart = steer.update(0.0, 120.0, heard=6.0)
    assert restart.seek == pytest.approx(1.0 + 0.1)
    assert restart.error == pytest.approx(-5.0)


def test_steer_keeps_a_stretcher_with_the_soloist():
    """Closed loop: a soloist at 100 QPM, the recording at 120; the error settles."""
    rate_sr = 8000
    steer = Steer(bar_map(), SteerConfig(latency=0.0))
    s = PhaseVocoder(np.zeros(10 * rate_sr, dtype=np.float32), rate_sr)
    s.seek(1.2 * rate_sr, crossfade=False)  # starts 0.2 s off
    block = 256
    for b in range(4 * rate_sr // block):
        position = 100.0 / 60.0 * b * block / rate_sr
        cmd = steer.update(position, 100.0, s.position / rate_sr)
        if cmd.seek is not None:
            s.seek(cmd.seek * rate_sr)
        s.process(block, cmd.rate)
    assert abs(cmd.error) < 0.05


# --------------------------------------------------------------------------- CLI


def test_cli_renders_a_ramp(tmp_path: Path):
    src = tmp_path / "in.wav"
    sf.write(src, np.stack([tone([440.0], 2.0), tone([550.0], 2.0)], axis=1) * 0.3, SR)
    out = tmp_path / "out.wav"
    args = ["accompany", "stretch", str(src), str(out), "--rate", "0.5", "--to-rate", "1.5"]
    result = CliRunner().invoke(app, [*args, "--seek", "0.5=1.0"])
    assert result.exit_code == 0, result.output
    assert "realtime factor" in result.output
    y, sample_rate = sf.read(out)
    assert sample_rate == SR
    assert y.shape[1] == 2
    assert 1.0 * SR < len(y) < 4.0 * SR
    bad = CliRunner().invoke(app, ["accompany", "stretch", str(src), str(out), "--seek", "x"])
    assert bad.exit_code != 0


def test_cli_benchmark():
    result = CliRunner().invoke(app, ["accompany", "stretch-bench", "--seconds", "1"])
    assert result.exit_code == 0, result.output
    assert "wsola" in result.output
