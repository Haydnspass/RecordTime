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


# --------------------------------------------------------------------------- realistic tempo
# Rates a live player asks of a recording (ASAP: 3641 pairs of performances of the same
# piece): global ratio p90 13 %; one-bar deviation p90 22 %; rate change p90 34 %/s,
# p99 170 %/s (3 % per 30 ms); ritardandi up to 76 % slower over two bars (p99).

BLOCK = 1323  # 30 ms at 44.1 kHz


def _scenario(name: str, n_blocks: int) -> np.ndarray:
    t = np.arange(n_blocks) * BLOCK / SR
    if name == "constant 0.9":
        return np.full(n_blocks, 0.9)
    if name == "constant 1.1":
        return np.full(n_blocks, 1.1)
    if name == "drift":  # +-10 % sinusoid over 8 s
        return 1.0 + 0.1 * np.sin(2 * np.pi * t / 8.0)
    if name == "ritardando":  # 1.0 -> 0.5 over 3 s
        return np.interp(t, [0.5, 3.5], [1.0, 0.5])
    if name == "fermata":  # down to 0.3 for 1 s, then back
        return np.interp(t, [1.0, 1.3, 2.3, 2.6], [1.0, 0.3, 0.3, 1.0])
    if name == "jitter":  # a new rate every block, steps of 3 % per 30 ms
        steps = np.random.default_rng(4).choice([-0.03, 0.03], size=n_blocks)
        rates = np.empty(n_blocks)
        rates[0] = 1.0
        for i in range(1, n_blocks):  # bounce off 0.6 and 1.6
            r = rates[i - 1] * (1 + steps[i])
            rates[i] = r if 0.6 < r < 1.6 else rates[i - 1] * (1 - steps[i])
        return rates
    raise ValueError(name)


SCENARIOS = ["constant 0.9", "constant 1.1", "drift", "ritardando", "fermata", "jitter"]


@pytest.mark.parametrize("cls", METHODS)
@pytest.mark.parametrize("name", SCENARIOS)
def test_realistic_tempo(cls: StretcherClass, name: str):
    f0 = 196.0
    harmonics = [f0 * k for k in range(1, 6)]
    x = (0.15 * tone(harmonics, 12.0, [1.0, 0.7, 0.5, 0.35, 0.25])).astype(np.float32)
    n_blocks = round(8.0 * SR / BLOCK)
    rates = _scenario(name, n_blocks)
    s = cls(x, SR)
    start = s.position
    y = render(s, rates, n_blocks * BLOCK, block=BLOCK)[:, 0]

    # pitch: every 0.5 s window still has its fundamental and partials where they were
    win = SR // 2
    for a in range(4096, len(y) - win, win):
        freqs, mag = spectrum(y[a : a + win])
        assert dominant(y[a : a + win]) == pytest.approx(f0, abs=2.0)
        for h in harmonics[1:3]:
            near = (freqs > h - 20) & (freqs < h + 20)
            assert freqs[near][np.argmax(mag[near])] == pytest.approx(h, abs=2.0)

    # clicks: no step larger than the source's own largest step
    assert np.abs(np.diff(y)).max() < 1.2 * np.abs(np.diff(x)).max()

    # duration: the source played equals the integral of the rate over output time,
    # i.e. each source second takes 1 / rate output seconds
    played = s.position - start
    expected = float(np.sum(rates) * BLOCK) + (1 - rates[0]) * s.frame / 2
    # the heard position trails the newest frames by ~half a frame of rate change
    slack = s.hop + s.frame / 2 * float(np.abs(np.diff(rates[-8:])).max(initial=0)) + 0.02 * SR
    assert played == pytest.approx(expected, abs=slack)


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
    assert steer.source_seconds(0.0) == 1.0
    np.testing.assert_allclose(steer.source_seconds([6.0, 10.0, 14.0]), [4.0, 5.5, 7.0])
    assert steer.recording_qps(9.0) == 4.0  # the 1 s bar
    assert steer.recording_qps(14.0) == 2.0  # last bar from its tempo


def test_steer_rate_is_controller_over_recording_tempo():
    steer = Steer(bar_map())
    assert steer.rate(2.0, 1.5) == pytest.approx(0.75)  # 90 QPM against 120
    np.testing.assert_allclose(steer.rate([9.0, 13.0], [2.0, 2.0]), [0.5, 1.0])


def test_steer_holds_through_a_cut():
    bars = (
        BarTiming("1", 0.0, 1.0, 120.0, 1.0, accompaniment_rests=False),
        BarTiming("2", 4.0, 3.0, None, None, accompaniment_rests=False, skipped=True),
        BarTiming("3", 8.0, 3.0, 120.0, 1.0, accompaniment_rests=False),
    )
    steer = Steer(BarMap("rec.wav", 6.0, 1.0, bars))
    assert steer.source_seconds(6.0) == 3.0
    assert steer.rate(6.0, 2.0) == 0.0
    assert np.isinf(steer.recording_qps(6.0))


def test_steer_drives_a_stretcher_along_the_score():
    """Score tempo 100 QPM against a recording at 120 and 240: the stretcher keeps up."""
    sr = 8000
    steer = Steer(bar_map())
    s = PhaseVocoder(np.zeros(10 * sr, dtype=np.float32), sr)
    s.seek(float(steer.source_seconds(0.0)) * sr, crossfade=False)
    block, qps = 80, 100 / 60
    for b in range(int(14.0 / qps * sr) // block):
        s.process(block, float(steer.rate(qps * b * block / sr, qps)))
    q_end = qps * (b + 1) * block / sr
    assert s.position / sr == pytest.approx(float(steer.source_seconds(q_end)), abs=0.03)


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
