from __future__ import annotations

from typing import TYPE_CHECKING

import mido
import numpy as np
import pytest
import soundfile as sf
from typer.testing import CliRunner

from recordtime import Score
from recordtime.accompany import AlignConfig, BarGrid, BarMap, align_recording, load_parts
from recordtime.accompany.align import dtw_path
from recordtime.audio.synth import AdditivePiano
from recordtime.cli import app

if TYPE_CHECKING:
    from pathlib import Path

SR = 22050
FAST = AlignConfig(hop=1024, n_fft=4096, frames_per_quarter=4)
"""Finer resolution than the defaults, for short test pieces."""
CHORDS = [
    (48, 60, 64, 67),
    (45, 57, 60, 64),
    (41, 53, 57, 60),
    (43, 55, 59, 62),
    (50, 62, 65, 69),
    (52, 64, 67, 71),
    (46, 58, 62, 65),
    (44, 56, 60, 63),
]
"""Eight triads (with bass) to draw the accompaniment's chords from."""


def accompaniment(n_bars: int = 16, rest_bars: tuple[int, ...] = (9, 10, 11, 12)) -> Score:
    """A chord on every quarter, except in ``rest_bars`` (1-based), where the soloist plays."""
    order = np.random.default_rng(7).integers(len(CHORDS), size=n_bars * 4)
    onset, duration, pitch = [], [], []
    for q in range(n_bars * 4):
        if q // 4 + 1 in rest_bars:
            continue
        chord = CHORDS[order[q]]
        onset += [q] * len(chord)
        duration += [0.9] * len(chord)
        pitch += list(chord)
    return Score.from_arrays(onset, duration, pitch, name="accompaniment")


def perform(
    score: Score,
    bar_seconds: list[float],
    *,
    lead_in: float = 2.0,
    skip: tuple[int, ...] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """Render the score with the given length per bar; bars in ``skip`` are left out.

    Returns the audio and the true start time of every bar (NaN for skipped bars).
    """
    starts = np.full(len(bar_seconds), np.nan)
    t = lead_in
    for i, length in enumerate(bar_seconds):
        if i + 1 in skip:
            continue
        starts[i] = t
        t += length
    bar = (score.onset // 4).astype(int)
    keep = ~np.isin(bar + 1, skip)
    within = (score.onset - bar * 4) / 4
    lengths = np.asarray(bar_seconds)[bar]
    on = starts[bar] + within * lengths
    notes = np.zeros(
        int(keep.sum()),
        dtype=[("onset", "f8"), ("offset", "f8"), ("pitch", "i2"), ("velocity", "i2")],
    )
    notes["onset"] = on[keep]
    notes["offset"] = on[keep] + score.duration[keep] / 4 * lengths[keep]
    notes["pitch"] = score.pitch[keep]
    notes["velocity"] = 70
    audio = AdditivePiano(seed=1).render(notes, SR)
    tail = np.zeros(int(1.5 * SR))
    return np.r_[audio, tail].astype(np.float32), starts


def tempo_curve(n_bars: int = 16) -> list[float]:
    """Slower first half, faster second half, a long solo in bars 9-12."""
    lengths = [2.4] * 8 + [3.5, 3.0, 3.2, 4.1] + [1.8] * (n_bars - 12)
    return lengths[:n_bars]


def test_dtw_path_recovers_a_stretch():
    a = np.repeat(np.arange(20), 1)
    b = np.repeat(np.arange(20), 3)
    cost = (a[:, None] != b[None, :]).astype(float)
    path = dtw_path(cost)
    assert tuple(path[0]) == (0, 0)
    assert tuple(path[-1]) == (19, 59)
    assert np.all(np.diff(path, axis=0) >= 0)
    assert cost[path[:, 0], path[:, 1]].sum() == 0


def test_align_finds_bar_starts_lead_in_and_reentry():
    score = accompaniment()
    audio, truth = perform(score, tempo_curve())
    bar_map = align_recording(score, BarGrid.regular(16), audio, SR, config=FAST, name="x")

    assert bar_map.lead_in == pytest.approx(2.0, abs=0.1)
    starts = np.array([b.start for b in bar_map.bars])
    rest = np.array([b.accompaniment_rests for b in bar_map.bars])
    assert rest.tolist() == [8 <= i <= 11 for i in range(16)]
    playing_error = np.abs(starts - truth)[~rest]
    assert playing_error.max() < 0.15, playing_error
    # the solo bars are spread over the silence, ending at the orchestra's re-entry
    assert np.all(np.diff(starts) > 0)
    assert abs(starts[12] - truth[12]) < 0.15
    assert all(b.confidence is None for b in bar_map.bars if b.accompaniment_rests)
    assert bar_map.cuts == ()
    assert not any(b.skipped for b in bar_map.bars)


def test_dtw_path_jumps_only_with_a_penalty():
    a = np.r_[np.arange(10), np.arange(20, 30)]  # rows 10-19 never occur in b
    rows = np.arange(30)
    cost = (rows[:, None] != a[None, :]).astype(float)
    plain = dtw_path(cost)
    jumped = dtw_path(cost, jump_penalty=2.0)
    assert np.diff(plain[:, 0]).max() == 1
    assert np.diff(jumped[:, 0]).max() == 11  # from row 9 straight to row 20
    assert cost[jumped[:, 0], jumped[:, 1]].sum() == 0


def test_align_reports_a_cut():
    score = accompaniment(rest_bars=())
    audio, truth = perform(score, [2.4] * 16, skip=(6, 7, 8))
    bar_map = align_recording(score, BarGrid.regular(16), audio, SR, config=FAST)

    assert len(bar_map.cuts) == 1
    cut = bar_map.cuts[0]
    assert (cut.first_bar, cut.last_bar) == ("6", "8")
    assert cut.at == pytest.approx(truth[8], abs=0.2)
    assert bar_map.bars[8].start == pytest.approx(truth[8], abs=0.15)


def test_bar_map_json_round_trip(tmp_path: Path):
    score = accompaniment(n_bars=8, rest_bars=())
    audio, _ = perform(score, [2.0] * 8)
    bar_map = align_recording(score, BarGrid.regular(8), audio, SR, config=FAST, parts=("P2",))
    path = tmp_path / "map.json"
    bar_map.to_json(path)
    again = BarMap.from_json(path)
    assert again == bar_map
    mid = again.seconds_at(np.array([0.0, 2.0, 4.0]))
    assert mid[1] == pytest.approx((mid[0] + mid[2]) / 2)


def test_bar_grid_validates():
    with pytest.raises(ValueError, match="increase"):
        BarGrid(("1", "2"), np.array([0.0, 0.0]), 4.0)
    assert BarGrid.regular(3, 3.0).length(2) == 3.0


def two_part_midi(path: Path, score: Score) -> None:
    """MIDI with a soloist track (P1) and the accompaniment as a second track (P2)."""
    mf = mido.MidiFile(ticks_per_beat=480)
    solo = mido.MidiTrack()
    solo.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    for _ in range(int(score.end)):
        solo.append(mido.Message("note_on", note=84, velocity=64, time=0))
        solo.append(mido.Message("note_off", note=84, velocity=0, time=480))
    accomp = mido.MidiTrack()
    accomp.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    events = []
    for on, dur, pitch in zip(score.onset, score.duration, score.pitch, strict=True):
        on_tick, off_tick = round(float(on) * 480), round(float(on + dur) * 480)
        events += [(on_tick, 1, int(pitch)), (off_tick, 0, int(pitch))]
    now = 0
    for tick, kind, pitch in sorted(events):
        msg = "note_on" if kind else "note_off"
        accomp.append(mido.Message(msg, note=pitch, velocity=64 * kind, time=tick - now))
        now = tick
    mf.tracks += [solo, accomp]
    mf.save(path)


def test_load_parts_picks_the_accompaniment(tmp_path: Path):
    score = accompaniment(n_bars=8, rest_bars=())
    two_part_midi(tmp_path / "piece.mid", score)
    notes, bars = load_parts(tmp_path / "piece.mid", ["P2"])
    assert len(notes) == len(score)
    assert bars.numbers == tuple(str(i) for i in range(1, 9))
    with pytest.raises(ValueError, match="unknown part"):
        load_parts(tmp_path / "piece.mid", ["P9"])


def test_cli_align_writes_a_bar_map(tmp_path: Path):
    score = accompaniment(n_bars=8, rest_bars=())
    two_part_midi(tmp_path / "piece.mid", score)
    audio, truth = perform(score, [2.0] * 8)
    sf.write(tmp_path / "minus.wav", audio, SR)
    runner = CliRunner()
    listed = runner.invoke(app, ["accompany", "parts", str(tmp_path / "piece.mid")])
    assert listed.exit_code == 0, listed.output
    assert "P2" in listed.output
    out = tmp_path / "maps" / "minus.json"
    args = ["accompany", "align", str(tmp_path / "piece.mid"), str(tmp_path / "minus.wav")]
    result = runner.invoke(app, [*args, str(out), "--part", "P2"])
    assert result.exit_code == 0, result.output
    bar_map = BarMap.from_json(out)
    assert bar_map.audio == "minus.wav"
    assert bar_map.parts == ("P2",)
    assert len(bar_map.bars) == 8
    # default resolution: ~0.19 s frames
    assert np.abs(np.array([b.start for b in bar_map.bars]) - truth).max() < 0.4
