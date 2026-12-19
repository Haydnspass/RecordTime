from __future__ import annotations

import csv
import json
from dataclasses import replace
from typing import TYPE_CHECKING

import mido
import numpy as np
import pytest
from typer.testing import CliRunner

from recordtime.benchmark import (
    Benchmark,
    CaseKind,
    PieceSpec,
    build_benchmark,
    get_follower,
    make_renderer_factory,
    markdown_table,
    run_benchmark,
    run_case,
    summarize,
)
from recordtime.benchmark.asap import asap_performances, midi_seconds_to_quarters
from recordtime.cli import app
from recordtime.midi import write_score_midi

if TYPE_CHECKING:
    from pathlib import Path

    from recordtime import Score


def write_tempo_midi(path: Path, tempi_qpm: list[float], quarters_each: int = 4) -> None:
    """A MIDI file whose tempo changes every ``quarters_each`` quarters."""
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    for i, qpm in enumerate(tempi_qpm):
        track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(qpm), time=0))
        track.append(mido.Message("note_on", note=60, velocity=64, time=0))
        track.append(mido.Message("note_off", note=60, velocity=0, time=480 * quarters_each))
        del i
    mid.save(str(path))


def test_midi_seconds_to_quarters(tmp_path: Path):
    path = tmp_path / "t.mid"
    write_tempo_midi(path, [60.0, 120.0])  # 4 quarters in 4 s, then 4 quarters in 2 s
    q = midi_seconds_to_quarters(path, np.array([0.0, 2.0, 4.0, 5.0, 6.0]))
    np.testing.assert_allclose(q, [0, 2, 4, 6, 8], atol=1e-9)


@pytest.fixture
def fake_asap(tmp_path: Path, toy_score: Score) -> Path:
    """A minimal ASAP-like folder: one piece, two performances (one with a beat missing)."""
    root = tmp_path / "asap"
    piece = root / "Composer" / "Piece"
    piece.mkdir(parents=True)
    write_score_midi(toy_score.onset, toy_score.duration, toy_score.pitch, piece / "score.mid")
    # score MIDI is written at 120 qpm: quarter q is at q / 2 seconds
    beats_q = np.arange(0, toy_score.end, 1.0)
    (piece / "midi_score_annotations.txt").write_text(
        "".join(f"{q / 2}\t{q / 2}\tb\n" for q in beats_q)
    )
    rows = []
    for name, drop in [("Good01", False), ("Short02", True)]:
        times = 1.0 + beats_q * 0.6  # performed at 100 qpm, starting at 1 s
        if drop:
            times = times[:-1]
        (piece / f"{name}_annotations.txt").write_text("".join(f"{t}\t{t}\tb\n" for t in times))
        perf_onsets = 1.0 + toy_score.onset * 0.6
        write_score_midi(
            perf_onsets * 2, toy_score.duration, toy_score.pitch, piece / f"{name}.mid"
        )
        rows.append(
            {
                "folder": "Composer/Piece",
                "xml_score": "Composer/Piece/score.mid",
                "midi_score": "Composer/Piece/score.mid",
                "midi_performance": f"Composer/Piece/{name}.mid",
                "performance_annotations": f"Composer/Piece/{name}_annotations.txt",
                "midi_score_annotations": "Composer/Piece/midi_score_annotations.txt",
            }
        )
    with (root / "metadata.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return root


def test_asap_performances(fake_asap: Path, toy_score: Score):
    perfs = asap_performances(fake_asap, "Composer/Piece")
    assert [p.name for p in perfs] == ["Good01", "Short02"]
    _, positions = perfs[0].beats()
    np.testing.assert_allclose(positions, np.arange(0, toy_score.end, 1.0), atol=1e-6)
    traj = perfs[0].trajectory()
    np.testing.assert_allclose(traj.position_at([1.0, 1.3]), [0.0, 0.5], atol=1e-6)
    with pytest.raises(ValueError, match="beats"):
        perfs[1].beats()
    with pytest.raises(ValueError, match="no ASAP"):
        asap_performances(fake_asap, "Nobody/Nothing")


def test_piece_spec_parse():
    assert PieceSpec.parse("a/b/Op 48.mxl") == PieceSpec(
        "op-48", __import__("pathlib").Path("a/b/Op 48.mxl")
    )
    spec = PieceSpec.parse("noct=scores/x.mxl@52.5")
    assert (spec.name, str(spec.score), spec.qpm) == ("noct", "scores/x.mxl", 52.5)


@pytest.fixture
def bench(tmp_path: Path, toy_score_midi: Path, fake_asap: Path) -> Benchmark:
    return build_benchmark(
        tmp_path / "bench",
        [PieceSpec.parse(f"toy={toy_score_midi}@90")],
        asap_root=fake_asap,
        asap_pieces=["Composer/Piece"],
        n_performance=2,
        n_practice=1,
        renderer=make_renderer_factory(),
        sample_rate=8000,
        seed=3,
    )


def test_build_and_load(bench: Benchmark):
    kinds = [c.kind for c in bench.cases]
    # the real performance with a missing beat is skipped
    assert kinds == [CaseKind.real, CaseKind.performance, CaseKind.performance, CaseKind.practice]
    loaded = Benchmark.load(bench.root)
    assert loaded.cases == bench.cases
    for case in loaded.cases:
        assert (bench.root / case.midi).is_file()
        assert case.audio is not None
        assert (bench.root / case.audio).is_file()
        truth, eval_times = case.load_truth(bench.root)
        assert len(eval_times) > 0
        assert not np.any(np.isnan(truth.position_at(eval_times)))
    with pytest.raises(FileExistsError):
        build_benchmark(bench.root, asap_root=None)


def test_build_is_reproducible(tmp_path: Path, toy_score_midi: Path):
    def build(name: str) -> Benchmark:
        return build_benchmark(
            tmp_path / name,
            [PieceSpec("toy", toy_score_midi, 90.0)],
            n_performance=1,
            n_practice=1,
            seed=7,
        )

    a, b = build("a"), build("b")
    for ca, cb in zip(a.cases, b.cases, strict=True):
        _, ea = ca.load_truth(a.root)
        _, eb = cb.load_truth(b.root)
        np.testing.assert_array_equal(ea, eb)
        assert (a.root / ca.midi).read_bytes() == (b.root / cb.midi).read_bytes()


def test_run_and_summarize(bench: Benchmark):
    rows = run_benchmark(bench, ["sequential"])
    assert len(rows) == len(bench.cases)
    assert all(r["error"] is None for r in rows)
    real = next(r for r in rows if r["kind"] == "real")
    assert real["within_50ms"] > 0.9  # clean performance: the naive follower is exact
    summary = summarize(rows)
    assert {s["kind"] for s in summary} == {"performance", "practice", "real"}
    table = markdown_table(summary)
    assert table.count("\n") == 1 + len(summary)
    assert "sequential" in table


def test_follower_lookup_and_failures(bench: Benchmark, tmp_path: Path):
    assert get_follower("mm-audio-arzt").input == "audio"
    with pytest.raises(ValueError, match="unknown follower"):
        get_follower("mm-video-arzt")
    with pytest.raises(ValueError, match="unknown follower"):
        run_benchmark(bench, ["nope"])
    case = bench.cases[0]
    # a follower that crashes is recorded, not raised
    broken = replace(case, score="missing.mid")
    row = run_case(bench.root, broken, "sequential")
    assert row["error"] is not None
    assert "traceback" in row
    no_audio = replace(case, audio=None)
    assert run_case(bench.root, no_audio, "mm-audio-arzt")["error"] == "no audio in this benchmark"
    del tmp_path


def test_cli_benchmark(tmp_path: Path, toy_score_midi: Path):
    runner = CliRunner()
    root = tmp_path / "b"
    result = runner.invoke(
        app,
        [
            "benchmark",
            "build",
            str(root),
            "-s",
            f"toy={toy_score_midi}@80",
            "--n-performance",
            "1",
            "--n-practice",
            "1",
            "--no-audio",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "2 cases" in result.output
    result = runner.invoke(
        app, ["benchmark", "run", str(root), "-f", "sequential", "--kind", "practice"]
    )
    assert result.exit_code == 0, result.output
    rows = [
        json.loads(line) for line in (root / "results" / "results.jsonl").read_text().splitlines()
    ]
    assert [r["kind"] for r in rows] == ["practice"]
    assert (root / "results" / "summary.md").read_text().startswith("| Follower")

    assert runner.invoke(app, ["benchmark", "build", str(tmp_path / "c")]).exit_code != 0
    bad = runner.invoke(app, ["benchmark", "build", str(tmp_path / "d"), "-s", "missing.mid"])
    assert bad.exit_code != 0
    assert runner.invoke(app, ["benchmark", "run", str(root), "-f", "nope"]).exit_code != 0


def test_beats_without_notes_are_not_evaluated(tmp_path: Path):
    from recordtime.benchmark.dataset import _beats_with_notes

    midi = tmp_path / "p.mid"
    write_score_midi(
        np.array([0.0, 2.0, 2.5]), np.array([4.0, 0.5, 0.5]), np.array([60, 62, 64]), midi
    )
    # at 120 qpm: notes at 0, 1.0 and 1.25 s; beats every 0.5 s
    beats = np.arange(0.0, 2.0, 0.5)
    np.testing.assert_allclose(_beats_with_notes(beats, midi), [0.0, 1.0])
