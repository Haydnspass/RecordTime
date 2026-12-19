from __future__ import annotations

import csv
import json
from concurrent.futures import Future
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
    # the "MusicXML" differs (as with a pickup): followers must not get it
    write_score_midi(
        toy_score.onset + 0.5, toy_score.duration, toy_score.pitch, piece / "xml_score.mid"
    )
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
                "xml_score": "Composer/Piece/xml_score.mid",
                "midi_score": "Composer/Piece/score.mid",
                "midi_performance": f"Composer/Piece/{name}.mid",
                "performance_annotations": f"Composer/Piece/{name}_annotations.txt",
                "midi_score_annotations": "Composer/Piece/midi_score_annotations.txt",
                "maestro_audio_performance": "" if drop else f"{{maestro}}/2017/{name}.wav",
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


def test_recorded_cases_use_maestro_audio(tmp_path: Path, fake_asap: Path):
    import soundfile as sf

    maestro = tmp_path / "maestro"
    (maestro / "2017").mkdir(parents=True)
    t = np.arange(int(44_100 * 2.0)) / 44_100
    stereo = np.stack([0.5 * np.sin(2 * np.pi * 440 * t)] * 2, axis=1)
    sf.write(maestro / "2017" / "Good01.wav", stereo, 44_100)

    bench = build_benchmark(
        tmp_path / "bench",
        asap_root=fake_asap,
        asap_pieces=["Composer/Piece"],
        maestro_root=maestro,
        sample_rate=8000,
    )
    assert [c.kind for c in bench.cases] == [CaseKind.real, CaseKind.recorded]
    recorded = bench.cases[1]
    assert recorded.audio is not None
    audio, rate = sf.read(bench.root / recorded.audio)
    assert rate == 8000
    assert audio.ndim == 1
    assert len(audio) == 16_000
    # MIDI followers skip recorded cases (same MIDI as the real case); audio ones do not
    tasks = run_benchmark(bench, ["sequential"])
    assert {r["kind"] for r in tasks} == {"real"}


def test_parallel_run_passes_the_score_soundfont(tmp_path: Path, monkeypatch, toy_score_midi):
    """Regression: worker processes once ran without the score SoundFont."""
    from recordtime.benchmark import runner

    seen = []

    def fake_run_case(root, case, name, *, grace_s, score_soundfont):
        seen.append(score_soundfont)
        return {"error": "x", "follower": name, "case": case.id}

    class InlinePool:
        def __init__(self, _jobs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def submit(self, fn, *args, **kwargs):
            future = Future()
            future.set_result(fn(*args, **kwargs))
            return future

    bench = build_benchmark(
        tmp_path / "b", [PieceSpec.parse(str(toy_score_midi))], n_performance=1, n_practice=0
    )
    monkeypatch.setattr(runner, "run_case", fake_run_case)
    monkeypatch.setattr(runner, "ProcessPoolExecutor", InlinePool)
    sf2 = tmp_path / "piano.sf2"
    runner.run_benchmark(bench, ["sequential"], jobs=2, score_soundfont=sf2)
    assert seen == [sf2]


def test_split_pieces_keeps_variants_and_own_pieces_apart():
    from recordtime.benchmark.splits import split_pieces

    folders = [f"Big/Piece_{i}" for i in range(20)] + [
        "Big/Piece_3_no_repeat",
        "Rare/Only",
        "Chopin/Ballades/1",
        "Chopin/Etudes/1",
    ]
    split = split_pieces(folders, min_composer_pieces=5)
    assert split["Big/Piece_3"] == split["Big/Piece_3_no_repeat"]
    assert split["Rare/Only"] == "test"  # a composer with few pieces is held out
    assert split["Chopin/Ballades/1"] == "own"
    big = [split[f"Big/Piece_{i}"] for i in range(20)]
    assert big.count("val") == 3
    assert big.count("test") == 3
    assert split == split_pieces(list(reversed(folders)), min_composer_pieces=5)
    assert split != split_pieces(folders, min_composer_pieces=5, seed=1)


def test_build_groups_cases_by_split(tmp_path: Path, fake_asap: Path, toy_score_midi):
    from recordtime.benchmark.splits import read_split, write_split

    split_file = tmp_path / "split.json"
    write_split(split_file, {"Composer/Piece": "val"}, seed=0)
    assert read_split(split_file) == {"Composer/Piece": "val"}
    out = tmp_path / "bench"
    result = CliRunner().invoke(
        app,
        [
            "benchmark",
            "build",
            str(out),
            "-s",
            str(toy_score_midi),
            "--asap-root",
            str(fake_asap),
            "--split-file",
            str(split_file),
            "--split",
            "val",
            "--simulate-asap",
            "--max-real-per-piece",
            "1",
            "--n-performance",
            "1",
            "--n-practice",
            "0",
            "--no-audio",
        ],
    )
    assert result.exit_code == 0, result.output
    bench = Benchmark.load(out)
    by_group = {}
    for case in bench.cases:
        by_group.setdefault(case.group, []).append(case.kind)
    assert by_group == {
        "val": [CaseKind.real, CaseKind.performance],
        "own": [CaseKind.performance],
    }
    rows = run_benchmark(bench, ["sequential"])
    assert {(r["group"], r["kind"]) for r in summarize(rows)} == {
        ("val", "real"),
        ("val", "performance"),
        ("own", "performance"),
    }


def test_fetch_maestro_files_reads_only_wanted_members(tmp_path: Path, monkeypatch):
    import zipfile

    from recordtime.benchmark import maestro

    archive = tmp_path / "m.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("maestro-v3.0.0/2017/a.wav", b"a" * 1000)
        zf.writestr("maestro-v3.0.0/2018/b.wav", b"b" * 500)

    class LocalFile(maestro._HttpFile):
        def __init__(self, url: str, **_):
            self.url, self.pos, self.size = url, 0, archive.stat().st_size
            self.bytes_read = 0

        def readinto(self, buffer):
            with archive.open("rb") as f:
                f.seek(self.pos)
                data = f.read(len(buffer))
            buffer[: len(data)] = data
            self.pos += len(data)
            return len(data)

    monkeypatch.setattr(maestro, "_HttpFile", LocalFile)
    out = tmp_path / "out"
    lines: list[str] = []
    paths = maestro.fetch_maestro_files(out, ["2018/b.wav"], log=lines.append)
    both = maestro.fetch_maestro_files(out, ["2017/a.wav", "2018/b.wav"], parallel=2)
    assert both[0].read_bytes() == b"a" * 1000
    assert lines[0] == "1 files to fetch, 0.0 GB"
    assert lines[-1].startswith("[1/1] 2018/b.wav | 0.00/0.00 GB")
    assert "ETA" in lines[-1]
    assert maestro._fmt_duration(3725) == "1h02m"
    assert paths == [out / "2018" / "b.wav"]
    assert paths[0].read_bytes() == b"b" * 500
    with pytest.raises(KeyError):
        maestro.fetch_maestro_files(out, ["missing.wav"])


def test_a_piece_given_as_score_and_asap_is_simulated_once(
    tmp_path: Path, fake_asap: Path, toy_score_midi
):
    bench = build_benchmark(
        tmp_path / "b",
        [PieceSpec("composer-piece", toy_score_midi)],
        asap_root=fake_asap,
        asap_pieces=["Composer/Piece"],
        simulate_asap=True,
        n_performance=1,
        n_practice=0,
    )
    kinds = [c.kind for c in bench.cases]
    assert kinds.count(CaseKind.performance) == 1
    assert len({c.id for c in bench.cases}) == len(bench.cases)


def test_parallel_build_gives_the_same_benchmark(tmp_path: Path, toy_score_midi):
    import soundfile as sf

    def build(name: str, jobs: int) -> Benchmark:
        return build_benchmark(
            tmp_path / name,
            [PieceSpec.parse(f"toy={toy_score_midi}@90")],
            n_performance=2,
            n_practice=1,
            renderer=make_renderer_factory(),
            sample_rate=8000,
            jobs=jobs,
        )

    serial, parallel = build("serial", 1), build("parallel", 2)
    assert serial.cases == parallel.cases
    for a, b in zip(serial.cases, parallel.cases, strict=True):
        assert a.audio is not None
        assert b.audio is not None
        np.testing.assert_array_equal(
            sf.read(serial.root / a.audio)[0], sf.read(parallel.root / b.audio)[0]
        )


def test_maestro_training_files_leave_out_held_out_pieces(tmp_path: Path):
    from recordtime.benchmark.splits import maestro_training_files, title_key

    assert title_key("Frédéric Chopin", "Nocturne in C Minor, Op. 48 No. 1") == title_key(
        "Frederic Chopin", "Nocturne Op. 48 No. 1 in C Minor"
    )
    maestro_csv = tmp_path / "maestro.csv"
    rows = [
        ("Frédéric Chopin", "Ballade No. 1 in G Minor, Op. 23", "train", "a.wav"),  # own
        ("Frédéric Chopin", "Etude Op. 10 No. 1", "train", "b.wav"),  # ASAP val piece
        ("Frédéric Chopin", "Etude Op. 10, No. 1 in C Major", "train", "c.wav"),  # same
        ("Franz Liszt", "Mephisto Waltz", "train", "d.wav"),  # fine
        ("Franz Liszt", "La Campanella", "validation", "e.wav"),  # not MAESTRO train
    ]
    with maestro_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "canonical_composer",
                "canonical_title",
                "split",
                "midi_filename",
                "audio_filename",
                "duration",
            ]
        )
        for composer, title, split, audio in rows:
            w.writerow([composer, title, split, audio.replace(".wav", ".midi"), audio, 3600])
    asap = tmp_path / "asap"
    asap.mkdir()
    with (asap / "metadata.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["folder", "maestro_audio_performance"])
        w.writerow(["Chopin/Etudes_op_10/1", "{maestro}/b.wav"])
    split = {"Chopin/Etudes_op_10/1": "val"}
    safe = maestro_training_files(maestro_csv, asap, split)
    assert [r["audio_filename"] for r in safe] == ["d.wav"]
    assert maestro_training_files(maestro_csv, asap, split, hours=0.5) == safe


def test_asap_cases_use_the_score_midi(tmp_path: Path, fake_asap: Path, toy_score_midi):
    """The annotations refer to ASAP's score MIDI (repeats written out, pickups kept)."""
    bench = build_benchmark(
        tmp_path / "b",
        [PieceSpec("composer-piece", toy_score_midi)],
        asap_root=fake_asap,
        asap_pieces=["Composer/Piece"],
        n_performance=1,
        n_practice=0,
    )
    scores = {c.score for c in bench.cases}
    assert scores == {"composer-piece/score.mid"}
    assert (bench.root / "composer-piece" / "score.mid").read_bytes() == (
        fake_asap / "Composer" / "Piece" / "score.mid"
    ).read_bytes()
