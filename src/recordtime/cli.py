"""Command line interface: ``recordtime --help``."""

from __future__ import annotations

import os
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(no_args_is_help=True, help="Score following for piano.")
DEFAULT_JOBS = max(1, (os.cpu_count() or 2) - 1)
"""Worker processes by default: all cores but one."""

bench_app = typer.Typer(no_args_is_help=True, help="Build and run the follower benchmark.")
app.add_typer(bench_app, name="benchmark")
transcribe_app = typer.Typer(
    no_args_is_help=True, help="Train and evaluate the real-time transcriber."
)
app.add_typer(transcribe_app, name="transcribe")
accompany_app = typer.Typer(
    no_args_is_help=True, help="Prepare accompaniment recordings (minus-one tracks)."
)
app.add_typer(accompany_app, name="accompany")


class Mode(StrEnum):
    """Simulation mode."""

    performance = "performance"
    practice = "practice"


class StretchMethod(StrEnum):
    """Time-stretching algorithm (mirrors ``recordtime.accompany.Method``)."""

    pv = "pv"
    wsola = "wsola"


@app.command()
def info(score: Annotated[Path, typer.Argument(exists=True, dir_okay=False)]) -> None:
    """Print a short summary of a score file."""
    from recordtime.repeats import ambiguous_events, repeated_sections  # noqa: PLC0415
    from recordtime.score import load_score  # noqa: PLC0415

    s = load_score(score)
    typer.echo(f"{s.name}: {len(s)} notes, {len(s.events)} events, {s.end:.1f} quarters")
    reps = repeated_sections(s)
    if reps:
        typer.echo(
            f"{len(reps)} repeated passage(s) of 8+ events; after a restart a follower may "
            "not know which one is played (positions in quarters):"
        )
        for r in sorted(reps, key=lambda r: -r.quarters)[:10]:
            a, b = r.first_span, r.second_span
            typer.echo(f"  {a[0]:.1f}-{a[1]:.1f} = {b[0]:.1f}-{b[1]:.1f}  ({r.n_events} events)")
    amb = ambiguous_events(s, context=4)
    typer.echo(f"{amb.mean():.0%} of events look the same elsewhere after 4 events of context")


@app.command()
def simulate(
    score: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Score file.")],
    out_dir: Annotated[Path, typer.Argument(file_okay=False, help="Output directory.")],
    n: Annotated[int, typer.Option(min=1, help="Number of performances.")] = 1,
    mode: Annotated[
        Mode, typer.Option(help="Clean run-through or practice session.")
    ] = Mode.practice,
    qpm: Annotated[float, typer.Option(min=1, help="Nominal tempo, quarters per minute.")] = 72.0,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
) -> None:
    """Simulate performances of a score: writes ``.mid`` plus ground truth ``.npz``."""
    import numpy as np  # noqa: PLC0415

    from recordtime.score import load_score  # noqa: PLC0415
    from recordtime.simulate import SimulationConfig, simulate_performance  # noqa: PLC0415

    s = load_score(score)
    config = (
        SimulationConfig.practice(qpm)
        if mode is Mode.practice
        else SimulationConfig.performance(qpm)
    )
    rngs = np.random.default_rng(seed).spawn(n)
    for i, rng in enumerate(rngs):
        perf = simulate_performance(s, config, rng)
        midi_path, _ = perf.save(out_dir, f"{s.name}_{mode}_{i:04d}")
        typer.echo(
            f"{midi_path.name}: {perf.duration:6.1f} s, {len(perf.passages)} passages, "
            f"{len(perf.notes)} notes"
        )


@app.command()
def render(
    inputs: Annotated[
        list[Path],
        typer.Argument(exists=True, help="Performance MIDI files, or directories of them."),
    ],
    out_dir: Annotated[Path, typer.Option("--out", "-o", file_okay=False)] = Path("audio"),
    soundfont: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            dir_okay=False,
            envvar="RECORDTIME_SOUNDFONT",
            help="SoundFont (.sf2) for FluidSynth; without one the additive synth is used.",
        ),
    ] = None,
    augment: Annotated[bool, typer.Option(help="Random room, mic EQ and noise.")] = True,
    random_timbre: Annotated[
        bool, typer.Option(help="Randomize the additive synth's timbre per file.")
    ] = True,
    onset_compensation: Annotated[
        bool,
        typer.Option(help="Schedule SoundFont notes early by their measured onset delay."),
    ] = True,
    sample_rate: Annotated[int, typer.Option("--sr", min=8000)] = 22_050,
    fmt: Annotated[str, typer.Option("--format", help="flac or wav.")] = "flac",
    seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
) -> None:
    """Render performance MIDI files to audio (``<stem>.<format>`` plus ``.json`` sidecar).

    Audio sample time matches the MIDI clock, so ground truth ``.npz`` files written by
    ``simulate`` stay valid for the rendered audio.
    """
    import numpy as np  # noqa: PLC0415

    from recordtime.audio import (  # noqa: PLC0415
        AdditivePiano,
        AdditivePianoConfig,
        AugmentConfig,
        FluidSynthPiano,
        render_notes,
    )
    from recordtime.midi import read_midi_notes, read_midi_pedal  # noqa: PLC0415

    files = sorted(
        f for p in inputs for f in ([p] if p.is_file() else [*p.glob("*.mid"), *p.glob("*.midi")])
    )
    if not files:
        raise typer.BadParameter("no MIDI files found", param_hint="INPUTS")
    rngs = np.random.default_rng(seed).spawn(len(files))
    for path, rng in zip(files, rngs, strict=True):
        if soundfont is not None:
            renderer = FluidSynthPiano(
                soundfont, onset_delays="auto" if onset_compensation else None
            )
        else:
            cfg = AdditivePianoConfig.sample(rng) if random_timbre else AdditivePianoConfig()
            renderer = AdditivePiano(cfg, seed=int(rng.integers(2**31)))
        rendered = render_notes(
            read_midi_notes(path),
            renderer,
            sample_rate=sample_rate,
            pedal=read_midi_pedal(path),
            augment=AugmentConfig() if augment else None,
            rng=rng,
        )
        out = rendered.save(out_dir / f"{path.stem}.{fmt}")
        typer.echo(f"{out.name}: {rendered.duration:6.1f} s ({rendered.info['renderer']})")


@app.command()
def calibrate(
    soundfonts: Annotated[list[Path], typer.Argument(exists=True, dir_okay=False)],
    preset: Annotated[int, typer.Option(help="SoundFont preset.")] = 0,
    bank: Annotated[int, typer.Option(help="SoundFont bank.")] = 0,
) -> None:
    """Measure SoundFont onset delays and cache them next to each SoundFont.

    ``render`` does this automatically on first use; run it to refresh the cache.
    """
    import numpy as np  # noqa: PLC0415

    from recordtime.audio import FluidSynthPiano  # noqa: PLC0415
    from recordtime.audio.fluid import clear_calibration_cache  # noqa: PLC0415

    clear_calibration_cache()
    for path in soundfonts:
        piano = FluidSynthPiano(path, bank=bank, preset=preset)
        piano.calibration_path.unlink(missing_ok=True)
        table = piano.onset_delay_table()
        assert table is not None
        d = table.delays * 1e3
        typer.echo(
            f"{path.name}: onset delay median {float(np.median(d)):.1f} ms, "
            f"range {d.min():.1f}-{d.max():.1f} ms -> {piano.calibration_path.name}"
        )


@bench_app.command("build")
def benchmark_build(
    out: Annotated[Path, typer.Argument(file_okay=False, help="Output directory.")],
    scores: Annotated[
        list[str] | None,
        typer.Option(
            "--score",
            "-s",
            help="Score to simulate, as [name=]path[@qpm]. Repeat for several pieces.",
        ),
    ] = None,
    asap_root: Annotated[
        Path | None,
        typer.Option(exists=True, file_okay=False, help="Local copy of the ASAP dataset."),
    ] = None,
    asap_pieces: Annotated[
        list[str] | None,
        typer.Option("--asap-piece", help="ASAP folder with real performances to include."),
    ] = None,
    split_file: Annotated[
        Path | None,
        typer.Option(exists=True, dir_okay=False, help="Piece split, e.g. splits/asap.json."),
    ] = None,
    splits: Annotated[
        list[str] | None,
        typer.Option("--split", help="Add every ASAP piece of this split (needs --split-file)."),
    ] = None,
    max_real_per_piece: Annotated[
        int | None, typer.Option(min=1, help="At most this many real performances per piece.")
    ] = None,
    simulate_asap: Annotated[
        bool, typer.Option(help="Also simulate run-throughs and practice on ASAP scores.")
    ] = False,
    score_group: Annotated[
        str, typer.Option(help="Group of the --score pieces in the results.")
    ] = "own",
    maestro_root: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            file_okay=False,
            help="Local MAESTRO v3: add recorded audio of the ASAP performances.",
        ),
    ] = None,
    n_performance: Annotated[int, typer.Option(min=0, help="Run-throughs per piece.")] = 4,
    n_practice: Annotated[int, typer.Option(min=0, help="Practice sessions per piece.")] = 4,
    audio: Annotated[bool, typer.Option(help="Render audio for audio followers.")] = True,
    soundfonts: Annotated[
        list[Path] | None,
        typer.Option(
            "--soundfont",
            exists=True,
            dir_okay=False,
            help="SoundFont(s) to cycle through; without one the additive synth is used.",
        ),
    ] = None,
    sample_rate: Annotated[int, typer.Option("--sr", min=8000)] = 22_050,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
    jobs: Annotated[
        int, typer.Option("--jobs", "-j", min=1, help="Worker processes for audio.")
    ] = DEFAULT_JOBS,
) -> None:
    """Build a fixed benchmark set of simulated and real performances."""
    from recordtime.benchmark import (  # noqa: PLC0415
        PieceSpec,
        build_benchmark,
        make_renderer_factory,
    )
    from recordtime.benchmark.splits import read_split  # noqa: PLC0415

    pieces = [PieceSpec.parse(s) for s in scores or []]
    groups = dict.fromkeys((p.name for p in pieces), score_group)
    asap_pieces = list(asap_pieces or [])
    if splits:
        if split_file is None:
            raise typer.BadParameter("--split needs --split-file", param_hint="--split")
        assignment = read_split(split_file)
        chosen = {f: g for f, g in assignment.items() if g in splits}
        asap_pieces += sorted(set(chosen) - set(asap_pieces))
        groups |= chosen
    for piece in pieces:
        if not piece.score.is_file():
            raise typer.BadParameter(f"no such file: {piece.score}", param_hint="--score")
    if not pieces and not asap_pieces:
        raise typer.BadParameter("give at least one --score or --asap-piece")
    bench = build_benchmark(
        out,
        pieces,
        asap_root=asap_root,
        asap_pieces=asap_pieces,
        maestro_root=maestro_root,
        groups=groups,
        max_real_per_piece=max_real_per_piece,
        simulate_asap=simulate_asap,
        n_performance=n_performance,
        n_practice=n_practice,
        renderer=make_renderer_factory(soundfonts or []) if audio else None,
        sample_rate=sample_rate,
        seed=seed,
        jobs=jobs,
        log=typer.echo,
    )
    typer.echo(f"{len(bench.cases)} cases -> {out}")


@bench_app.command("fetch-maestro")
def benchmark_fetch_maestro(
    out: Annotated[Path, typer.Argument(file_okay=False, help="Local MAESTRO folder.")],
    asap_root: Annotated[
        Path, typer.Option(exists=True, file_okay=False, help="Local copy of ASAP.")
    ],
    split_file: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, help="Piece split, e.g. splits/asap.json.")
    ],
    splits: Annotated[list[str], typer.Option("--split", help="Pieces of these splits.")],
    max_per_piece: Annotated[
        int | None, typer.Option(min=1, help="At most this many recordings per piece.")
    ] = None,
    parallel: Annotated[int, typer.Option(min=1, help="Files to fetch at once.")] = 4,
) -> None:
    """Download the MAESTRO recordings of ASAP performances in the given splits."""
    import csv  # noqa: PLC0415

    from recordtime.benchmark.maestro import fetch_maestro_files  # noqa: PLC0415
    from recordtime.benchmark.splits import read_split  # noqa: PLC0415

    assignment = read_split(split_file)
    per_piece: dict[str, list[str]] = {}
    with (asap_root / "metadata.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            audio = row.get("maestro_audio_performance", "")
            if assignment.get(row["folder"]) in splits and audio:
                per_piece.setdefault(row["folder"], []).append(audio.removeprefix("{maestro}/"))
    files = sorted({a for v in per_piece.values() for a in v[:max_per_piece]})
    typer.echo(f"{len(files)} recordings of {len(per_piece)} pieces")
    fetch_maestro_files(out, files, parallel=parallel, log=typer.echo)


@bench_app.command("run")
def benchmark_run(
    root: Annotated[Path, typer.Argument(exists=True, file_okay=False, help="Benchmark.")],
    followers: Annotated[
        list[str] | None,
        typer.Option(
            "--follower",
            "-f",
            help="'sequential' or 'mm-<midi|audio>-<method>'. Default: a standard set.",
        ),
    ] = None,
    kinds: Annotated[
        list[str] | None,
        typer.Option(
            "--kind", help="Only these case kinds: performance, practice, real, recorded."
        ),
    ] = None,
    out: Annotated[Path | None, typer.Option(file_okay=False, help="Results directory.")] = None,
    jobs: Annotated[int, typer.Option("--jobs", "-j", min=1, help="Parallel runs.")] = DEFAULT_JOBS,
    score_soundfont: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            dir_okay=False,
            envvar="RECORDTIME_SOUNDFONT",
            help="Piano audio followers synthesize the score with (not one used in build).",
        ),
    ] = None,
    grace_ms: Annotated[
        float,
        typer.Option(min=0, help="Reaction allowance: read reports this long after onsets."),
    ] = 10.0,
) -> None:
    """Run followers on a benchmark; writes ``results.jsonl`` and ``summary.md``."""
    import json  # noqa: PLC0415

    from recordtime.benchmark import (  # noqa: PLC0415
        DEFAULT_FOLLOWERS,
        Benchmark,
        CaseKind,
        markdown_table,
        run_benchmark,
        summarize,
    )

    bench = Benchmark.load(root)
    try:
        case_kinds = [CaseKind(k) for k in kinds] if kinds else None
        rows = run_benchmark(
            bench,
            followers or DEFAULT_FOLLOWERS,
            kinds=case_kinds,
            jobs=jobs,
            grace_s=grace_ms / 1e3,
            score_soundfont=score_soundfont,
            log=typer.echo,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    out = out or root / "results"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "results.jsonl").open("w") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    table = markdown_table(summarize(rows))
    (out / "summary.md").write_text(table + "\n")
    typer.echo("\n" + table)


if __name__ == "__main__":
    app()


@transcribe_app.command("fetch-maestro")
def transcribe_fetch_maestro(
    out: Annotated[Path, typer.Argument(file_okay=False, help="Local MAESTRO folder.")],
    asap_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    split_file: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    file_list: Annotated[
        Path, typer.Option(dir_okay=False, help="Where to write the list of recordings.")
    ],
    hours: Annotated[float, typer.Option(min=0.1, help="Hours of audio to fetch.")] = 40.0,
    parallel: Annotated[int, typer.Option(min=1, help="Files to fetch at once.")] = 4,
    seed: int = 0,
) -> None:
    """Download MAESTRO train recordings safe for training (no held-out pieces)."""
    import json  # noqa: PLC0415

    from recordtime.benchmark.maestro import fetch_maestro_files  # noqa: PLC0415
    from recordtime.benchmark.splits import maestro_training_files, read_split  # noqa: PLC0415

    csv_path = out / "maestro-v3.0.0.csv"
    if not csv_path.is_file():
        fetch_maestro_files(out, ["maestro-v3.0.0.csv"])
    rows = maestro_training_files(
        csv_path, asap_root, read_split(split_file), hours=hours, seed=seed
    )
    recordings = [
        {
            "audio": r["audio_filename"],
            "midi": r["midi_filename"],
            "composer": r["canonical_composer"],
            "title": r["canonical_title"],
            "duration_s": float(r["duration"]),
        }
        for r in rows
    ]
    file_list.parent.mkdir(parents=True, exist_ok=True)
    file_list.write_text(
        json.dumps({"hours": hours, "seed": seed, "recordings": recordings}, indent=1) + "\n"
    )
    total_h = sum(float(r["duration"]) for r in rows) / 3600
    typer.echo(f"{len(recordings)} recordings, {total_h:.1f} h -> {file_list}")
    files = [r["midi_filename"] for r in rows] + [r["audio_filename"] for r in rows]
    fetch_maestro_files(out, files, parallel=parallel, log=typer.echo)


@transcribe_app.command("train")
def transcribe_train(
    out: Annotated[Path, typer.Argument(file_okay=False, help="Run directory.")],
    train_benchmarks: Annotated[
        list[Path],
        typer.Option(
            "--train", exists=True, file_okay=False, help="Benchmark built from train pieces."
        ),
    ],
    val_benchmarks: Annotated[
        list[Path],
        typer.Option("--val", exists=True, file_okay=False, help="Benchmark of val pieces."),
    ],
    maestro_root: Annotated[
        Path | None, typer.Option(exists=True, file_okay=False, help="Local MAESTRO folder.")
    ] = None,
    maestro_list: Annotated[
        Path | None,
        typer.Option(exists=True, dir_okay=False, help="Recordings from fetch-maestro."),
    ] = None,
    val_kind: Annotated[
        list[str] | None,
        typer.Option(help="Validate only on these case kinds, e.g. recorded."),
    ] = None,
    steps: Annotated[int, typer.Option(min=1)] = 20_000,
    batch_size: Annotated[int, typer.Option(min=1)] = 16,
    eval_every: Annotated[int, typer.Option(min=1)] = 1000,
    lookahead: Annotated[int, typer.Option(min=0, help="Frames of future audio (10 ms).")] = 3,
    channels: Annotated[int, typer.Option(min=1, help="Convolution channels.")] = 48,
    hidden: Annotated[int, typer.Option(min=1, help="Recurrent layer size.")] = 256,
    workers: Annotated[int, typer.Option(min=0, help="Data loading processes.")] = 4,
    device: Annotated[str, typer.Option(help="auto, mps, cuda or cpu.")] = "auto",
    resume: Annotated[bool, typer.Option(help="Continue from OUT/last.pt if present.")] = False,
    audio_cache: Annotated[
        Path, typer.Option(file_okay=False, help="Where to keep 16 kHz copies of the audio.")
    ] = Path("data/cache/audio-16k"),
    device_features: Annotated[
        bool, typer.Option(help="Compute log-mel features on the training device.")
    ] = True,
    tracker: Annotated[
        str, typer.Option(envvar="RECORDTIME_TRACKER", help="none, mlflow or wandb.")
    ] = "none",
    seed: int = 0,
) -> None:
    """Train the transcriber on rendered and recorded benchmark audio."""
    from dataclasses import asdict  # noqa: PLC0415

    from recordtime.transcribe.data import (  # noqa: PLC0415
        benchmark_pairs,
        cache_audio,
        maestro_pairs,
    )
    from recordtime.transcribe.model import ModelConfig  # noqa: PLC0415
    from recordtime.transcribe.tracking import make_tracker  # noqa: PLC0415
    from recordtime.transcribe.train import TrainConfig, train  # noqa: PLC0415

    config = TrainConfig(
        steps=steps,
        batch_size=batch_size,
        eval_every=eval_every,
        workers=workers,
        device_features=device_features,
        seed=seed,
        model=ModelConfig(lookahead=lookahead, channels=channels, hidden=hidden),
    )
    train_pairs = benchmark_pairs(train_benchmarks)
    if maestro_list is not None:
        if maestro_root is None:
            raise typer.BadParameter("--maestro-list needs --maestro-root")
        train_pairs += maestro_pairs(maestro_root, maestro_list)
    val_pairs = benchmark_pairs(val_benchmarks, kinds=val_kind)
    train_pairs = cache_audio(train_pairs, audio_cache, jobs=DEFAULT_JOBS, log=typer.echo)
    val_pairs = cache_audio(val_pairs, audio_cache, jobs=DEFAULT_JOBS, log=typer.echo)
    run = make_tracker(tracker, out.name, {k: str(v) for k, v in asdict(config).items()})
    try:
        best = train(
            train_pairs,
            val_pairs,
            out,
            config,
            device=device,
            resume=resume,
            log=typer.echo,
            tracker=run,
        )
    finally:
        if run is not None:
            run.close()
    typer.echo(f"best checkpoint: {best}")


@accompany_app.command("parts")
def accompany_parts(
    score: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Score file.")],
) -> None:
    """List the parts of a score, to pick the accompaniment for ``align``."""
    from recordtime._compat import import_partitura  # noqa: PLC0415  (slow import)

    pt = import_partitura()
    for part in pt.load_score(str(score)).parts:
        n_bars = sum(1 for _ in part.iter_all(pt.score.Measure))
        typer.echo(f"{part.id}\t{part.part_name}\t{len(part.notes)} notes\t{n_bars} bars")


@accompany_app.command("align")
def accompany_align(
    score: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Score file.")],
    audio: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, help="Accompaniment recording.")
    ],
    out: Annotated[Path, typer.Argument(dir_okay=False, help="Bar map to write (JSON).")],
    part: Annotated[
        list[str] | None,
        typer.Option(help="Score part the recording plays (id or name); repeat for several."),
    ] = None,
    silence_db: Annotated[
        float, typer.Option(max=0, help="Quieter than this (dB re loudest) is silence.")
    ] = -45.0,
) -> None:
    """Map every bar of the score to a time in an accompaniment recording."""
    from recordtime.accompany import AlignConfig, align_recording, load_parts  # noqa: PLC0415
    from recordtime.audio.render import load_audio  # noqa: PLC0415

    notes, bars = load_parts(score, part)
    samples, sample_rate = load_audio(audio)
    bar_map = align_recording(
        notes,
        bars,
        samples,
        sample_rate,
        config=AlignConfig(silence_db=silence_db),
        name=audio.name,
        parts=part or (),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    bar_map.to_json(out)
    first, last = bar_map.bars[0], bar_map.bars[-1]
    typer.echo(
        f"{len(bar_map.bars)} bars: bar {first.bar} at {first.start:.1f} s "
        f"(lead-in {bar_map.lead_in:.1f} s), bar {last.bar} at {last.start:.1f} s, "
        f"recording {bar_map.duration:.1f} s"
    )
    for cut in bar_map.cuts:
        typer.echo(f"possible cut: bars {cut.first_bar}-{cut.last_bar} skipped at {cut.at:.1f} s")
    if low := bar_map.low_confidence():
        typer.echo(f"worth a listen ({len(low)} bars): {', '.join(low[:40])}")
    typer.echo(f"wrote {out}")


def _parse_seek(spec: str) -> tuple[float, float]:
    try:
        at, to = (float(v) for v in spec.split("="))
    except ValueError:
        raise typer.BadParameter(f"{spec!r}: expected AT=TO in seconds") from None
    return at, to


@accompany_app.command("stretch")
def accompany_stretch(
    audio: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Recording.")],
    out: Annotated[Path, typer.Argument(dir_okay=False, help="Output file (.wav or .flac).")],
    rate: Annotated[
        float, typer.Option(min=0.25, max=2.0, help="Playback rate (0.5 = half speed).")
    ] = 1.0,
    to_rate: Annotated[
        float | None,
        typer.Option(min=0.25, max=2.0, help="Ramp linearly from --rate to this over the excerpt."),
    ] = None,
    start: Annotated[float, typer.Option(min=0, help="Excerpt start in the recording (s).")] = 0.0,
    duration: Annotated[
        float | None, typer.Option(min=0, help="Excerpt length in the recording (s).")
    ] = None,
    seek: Annotated[
        list[str] | None,
        typer.Option(help="AT=TO: at output second AT jump to excerpt second TO; repeatable."),
    ] = None,
    method: Annotated[StretchMethod, typer.Option(help="Algorithm.")] = StretchMethod.pv,
    block: Annotated[int, typer.Option(min=16, help="Block size in samples.")] = 512,
) -> None:
    """Play a recording at a fixed or ramped rate (constant pitch) into a file, to listen."""
    import time  # noqa: PLC0415

    import numpy as np  # noqa: PLC0415
    import soundfile as sf  # noqa: PLC0415

    from recordtime.accompany import make_stretcher  # noqa: PLC0415

    sample_rate = sf.info(str(audio)).samplerate
    frames = -1 if duration is None else round(duration * sample_rate)
    source, _ = sf.read(
        str(audio), start=round(start * sample_rate), frames=frames, dtype="float32", always_2d=True
    )
    if not len(source):
        raise typer.BadParameter("the excerpt is empty", param_hint="--start/--duration")
    seeks = sorted(_parse_seek(s) for s in seek or [])
    stretcher = make_stretcher(np.asarray(source, dtype=np.float32), sample_rate, method.value)
    end_rate = rate if to_rate is None else to_rate
    max_blocks = round(len(source) / 0.25 / block) + 2 * len(seeks) * sample_rate // block + 4
    blocks, elapsed = [], 0.0
    for b in range(max_blocks):
        if stretcher.finished:
            break
        while seeks and b * block >= seeks[0][0] * sample_rate:
            stretcher.seek(seeks.pop(0)[1] * sample_rate)
        progress = min(max(stretcher.position / len(source), 0.0), 1.0)
        t0 = time.perf_counter()
        blocks.append(stretcher.process(block, rate + (end_rate - rate) * progress))
        elapsed += time.perf_counter() - t0
    y = np.concatenate(blocks)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), y if y.shape[1] > 1 else y[:, 0], sample_rate)
    seconds = len(y) / sample_rate
    typer.echo(
        f"{len(source) / sample_rate:.1f} s -> {seconds:.1f} s ({method.value}), "
        f"realtime factor {seconds / max(elapsed, 1e-9):.0f}x, "
        f"latency {stretcher.latency} samples ({1000 * stretcher.latency / sample_rate:.0f} ms)"
    )
    typer.echo(f"wrote {out}")


@accompany_app.command("stretch-bench")
def accompany_stretch_bench(
    sample_rate: Annotated[int, typer.Option("--sr", min=8000)] = 44100,
    channels: Annotated[int, typer.Option(min=1)] = 2,
    seconds: Annotated[float, typer.Option(min=1)] = 20.0,
) -> None:
    """Realtime factor of the stretchers (output seconds per second of compute)."""
    from recordtime.accompany.stretch import Method, realtime_factor  # noqa: PLC0415

    typer.echo(f"{sample_rate} Hz, {channels} ch, a new rate every block")
    blocks = (128, 256, 512, 1024)
    typer.echo("method  " + "".join(f"{f'block {b}':>12}" for b in blocks))
    for method in Method:
        factors = [
            realtime_factor(
                method, sample_rate=sample_rate, channels=channels, block=b, seconds=seconds
            )
            for b in blocks
        ]
        typer.echo(f"{method.value:<8}" + "".join(f"{f:>11.0f}x" for f in factors))


@app.command()
def serve(
    port: Annotated[int, typer.Option(min=0, max=65535, help="Port on 127.0.0.1.")] = 8765,
    fake: Annotated[
        bool, typer.Option(help="Demo follower instead of the microphone (the only one yet).")
    ] = True,
    autostart: Annotated[bool, typer.Option(help="Start following right away.")] = False,
    watch_pid: Annotated[
        int | None, typer.Option(help="Quit once this process (the desktop app) has exited.")
    ] = None,
) -> None:
    """Run the backend the desktop app talks to (position stream on /events)."""
    from recordtime.app.server import Hub, make_server, stop_when_gone  # noqa: PLC0415

    if not fake:
        typer.echo("Only the fake follower exists so far; run with --fake.", err=True)
        raise typer.Exit(2)
    hub = Hub()
    server = make_server(hub, port)
    if autostart:
        hub.start()
    if watch_pid is not None:
        stop_when_gone(server, watch_pid)
    typer.echo(f"recordtime backend on http://127.0.0.1:{server.server_address[1]}", err=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        hub.stop()
        server.server_close()
