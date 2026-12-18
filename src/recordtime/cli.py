"""Command line interface: ``recordtime --help``."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(no_args_is_help=True, help="Score following for piano.")


class Mode(StrEnum):
    """Simulation mode."""

    performance = "performance"
    practice = "practice"


@app.command()
def info(score: Annotated[Path, typer.Argument(exists=True, dir_okay=False)]) -> None:
    """Print a short summary of a score file."""
    from recordtime.score import load_score  # noqa: PLC0415

    s = load_score(score)
    typer.echo(f"{s.name}: {len(s)} notes, {len(s.events)} events, {s.end:.1f} quarters")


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


if __name__ == "__main__":
    app()
