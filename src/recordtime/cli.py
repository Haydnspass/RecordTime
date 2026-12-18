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


if __name__ == "__main__":
    app()
