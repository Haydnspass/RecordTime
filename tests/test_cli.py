from __future__ import annotations

from typing import TYPE_CHECKING

from typer.testing import CliRunner

from recordtime.cli import app

if TYPE_CHECKING:
    from pathlib import Path

runner = CliRunner()


def test_info(toy_score_midi: Path):
    result = runner.invoke(app, ["info", str(toy_score_midi)])
    assert result.exit_code == 0, result.output
    assert "toy" in result.output


def test_simulate_writes_files(tmp_path: Path, toy_score_midi: Path):
    out = tmp_path / "sim"
    result = runner.invoke(
        app, ["simulate", str(toy_score_midi), str(out), "--n", "2", "--seed", "1"]
    )
    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in out.iterdir()) == [
        "toy_practice_0000.mid",
        "toy_practice_0000.npz",
        "toy_practice_0001.mid",
        "toy_practice_0001.npz",
    ]


def test_calibrate_needs_existing_file(tmp_path: Path):
    result = runner.invoke(app, ["calibrate", str(tmp_path / "missing.sf2")])
    assert result.exit_code != 0
