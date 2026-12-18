from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from recordtime import Score
from recordtime.midi import write_score_midi

if TYPE_CHECKING:
    from pathlib import Path


def make_toy_score(n_quarters: int = 32) -> Score:
    """Eighth-note melody over a bass note on every quarter."""
    melody_on = np.arange(0, n_quarters, 0.5)
    melody_pitch = 60 + (np.arange(len(melody_on)) * 7) % 24
    bass_on = np.arange(0, n_quarters, 1.0)
    bass_pitch = 36 + (np.arange(len(bass_on)) * 5) % 12
    return Score.from_arrays(
        np.r_[melody_on, bass_on],
        np.r_[np.full(len(melody_on), 0.5), np.ones(len(bass_on))],
        np.r_[melody_pitch, bass_pitch],
        name="toy",
    )


@pytest.fixture
def toy_score() -> Score:
    return make_toy_score()


@pytest.fixture
def toy_score_midi(tmp_path: Path, toy_score: Score) -> Path:
    path = tmp_path / "toy.mid"
    write_score_midi(toy_score.onset, toy_score.duration, toy_score.pitch, path)
    return path
