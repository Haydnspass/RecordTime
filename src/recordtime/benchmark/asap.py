"""Real performances from the `ASAP dataset <https://github.com/fosfrancesco/asap-dataset>`_.

ASAP pairs scores with performance MIDI and beat annotations (CC BY-NC-SA 4.0). Each
annotated performance beat has a matching beat in the score MIDI, which gives an exact
score position at every beat time. Between beats the true position is unknown, so real
performances are evaluated at beats only (in the benchmark: beats where a note starts).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mido
import numpy as np

from recordtime.trajectory import Segment, Trajectory

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray


@dataclass(frozen=True)
class AsapPerformance:
    """One annotated performance of an ASAP piece."""

    piece: str
    """ASAP folder, e.g. ``Chopin/Ballades/1``."""
    name: str
    """Performance name, e.g. ``Ali01``."""
    score_file: Path
    performance_file: Path
    annotation_file: Path
    score_annotation_file: Path
    score_midi_file: Path
    maestro_audio: str | None = None
    """Path of the matching recording inside MAESTRO (v3), if there is one."""

    def beats(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Annotated beats: performance time (s) and score position (quarters)."""
        perf = read_annotation_times(self.annotation_file)
        score = midi_seconds_to_quarters(
            self.score_midi_file, read_annotation_times(self.score_annotation_file)
        )
        if len(perf) != len(score):
            msg = f"{self.name}: {len(perf)} performance beats but {len(score)} score beats"
            raise ValueError(msg)
        return perf, score

    def trajectory(self) -> Trajectory:
        """Ground truth: linear between annotated beats (exact only at the beats)."""
        times, positions = self.beats()
        keep = np.concatenate([[True], np.diff(times) > 0])  # drop duplicate beat times
        return Trajectory((Segment(times[keep], np.maximum.accumulate(positions[keep])),))


def read_annotation_times(path: Path) -> NDArray[np.float64]:
    """First column of an ASAP annotation file (beat times in seconds)."""
    with path.open() as f:
        return np.array([float(line.split("\t")[0]) for line in f if line.strip()])


def midi_seconds_to_quarters(path: Path, seconds: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert times in a MIDI file to quarter notes using its tempo map."""
    mid = mido.MidiFile(str(path))
    tick, tempo, changes = 0, 500_000, [(0, 0.0, 500_000)]  # (tick, seconds, tempo)
    now = 0.0
    for msg in mido.merge_tracks(mid.tracks):
        now += mido.tick2second(msg.time, mid.ticks_per_beat, tempo)
        tick += msg.time
        if msg.type == "set_tempo":
            tempo = msg.tempo
            changes.append((tick, now, tempo))
    ticks = np.array([c[0] for c in changes], dtype=np.float64)
    secs = np.array([c[1] for c in changes])
    tempos = np.array([c[2] for c in changes], dtype=np.float64)
    i = np.searchsorted(secs, seconds, side="right") - 1
    # Several changes can share a time; searchsorted picks the last, which is in effect.
    out_ticks = ticks[i] + (seconds - secs[i]) * 1e6 / tempos[i] * mid.ticks_per_beat
    return out_ticks / mid.ticks_per_beat


_MAESTRO_PREFIX = "{maestro}/"


def asap_performances(root: Path, piece: str) -> list[AsapPerformance]:
    """All annotated performances of ``piece`` (an ASAP folder) under ``root``."""
    with (root / "metadata.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["folder"] == piece]
    if not rows:
        msg = f"no ASAP performances for {piece!r} in {root / 'metadata.csv'}"
        raise ValueError(msg)
    return [
        AsapPerformance(
            piece=piece,
            name=(root / r["midi_performance"]).stem,
            score_file=root / r["xml_score"],
            performance_file=root / r["midi_performance"],
            annotation_file=root / r["performance_annotations"],
            score_annotation_file=root / r["midi_score_annotations"],
            score_midi_file=root / r["midi_score"],
            maestro_audio=r.get("maestro_audio_performance", "").removeprefix(_MAESTRO_PREFIX)
            or None,
        )
        for r in rows
    ]
