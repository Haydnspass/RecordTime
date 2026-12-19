"""Simulate symbolic piano performances of a score, with exact ground truth."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING

import numpy as np

from recordtime.midi import write_midi
from recordtime.pedal import PEDAL_DTYPE, empty_pedal, sounding_offsets
from recordtime.simulate.config import SimulationConfig
from recordtime.simulate.mistakes import difficulty, insert_corrections, note_density, plan_mistakes
from recordtime.simulate.pedalling import plan_pedal
from recordtime.simulate.practice import Passage, plan_passages
from recordtime.simulate.tempo import position_to_time, sample_tempo_curve
from recordtime.trajectory import Segment, Trajectory

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

    from recordtime.score import Score


class NoteKind(IntEnum):
    """What a performed note corresponds to in the score."""

    CORRECT = 0
    WRONG = 1
    """Played in place of a score note, but with the wrong pitch."""
    EXTRA = 2
    """Not in the score at all."""


#: Structured dtype of performed notes. ``score_index`` is ``-1`` for extra notes.
NOTE_DTYPE = np.dtype(
    [
        ("onset", "f8"),
        ("offset", "f8"),
        ("pitch", "i2"),
        ("velocity", "i2"),
        ("score_index", "i8"),
        ("kind", "i1"),
    ]
)


@dataclass(frozen=True, eq=False)
class SimulatedPerformance:
    """A simulated performance plus everything needed to evaluate a follower on it."""

    notes: NDArray[np.void]
    """Performed notes (:data:`NOTE_DTYPE`), sorted by onset."""
    trajectory: Trajectory
    """Ground-truth score position over time."""
    passages: tuple[Passage, ...]
    missed: NDArray[np.int64]
    """Score note indices that were planned but not played."""
    base_qpm: float
    """The sampled base tempo of this performance."""
    pedal: NDArray[np.void] = field(default_factory=empty_pedal)
    """Sustain pedal events (:data:`~recordtime.pedal.PEDAL_DTYPE`), sorted by time."""

    @property
    def sounding_offsets(self) -> NDArray[np.float64]:
        """When each note stops sounding: key release extended by the sustain pedal."""
        n = self.notes
        return sounding_offsets(n["onset"], n["offset"], n["pitch"], self.pedal)

    @property
    def duration(self) -> float:
        """Time of the last note release, in seconds."""
        return float(self.notes["offset"].max()) if len(self.notes) else 0.0

    def to_midi(self, path: str | Path) -> None:
        """Write the performed notes as a MIDI file."""
        write_midi(self.notes, path, pedal=self.pedal)

    def save(self, directory: Path, stem: str) -> tuple[Path, Path]:
        """Write ``<stem>.mid`` and ``<stem>.npz`` (notes, trajectory, passages)."""
        directory.mkdir(parents=True, exist_ok=True)
        midi_path, npz_path = directory / f"{stem}.mid", directory / f"{stem}.npz"
        self.to_midi(midi_path)
        passages = np.array(
            [(p.start, p.end, p.tempo_scale, p.pause_before_s) for p in self.passages],
            dtype=np.float64,
        ).reshape(-1, 4)
        traj = self.trajectory.to_arrays()
        np.savez_compressed(
            npz_path,
            notes=self.notes,
            missed=self.missed,
            passages=passages,
            base_qpm=self.base_qpm,
            pedal=self.pedal,
            trajectory_time=traj["time"],
            trajectory_position=traj["position"],
            trajectory_segment=traj["segment"],
        )
        return midi_path, npz_path


SNAP_Q = 1e-9
"""Positions closer than this (quarters) are the same position, up to rounding."""


def _up_to(
    grid: NDArray[np.float64], grid_time: NDArray[np.float64], end: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The tempo grid cut at ``end``, with ``end`` itself sampled exactly.

    A hesitation can sit between the last grid point and the passage end, where
    interpolating the grid would clamp its time and repeat a sample time.
    """
    keep = grid < end - SNAP_Q  # a grid point equal to the end up to rounding is the end
    return (
        np.append(grid[keep], end),
        np.append(grid_time[keep], float(np.interp(end, grid, grid_time))),
    )


def _snap_to(grid: NDArray[np.float64], hesitations: dict[float, float]) -> dict[float, float]:
    """Move hesitation positions that equal a grid point up to rounding onto it.

    Otherwise e.g. ``-2.8e-17`` and ``0.0`` would be two samples at the same time.
    """
    out: dict[float, float] = {}
    for q, delay in hesitations.items():
        k = int(np.argmin(np.abs(grid - q))) if len(grid) else -1
        key = float(grid[k]) if k >= 0 and abs(grid[k] - q) < SNAP_Q else q
        out[key] = max(out.get(key, 0.0), delay)
    return out


def _segment_samples(
    grid: NDArray[np.float64],
    grid_time: NDArray[np.float64],
    hesitations: dict[float, float],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Ground-truth samples of one passage, with position stalls for hesitations.

    A hesitation of ``d`` seconds before the event at ``q`` means the position reaches
    ``q`` at the undelayed time and stays there for ``d`` seconds until the notes sound.
    """
    hesitations = _snap_to(grid, hesitations)
    positions = np.union1d(grid, np.fromiter(hesitations, dtype=np.float64))
    base = np.interp(positions, grid, grid_time)
    times = base.copy()
    extra_pos, extra_time = [], []
    for q, delay in sorted(hesitations.items()):
        extra_pos.append(q)
        extra_time.append(times[np.searchsorted(positions, q)])  # arrival, before the stall
        times[positions >= q] += delay
    all_pos = np.concatenate([positions, extra_pos])
    all_time = np.concatenate([times, extra_time])
    order = np.argsort(all_time, kind="stable")
    return all_time[order], all_pos[order]


@dataclass(frozen=True, eq=False)
class _PassageTiming:
    """Maps score positions in one passage to absolute performance time."""

    grid: NDArray[np.float64]
    grid_time: NDArray[np.float64]
    hesitations: dict[float, float]
    clock: float
    """Absolute time at which the passage starts."""

    def time(self, q: NDArray[np.float64]) -> NDArray[np.float64]:
        t = np.interp(q, self.grid, self.grid_time) + self.clock
        for hq, delay in self.hesitations.items():
            t = t + delay * (q >= hq)
        return t


_NoteRow = tuple[float, float, int, int, int, int]


def _play_notes(
    score: Score,
    in_passage: NDArray[np.intp],
    timing: _PassageTiming,
    *,
    config: SimulationConfig,
    rng: np.random.Generator,
    dyn_level: float,
    factor: NDArray[np.float64],
    forced_wrong: frozenset[int],
) -> tuple[list[_NoteRow], list[int], float]:
    """Perform the score notes of a passage: timing noise, dynamics and mistakes.

    ``factor`` is the difficulty multiplier of each score note (see
    :func:`~recordtime.simulate.mistakes.difficulty`).
    """
    tim, err = config.timing, config.errors
    n = len(in_passage)
    onsets = (
        timing.time(score.onset[in_passage])
        + rng.normal(0.0, tim.chord_spread_s, n)
        + rng.normal(0.0, tim.onset_jitter_s, n)
    )
    ends = timing.time(score.onset[in_passage] + score.duration[in_passage])
    offsets = onsets + np.maximum(
        (ends - onsets) * rng.uniform(*tim.articulation, n), tim.min_duration_s
    )

    miss, wrong = plan_mistakes(
        score, in_passage, factor[in_passage], err, rng, forced_wrong_events=forced_wrong
    )
    rows: list[_NoteRow] = []
    missed: list[int] = []
    for j, i in enumerate(in_passage):
        dyn_level += 0.1 * (tim.velocity_mean - dyn_level) + rng.normal(0, tim.velocity_sigma * 0.3)
        velocity = int(np.clip(round(dyn_level + rng.normal(0, tim.velocity_note_sigma)), 1, 127))
        if miss[j]:
            missed.append(int(i))
            continue
        pitch, kind = int(score.pitch[i]), NoteKind.CORRECT
        if wrong[j]:
            pitch += int(rng.choice([-2, -1, 1, 2]))
            kind = NoteKind.WRONG
        rows.append((float(onsets[j]), float(offsets[j]), pitch, velocity, int(i), int(kind)))
    return rows, missed, dyn_level


def _extra_notes(
    score: Score,
    event_ids: NDArray[np.intp],
    timing: _PassageTiming,
    *,
    p_extra: float,
    rng: np.random.Generator,
    velocity: int,
) -> list[_NoteRow]:
    """Add notes that are not in the score, next to a pitch of a nearby event."""
    rows: list[_NoteRow] = []
    for e in event_ids:
        if rng.random() >= p_extra:
            continue
        event = score.events[e]
        ref = int(event.note_indices[rng.integers(len(event.note_indices))])
        onset = float(timing.time(np.array([event.position]))[0]) + abs(rng.normal(0.0, 0.03))
        pitch = int(score.pitch[ref]) + int(rng.choice([-2, -1, 1, 2]))
        offset = onset + rng.uniform(0.05, 0.3)
        rows.append((onset, offset, pitch, velocity, -1, int(NoteKind.EXTRA)))
    return rows


def simulate_performance(
    score: Score,
    config: SimulationConfig | None = None,
    rng: np.random.Generator | int | None = None,
) -> SimulatedPerformance:
    """Simulate one performance (or practice session) of ``score``.

    Args:
        score: The score to perform.
        config: Simulator settings; defaults to :meth:`SimulationConfig.performance`.
        rng: Random generator or seed, for reproducibility.

    Returns:
        Performed notes with labels, and the exact ground-truth trajectory.
    """
    config = config or SimulationConfig.performance()
    rng = np.random.default_rng(rng)
    tc, err = config.tempo, config.errors

    base_qpm = tc.base_qpm * float(np.exp(rng.normal(0.0, tc.base_qpm_sigma)))
    density = note_density(score)
    planned = plan_passages(score, config.session, rng)
    passages: list[Passage] = []
    forced_wrong: set[int] = set()
    for planned_passage in planned:
        qps = base_qpm / 60.0 * planned_passage.tempo_scale
        event_factor = np.zeros(len(score.events))
        np.maximum.at(event_factor, score.note_event_index, difficulty(density, qps, err))
        pieces, forced = insert_corrections(score, planned_passage, event_factor, err, rng)
        passages += pieces
        forced_wrong |= forced
    # Tempo curves extend past each passage end so note releases can be timed.
    tail = float(np.max(score.duration, initial=1.0)) + 1.0

    note_rows: list[_NoteRow] = []
    pedal_rows: list[tuple[float, int]] = []
    missed: list[int] = []
    segments: list[Segment] = []
    clock = 0.0
    dyn_level = config.timing.velocity_mean

    for passage in passages:
        clock += passage.pause_before_s
        grid, qps = sample_tempo_curve(
            passage.start,
            passage.end + tail,
            base_qpm / 60.0 * passage.tempo_scale,
            tc,
            rng,
            score_end=score.end,
        )
        grid_time = position_to_time(grid, qps)

        in_passage = np.flatnonzero((score.onset >= passage.start) & (score.onset < passage.end))
        event_ids = np.unique(score.note_event_index[in_passage])
        hesitations = {
            float(score.events[e].position): float(rng.uniform(*err.hesitation_s))
            for e in event_ids
            if score.events[e].position > passage.start and rng.random() < err.p_hesitation
        }
        timing = _PassageTiming(grid, grid_time, hesitations, clock)

        seg_time, seg_pos = _segment_samples(*_up_to(grid, grid_time, passage.end), hesitations)
        segments.append(Segment(seg_time + clock, seg_pos))

        rows, passage_missed, dyn_level = _play_notes(
            score,
            in_passage,
            timing,
            config=config,
            rng=rng,
            dyn_level=dyn_level,
            factor=difficulty(density, base_qpm / 60.0 * passage.tempo_scale, err),
            forced_wrong=frozenset(forced_wrong),
        )
        note_rows += rows
        missed += passage_missed
        note_rows += _extra_notes(
            score, event_ids, timing, p_extra=err.p_extra, rng=rng, velocity=round(dyn_level)
        )
        pedal_rows += plan_pedal(
            score, event_ids, timing, config.pedal, rng, end_time=segments[-1].end_time
        )
        clock = max(segments[-1].end_time, pedal_rows[-1][0] if pedal_rows else 0.0)

    notes = np.array(note_rows, dtype=NOTE_DTYPE)
    notes["pitch"] = np.clip(notes["pitch"], 0, 127)
    notes["velocity"] = np.clip(notes["velocity"], 1, 127)
    notes = notes[np.argsort(notes["onset"], kind="stable")]
    pedal = np.array(pedal_rows, dtype=PEDAL_DTYPE)
    pedal = pedal[np.argsort(pedal["time"], kind="stable")]
    shift = min(0.0, float(notes["onset"].min())) if len(notes) else 0.0
    if shift < 0:  # jitter before t=0: shift everything so the recording starts at 0
        notes["onset"] -= shift
        notes["offset"] -= shift
        pedal["time"] -= shift
        segments = [Segment(s.time - shift, s.position) for s in segments]

    return SimulatedPerformance(
        notes=notes,
        trajectory=Trajectory(tuple(segments)),
        passages=tuple(passages),
        missed=np.array(sorted(missed), dtype=np.int64),
        base_qpm=base_qpm,
        pedal=pedal,
    )
