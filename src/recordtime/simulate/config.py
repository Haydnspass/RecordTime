"""Configuration for the performance simulator.

All configs are frozen dataclasses so a full simulation setup can be logged, hashed and
reproduced from a seed.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal


@dataclass(frozen=True)
class TempoConfig:
    """Tempo model: a base tempo plus smooth, mean-reverting rubato."""

    base_qpm: float = 72.0
    """Nominal tempo in quarters per minute."""
    base_qpm_sigma: float = 0.15
    """Log-normal spread of the per-performance base tempo."""
    rubato_sigma: float = 0.12
    """Stationary standard deviation of log-tempo around the base (≈ ±12 %)."""
    rubato_length: float = 6.0
    """Correlation length of the rubato in quarters (Ornstein-Uhlenbeck process)."""
    final_ritardando: float = 0.35
    """Slow-down at the very end of the piece, as a fraction of tempo (0 disables)."""
    ritardando_length: float = 4.0
    """Length of the final ritardando in quarters."""
    grid: float = 1 / 16
    """Resolution of the simulated tempo curve in quarters."""


@dataclass(frozen=True)
class TimingConfig:
    """Note-level timing and dynamics noise around the tempo curve."""

    onset_jitter_s: float = 0.010
    """Standard deviation of independent per-note onset noise."""
    chord_spread_s: float = 0.012
    """Standard deviation of the per-note asynchrony within a chord."""
    articulation: tuple[float, float] = (0.55, 1.0)
    """Range of sounding duration as a fraction of the notated duration."""
    min_duration_s: float = 0.03
    velocity_mean: float = 64.0
    velocity_sigma: float = 12.0
    """Spread of the slowly varying dynamic level."""
    velocity_note_sigma: float = 6.0
    """Per-note velocity noise."""


@dataclass(frozen=True)
class ErrorConfig:
    """Mistakes and hesitations, per score note or per score event.

    Note-level rates (``p_miss``, ``p_wrong``, chord drops, fumbles, corrections) are
    scaled by local difficulty: the notes per second the passage demands at the tempo it
    is played, relative to ``difficulty_ref_nps``, raised to ``difficulty_exponent``
    (0 turns the scaling off). Slow practice therefore also means fewer mistakes.
    """

    p_miss: float = 0.0
    """Probability that a score note is not played."""
    p_wrong: float = 0.0
    """Probability that a score note is played with a wrong (neighbouring) pitch."""
    p_extra: float = 0.0
    """Probability, per score event, of an added extra note."""
    p_hesitation: float = 0.0
    """Probability, per score event, of a pause before playing it."""
    hesitation_s: tuple[float, float] = (0.3, 1.5)
    p_chord_incomplete: float = 0.0
    """Probability, per chord of 3+ notes, that 1 to ``chord_drop_max`` notes are left
    out, inner voices first (the bass and top notes are rarely lost)."""
    chord_drop_max: int = 2
    p_fumble: float = 0.0
    """Probability, per score event, that a fumble starts: a short burst of events in
    which many notes are missed or hit wrong."""
    fumble_events: tuple[int, int] = (2, 5)
    fumble_p_miss: float = 0.35
    fumble_p_wrong: float = 0.25
    p_correction: float = 0.0
    """Probability, per score event, that the player stops after it and replays from up
    to ``correction_back`` events earlier (a short jump back in the ground truth)."""
    correction_back: tuple[int, int] = (0, 3)
    correction_pause_s: tuple[float, float] = (0.15, 0.8)
    p_wrong_before_correction: float = 0.7
    """Probability that the event before a correction has a wrong note (its cause)."""
    difficulty_ref_nps: float = 8.0
    difficulty_exponent: float = 0.0
    difficulty_clip: tuple[float, float] = (0.25, 4.0)


@dataclass(frozen=True)
class PedalConfig:
    """Sustain pedal habits: syncopated ("legato") pedalling, changed at harmony changes.

    Harmony changes are approximated by changes of the bass note (the lowest pitch of a
    score event). The pedal is lifted shortly *after* the new notes sound and pressed
    again a moment later, so the new harmony is caught without blurring the old one.
    """

    p_pedal: float = 0.85
    """Probability that a passage is played with pedal at all."""
    p_change_on_bass: float = 0.9
    """Probability of a pedal change when the bass note changes."""
    max_hold: tuple[float, float] = (2.0, 8.0)
    """Range for the longest stretch (quarters) without a change, drawn per passage."""
    lift_delay_s: tuple[float, float] = (0.03, 0.15)
    """Time from the new event's onset to lifting the pedal."""
    lift_duration_s: tuple[float, float] = (0.05, 0.2)
    """How long the pedal stays up during a change."""


@dataclass(frozen=True)
class PracticeConfig:
    """How a practice session is split into passages with stops, restarts and jumps."""

    mode: Literal["performance", "practice"] = "performance"
    mean_passage: float = 24.0
    """Mean passage length in quarters before a stop (practice mode)."""
    min_passage: float = 2.0
    jump_back: tuple[float, float] = (2.0, 16.0)
    """Range of how far (quarters) before the stop playing restarts."""
    p_skip_forward: float = 0.1
    """Probability that the next passage starts after the stop instead of before it."""
    skip_forward: tuple[float, float] = (4.0, 16.0)
    pause_s: tuple[float, float] = (0.8, 5.0)
    """Silence between passages."""
    p_slow: float = 0.2
    """Probability that a passage is practised slowly."""
    slow_scale: tuple[float, float] = (0.5, 0.8)
    max_passages: int = 200


@dataclass(frozen=True)
class SimulationConfig:
    """Complete simulator configuration. Use :meth:`performance` or :meth:`practice`."""

    tempo: TempoConfig = field(default_factory=TempoConfig)
    timing: TimingConfig = field(default_factory=TimingConfig)
    errors: ErrorConfig = field(default_factory=ErrorConfig)
    pedal: PedalConfig = field(default_factory=PedalConfig)
    session: PracticeConfig = field(default_factory=PracticeConfig)

    @classmethod
    def performance(cls, base_qpm: float = 72.0) -> SimulationConfig:
        """A clean run-through: whole piece, few mistakes, no stops."""
        return cls(
            tempo=TempoConfig(base_qpm=base_qpm),
            errors=ErrorConfig(
                p_miss=0.005,
                p_wrong=0.003,
                p_extra=0.003,
                p_chord_incomplete=0.03,
                p_fumble=0.001,
                p_correction=0.001,
                difficulty_exponent=0.5,
            ),
        )

    @classmethod
    def practice(cls, base_qpm: float = 72.0) -> SimulationConfig:
        """A practice session: stops, restarts, slow passages, mistakes and hesitations."""
        return cls(
            tempo=TempoConfig(base_qpm=base_qpm, rubato_sigma=0.15),
            errors=ErrorConfig(
                p_miss=0.02,
                p_wrong=0.015,
                p_extra=0.01,
                p_hesitation=0.01,
                p_chord_incomplete=0.15,
                p_fumble=0.01,
                p_correction=0.015,
                difficulty_exponent=1.0,
            ),
            session=PracticeConfig(mode="practice"),
        )

    def with_base_qpm(self, base_qpm: float) -> SimulationConfig:
        """Copy with a different nominal tempo."""
        return replace(self, tempo=replace(self.tempo, base_qpm=base_qpm))
