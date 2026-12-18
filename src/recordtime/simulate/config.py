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
    """Mistakes and hesitations, per score note or per score event."""

    p_miss: float = 0.0
    """Probability that a score note is not played."""
    p_wrong: float = 0.0
    """Probability that a score note is played with a wrong (neighbouring) pitch."""
    p_extra: float = 0.0
    """Probability, per score event, of an added extra note."""
    p_hesitation: float = 0.0
    """Probability, per score event, of a pause before playing it."""
    hesitation_s: tuple[float, float] = (0.3, 1.5)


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
    session: PracticeConfig = field(default_factory=PracticeConfig)

    @classmethod
    def performance(cls, base_qpm: float = 72.0) -> SimulationConfig:
        """A clean run-through: whole piece, few mistakes, no stops."""
        return cls(
            tempo=TempoConfig(base_qpm=base_qpm),
            errors=ErrorConfig(p_miss=0.005, p_wrong=0.003, p_extra=0.003),
        )

    @classmethod
    def practice(cls, base_qpm: float = 72.0) -> SimulationConfig:
        """A practice session: stops, restarts, slow passages, mistakes and hesitations."""
        return cls(
            tempo=TempoConfig(base_qpm=base_qpm, rubato_sigma=0.15),
            errors=ErrorConfig(p_miss=0.02, p_wrong=0.015, p_extra=0.01, p_hesitation=0.01),
            session=PracticeConfig(mode="practice"),
        )

    def with_base_qpm(self, base_qpm: float) -> SimulationConfig:
        """Copy with a different nominal tempo."""
        return replace(self, tempo=replace(self.tempo, base_qpm=base_qpm))
