"""Simulated performances with exact ground truth, for training and evaluation."""

from recordtime.simulate.config import (
    ErrorConfig,
    PracticeConfig,
    SimulationConfig,
    TempoConfig,
    TimingConfig,
)
from recordtime.simulate.performance import (
    NOTE_DTYPE,
    NoteKind,
    SimulatedPerformance,
    simulate_performance,
)
from recordtime.simulate.practice import Passage, plan_passages

__all__ = [
    "NOTE_DTYPE",
    "ErrorConfig",
    "NoteKind",
    "Passage",
    "PracticeConfig",
    "SimulatedPerformance",
    "SimulationConfig",
    "TempoConfig",
    "TimingConfig",
    "plan_passages",
    "simulate_performance",
]
