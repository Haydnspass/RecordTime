"""Accompaniment recordings: align a minus-one track to the score and play it along."""

from recordtime.accompany.align import (
    AlignConfig,
    BarGrid,
    BarMap,
    BarTiming,
    Cut,
    align_recording,
    load_parts,
)
from recordtime.accompany.steer import Command, Steer, SteerConfig
from recordtime.accompany.stretch import (
    Method,
    PhaseVocoder,
    Stretcher,
    Wsola,
    make_stretcher,
)

__all__ = [
    "AlignConfig",
    "BarGrid",
    "BarMap",
    "BarTiming",
    "Command",
    "Cut",
    "Method",
    "PhaseVocoder",
    "Steer",
    "SteerConfig",
    "Stretcher",
    "Wsola",
    "align_recording",
    "load_parts",
    "make_stretcher",
]
