"""Accompaniment recordings: align a minus-one track to the score, bar by bar."""

from recordtime.accompany.align import (
    AlignConfig,
    BarGrid,
    BarMap,
    BarTiming,
    Cut,
    align_recording,
    load_parts,
)

__all__ = [
    "AlignConfig",
    "BarGrid",
    "BarMap",
    "BarTiming",
    "Cut",
    "align_recording",
    "load_parts",
]
