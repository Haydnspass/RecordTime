"""Frame-level training targets from notes, in the style of Onsets and Frames.

Per frame and key: an onset flag, whether the key sounds (with the sustain pedal
extending notes, as heard), an offset flag, and the onset velocity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from recordtime.pedal import empty_pedal, sounding_offsets

if TYPE_CHECKING:
    from numpy.typing import NDArray

N_KEYS = 88
LOWEST_PITCH = 21  # A0
ONSET_FRAMES = 2
"""Frames labelled as onset per note (from the onset frame on), as in Onsets and Frames:
an easier target, still well within a 50 ms tolerance."""


@dataclass(frozen=True)
class Targets:
    """Arrays of shape ``(n_frames, 88)``."""

    onset: NDArray[np.float32]
    frame: NDArray[np.float32]
    offset: NDArray[np.float32]
    velocity: NDArray[np.float32]
    """Onset velocity / 127 on onset frames, 0 elsewhere."""


def note_targets(
    notes: NDArray[np.float64],
    n_frames: int,
    frame_rate: float,
    *,
    pedal: NDArray[np.void] | None = None,
) -> Targets:
    """Targets for notes given as rows ``(onset_s, offset_s, pitch, velocity)``.

    ``pedal`` are sustain events as from :func:`~recordtime.midi.read_midi_pedal`.
    Times are relative to frame 0; notes that start before it sound without an onset.
    """
    shape = (n_frames, N_KEYS)
    onset, frame, offset, velocity = (np.zeros(shape, np.float32) for _ in range(4))
    if len(notes):
        on, off = notes[:, 0], notes[:, 1]
        pitch = notes[:, 2].astype(np.int64)
        ends = sounding_offsets(on, off, pitch, empty_pedal() if pedal is None else pedal)
        keys = pitch - LOWEST_PITCH
        ok = (keys >= 0) & (keys < N_KEYS)
        start = np.rint(on * frame_rate).astype(np.int64)
        stop = np.rint(np.minimum(ends, n_frames / frame_rate) * frame_rate).astype(np.int64)
        for k, a, b, v in zip(keys[ok], start[ok], stop[ok], notes[ok, 3], strict=True):
            if a >= n_frames or b < 0:
                continue
            if a >= 0:  # notes struck before the clip only sound, without an onset
                onset[a : a + ONSET_FRAMES, k] = 1.0
                velocity[a : a + ONSET_FRAMES, k] = v / 127.0
            frame[max(a, 0) : max(b, a + 1), k] = 1.0
            if b < n_frames:
                offset[b, k] = 1.0
    return Targets(onset, frame, offset, velocity)
