"""Note arrays accepted by the audio renderers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

#: Minimal structured dtype the renderers need: times in seconds, MIDI pitch and velocity.
RENDER_NOTE_DTYPE = np.dtype(
    [("onset", "f8"), ("offset", "f8"), ("pitch", "i2"), ("velocity", "i2")]
)


def as_render_notes(notes: NDArray) -> NDArray[np.void]:
    """Normalize notes to :data:`RENDER_NOTE_DTYPE`, sorted by onset.

    Accepts any structured array with ``onset``, ``offset``, ``pitch`` and ``velocity``
    fields (e.g. simulated performances) or an ``(n, 4)`` array in that column order
    (e.g. :func:`recordtime.midi.read_midi_notes`).
    """
    if notes.dtype.names is None:
        arr = np.asarray(notes, dtype=np.float64).reshape(-1, 4)
        out = np.empty(len(arr), dtype=RENDER_NOTE_DTYPE)
        for i, name in enumerate(RENDER_NOTE_DTYPE.names or ()):
            out[name] = arr[:, i]
    else:
        out = np.empty(len(notes), dtype=RENDER_NOTE_DTYPE)
        for name in RENDER_NOTE_DTYPE.names or ():
            out[name] = notes[name]
    out["velocity"] = np.clip(out["velocity"], 1, 127)
    out["offset"] = np.maximum(out["offset"], out["onset"])
    return out[np.argsort(out["onset"], kind="stable")]
