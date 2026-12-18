"""Sustain pedal (MIDI CC64): event format and its effect on how long notes sound."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

#: Sustain pedal control changes: time in seconds and CC64 value (0-127, >= 64 is down).
PEDAL_DTYPE = np.dtype([("time", "f8"), ("value", "i2")])
SUSTAIN_CC = 64
DOWN_THRESHOLD = 64


def empty_pedal() -> NDArray[np.void]:
    """No pedal events."""
    return np.zeros(0, dtype=PEDAL_DTYPE)


def as_pedal(events: ArrayLike | None) -> NDArray[np.void]:
    """Normalize pedal events to :data:`PEDAL_DTYPE`, sorted by time (stable).

    Accepts ``None``, a structured array with ``time``/``value`` fields, or an
    ``(n, 2)`` array of ``time, value`` rows.
    """
    if events is None:
        return empty_pedal()
    arr = np.asarray(events)
    if arr.dtype.names is None:
        rows = np.asarray(arr, dtype=np.float64).reshape(-1, 2)
        out = np.empty(len(rows), dtype=PEDAL_DTYPE)
        out["time"], out["value"] = rows[:, 0], rows[:, 1]
    else:
        out = np.empty(len(arr), dtype=PEDAL_DTYPE)
        out["time"], out["value"] = arr["time"], arr["value"]
    out["value"] = np.clip(out["value"], 0, 127)
    return out[np.argsort(out["time"], kind="stable")]


def pedal_down_at(pedal: NDArray[np.void], times: ArrayLike) -> NDArray[np.bool_]:
    """Whether the pedal is down at each time (the pedal is up before the first event)."""
    t = np.atleast_1d(np.asarray(times, dtype=np.float64))
    if not len(pedal):
        return np.zeros(t.shape, dtype=bool)
    idx = np.searchsorted(pedal["time"], t, side="right") - 1
    down = pedal["value"] >= DOWN_THRESHOLD
    return np.where(idx >= 0, down[np.clip(idx, 0, None)], False)


def next_release_after(pedal: NDArray[np.void], times: ArrayLike) -> NDArray[np.float64]:
    """Time of the first pedal-up event after each time (``inf`` if it never comes)."""
    t = np.atleast_1d(np.asarray(times, dtype=np.float64))
    up_times = pedal["time"][pedal["value"] < DOWN_THRESHOLD]
    if not len(up_times):
        return np.full(t.shape, np.inf)
    idx = np.searchsorted(up_times, t, side="right")
    return np.where(idx < len(up_times), up_times[np.clip(idx, 0, len(up_times) - 1)], np.inf)


def sounding_offsets(
    onset: ArrayLike,
    offset: ArrayLike,
    pitch: ArrayLike,
    pedal: NDArray[np.void],
) -> NDArray[np.float64]:
    """When each note stops sounding, given the sustain pedal.

    A note released while the pedal is down keeps sounding until the pedal is lifted. A
    re-struck key ends the previous note of the same pitch at the new onset.
    """
    on = np.asarray(onset, dtype=np.float64)
    off = np.asarray(offset, dtype=np.float64)
    pit = np.asarray(pitch)
    held = pedal_down_at(pedal, off)
    out = np.where(held, np.maximum(off, next_release_after(pedal, off)), off)
    # Re-strikes: cut at the next onset of the same pitch.
    order = np.lexsort((on, pit))
    same_next = np.zeros(len(on), dtype=bool)
    same_next[order[:-1]] = pit[order[:-1]] == pit[order[1:]]
    nxt = np.full(len(on), np.inf)
    nxt[order[:-1]] = on[order[1:]]
    # A pedal that is never lifted: the note rings until the next re-strike or forever.
    return np.where(same_next, np.minimum(out, np.maximum(nxt, on)), out)
