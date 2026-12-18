"""Reading and writing performed notes as MIDI files."""

from __future__ import annotations

from typing import TYPE_CHECKING

import mido
import numpy as np

from recordtime.pedal import PEDAL_DTYPE, SUSTAIN_CC

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

TICKS_PER_BEAT = 960
#: Fixed MIDI tempo used for files we write: 120 BPM, so 1 s = 2 beats.
MIDI_TEMPO_US = 500_000


def _seconds_to_ticks(seconds: NDArray[np.float64]) -> NDArray[np.int64]:
    beats = seconds * 1e6 / MIDI_TEMPO_US
    return np.round(beats * TICKS_PER_BEAT).astype(np.int64)


def write_midi(
    notes: NDArray[np.void], path: str | Path, *, pedal: NDArray[np.void] | None = None
) -> None:
    """Write notes with ``onset``/``offset`` (s), ``pitch`` and ``velocity`` to a MIDI file.

    Times are stored at a fixed 120 BPM, so seconds are preserved exactly up to tick
    resolution (~0.5 ms). ``pedal`` events (:data:`~recordtime.pedal.PEDAL_DTYPE`) are
    written as sustain control changes (CC64).
    """
    on_ticks = _seconds_to_ticks(notes["onset"])
    off_ticks = np.maximum(_seconds_to_ticks(notes["offset"]), on_ticks + 1)
    # (tick, order, message): at the same tick note-offs, then pedal, then note-ons.
    events: list[tuple[int, int, mido.Message]] = []
    for on, off, pitch, vel in zip(
        on_ticks, off_ticks, notes["pitch"], notes["velocity"], strict=True
    ):
        events.append((int(on), 3, mido.Message("note_on", note=int(pitch), velocity=int(vel))))
        events.append((int(off), 0, mido.Message("note_off", note=int(pitch), velocity=0)))
    if pedal is not None:
        for tick, value in zip(_seconds_to_ticks(pedal["time"]), pedal["value"], strict=True):
            msg = mido.Message("control_change", control=SUSTAIN_CC, value=int(value))
            events.append((int(tick), 2, msg))
    events.sort(key=lambda e: (e[0], e[1]))

    track = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=MIDI_TEMPO_US, time=0)])
    last = 0
    for tick, _, msg in events:
        track.append(msg.copy(time=tick - last))
        last = tick
    track.append(mido.MetaMessage("end_of_track", time=0))
    mido.MidiFile(ticks_per_beat=TICKS_PER_BEAT, tracks=[track]).save(str(path))


def write_score_midi(
    onset_quarters: NDArray[np.float64],
    duration_quarters: NDArray[np.float64],
    pitch: NDArray[np.int16],
    path: str | Path,
    *,
    velocity: int = 64,
) -> None:
    """Write a score (positions in quarters) as a deadpan MIDI file at 120 QPM."""
    notes = np.zeros(
        len(pitch), dtype=[("onset", "f8"), ("offset", "f8"), ("pitch", "i2"), ("velocity", "i2")]
    )
    seconds_per_quarter = MIDI_TEMPO_US / 1e6
    notes["onset"] = onset_quarters * seconds_per_quarter
    notes["offset"] = (onset_quarters + duration_quarters) * seconds_per_quarter
    notes["pitch"] = pitch
    notes["velocity"] = velocity
    write_midi(notes, path)


def read_midi_notes(path: str | Path) -> NDArray[np.float64]:
    """Read a MIDI file into an ``(n, 4)`` array of ``onset, offset, pitch, velocity``.

    Times are in seconds (tempo changes respected), sorted by onset.
    """
    open_notes: dict[tuple[int, int], tuple[float, int]] = {}
    rows: list[tuple[float, float, int, int]] = []
    now = 0.0
    for msg in mido.MidiFile(str(path)):  # iterating yields delta times in seconds
        now += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            open_notes[(msg.channel, msg.note)] = (now, msg.velocity)
        elif msg.type in {"note_off", "note_on"}:
            start = open_notes.pop((msg.channel, msg.note), None)
            if start is not None:
                rows.append((start[0], now, msg.note, start[1]))
    out = np.array(rows, dtype=np.float64).reshape(-1, 4)
    return out[np.argsort(out[:, 0], kind="stable")]


def read_midi_pedal(path: str | Path) -> NDArray[np.void]:
    """Read sustain pedal (CC64) events of a MIDI file, times in seconds."""
    rows: list[tuple[float, int]] = []
    now = 0.0
    for msg in mido.MidiFile(str(path)):
        now += msg.time
        if msg.type == "control_change" and msg.control == SUSTAIN_CC:
            rows.append((now, msg.value))
    return np.array(rows, dtype=PEDAL_DTYPE)
