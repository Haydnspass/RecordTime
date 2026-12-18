"""Render notes with FluidSynth and a SoundFont (e.g. a sampled grand piano).

Needs the FluidSynth library (``brew install fluid-synth`` / ``apt install
libfluidsynth3``) and the ``render`` extra (``uv sync --extra render``).
"""

from __future__ import annotations

import contextlib
import os
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy import signal

from recordtime.audio.calibration import (
    ONSET_THRESHOLD_DB,
    OnsetDelayTable,
    measure_onset_delays,
)
from recordtime.audio.notes import as_render_notes
from recordtime.pedal import SUSTAIN_CC, as_pedal

if TYPE_CHECKING:
    from numpy.typing import NDArray

#: Environment variable naming a default SoundFont file.
SOUNDFONT_ENV = "RECORDTIME_SOUNDFONT"
_CHUNK = 4096
#: FluidSynth renders in blocks of this many samples (FLUID_BUFSIZE) and applies
#: note events only at block boundaries.
_BLOCK = 64
#: Render internally at least at this rate, so block quantization stays below 0.73 ms.
_MIN_INTERNAL_RATE = 44_100
#: Bump when rendering changes in a way that invalidates cached onset calibrations.
_CALIBRATION_VERSION = 2
_CALIBRATION_CACHE: dict[tuple[str, int, int, int, float], OnsetDelayTable] = {}


def default_soundfont() -> Path | None:
    """SoundFont from ``$RECORDTIME_SOUNDFONT`` if it is set and exists."""
    value = os.environ.get(SOUNDFONT_ENV)
    return Path(value) if value and Path(value).is_file() else None


def clear_calibration_cache() -> None:
    """Forget onset calibrations held in memory (cached files are kept)."""
    _CALIBRATION_CACHE.clear()


def fluidsynth_available() -> bool:
    """Whether pyfluidsynth and the FluidSynth library can be loaded."""
    try:
        import fluidsynth  # noqa: F401, PLC0415
    except (ImportError, OSError):
        return False
    return True


def _event_list(
    notes: NDArray[np.void],
    starts: NDArray[np.float64],
    stops: NDArray[np.float64],
    pedal: NDArray[np.void],
    *,
    lead: float,
    rate: int,
) -> list[tuple[int, int, int, int]]:
    """Synth events ``(sample, kind, a, b)`` snapped to FluidSynth block boundaries.

    ``kind`` orders events at the same sample: note-off (0), pedal CC (1), note-on (2).
    """

    def block(t: float) -> int:
        return round(t * rate / _BLOCK) * _BLOCK

    pitches, velocities = notes["pitch"].tolist(), notes["velocity"].tolist()
    events = [
        (block(t), 2, p, v) for t, p, v in zip(starts.tolist(), pitches, velocities, strict=True)
    ]
    events += [(block(t), 0, p, 0) for t, p in zip(stops.tolist(), pitches, strict=True)]
    events += [
        (block(t + lead), 1, SUSTAIN_CC, v)
        for t, v in zip(pedal["time"].tolist(), pedal["value"].tolist(), strict=True)
    ]
    events.sort()
    return events


class FluidSynthPiano:
    """Offline SoundFont renderer. Reverb and chorus are off: rooms are added separately.

    By default each note is scheduled early by the SoundFont's measured onset delay
    (see :mod:`recordtime.audio.calibration`), so notes become audible at their labelled
    onset times. The calibration is measured on first use and cached in a JSON file
    next to the SoundFont when that folder is writable.
    """

    def __init__(
        self,
        soundfont: str | Path,
        *,
        bank: int = 0,
        preset: int = 0,
        gain: float = 0.4,
        tail_s: float = 2.0,
        onset_delays: OnsetDelayTable | Literal["auto"] | None = "auto",
    ) -> None:
        """Configure a renderer for one SoundFont preset (General MIDI piano by default).

        Args:
            soundfont: Path to an ``.sf2`` / ``.sf3`` file.
            bank: SoundFont bank.
            preset: SoundFont preset (0 = acoustic grand in General MIDI).
            gain: FluidSynth master gain.
            tail_s: Silence rendered after the last event, for the release.
            onset_delays: ``"auto"`` to calibrate (cached), a measured table, or
                ``None`` to schedule notes exactly at note-on without compensation.
        """
        self.soundfont = Path(soundfont)
        if not self.soundfont.is_file():
            msg = f"SoundFont not found: {self.soundfont}"
            raise FileNotFoundError(msg)
        self.bank, self.preset, self.gain, self.tail_s = bank, preset, gain, tail_s
        self._onset_delays = onset_delays

    @property
    def calibration_path(self) -> Path:
        """Where the onset calibration of this SoundFont preset is cached."""
        return self.soundfont.with_name(
            f"{self.soundfont.name}.bank{self.bank}-preset{self.preset}.onsets.json"
        )

    def onset_delay_table(self) -> OnsetDelayTable | None:
        """The onset delays used for compensation, calibrating on first use if needed."""
        if self._onset_delays != "auto":
            return self._onset_delays
        key = (
            str(self.soundfont.resolve()),
            self.soundfont.stat().st_size,
            self.bank,
            self.preset,
            self.gain,
        )
        if key in _CALIBRATION_CACHE:
            return _CALIBRATION_CACHE[key]
        meta = {
            "soundfont": self.soundfont.name,
            "soundfont_bytes": key[1],
            "bank": self.bank,
            "preset": self.preset,
            "gain": self.gain,
            "threshold_db": ONSET_THRESHOLD_DB,
            "version": _CALIBRATION_VERSION,
        }
        table = None
        if self.calibration_path.is_file():
            cached = OnsetDelayTable.load(self.calibration_path)
            if all(cached.meta.get(k) == v for k, v in meta.items()):
                table = cached
        if table is None:
            raw = FluidSynthPiano(
                self.soundfont,
                bank=self.bank,
                preset=self.preset,
                gain=self.gain,
                tail_s=0.5,
                onset_delays=None,
            )
            table = measure_onset_delays(raw, meta=meta)
            # A read-only location (e.g. a system SoundFont) keeps it in memory only.
            with contextlib.suppress(OSError):
                table.save(self.calibration_path)
        _CALIBRATION_CACHE[key] = table
        return table

    def render(
        self, notes: NDArray, sample_rate: int, pedal: NDArray | None = None
    ) -> NDArray[np.float32]:
        """Render notes (and optional sustain ``pedal`` events) to mono audio.

        FluidSynth applies note events only at 64-sample block boundaries, so events are
        snapped to the nearest boundary (error within half a block). Below 44.1 kHz the
        synth runs at 44.1 kHz and the result is resampled without delay, keeping that
        error under 0.73 ms at any output rate.
        """
        try:
            import fluidsynth  # noqa: PLC0415
        except (ImportError, OSError) as e:
            msg = (
                "FluidSynth is not available. Install the library (macOS: "
                "`brew install fluid-synth`) and `uv sync --extra render`."
            )
            raise RuntimeError(msg) from e

        notes = as_render_notes(notes)
        table = self.onset_delay_table()
        delays = (
            np.zeros(len(notes))
            if table is None or not len(notes)
            else table(notes["pitch"], notes["velocity"])
        )
        # Shift everything by the largest delay so early-scheduled notes stay at t >= 0,
        # then drop that lead-in from the output.
        lead = max(0.0, float(delays.max(initial=0.0)))
        starts = notes["onset"] - delays + lead
        stops = np.maximum(notes["offset"] - delays + lead, starts)
        rate = max(sample_rate, _MIN_INTERNAL_RATE)
        synth = fluidsynth.Synth(
            gain=self.gain,
            samplerate=float(rate),
            **{"synth.reverb.active": 0, "synth.chorus.active": 0},
        )
        try:
            sfid = synth.sfload(str(self.soundfont))
            if sfid < 0:
                msg = f"FluidSynth could not load {self.soundfont}"
                raise RuntimeError(msg)
            synth.program_select(0, sfid, self.bank, self.preset)

            events = _event_list(notes, starts, stops, as_pedal(pedal), lead=lead, rate=rate)
            blocks: list[NDArray[np.int16]] = []
            cursor = 0

            def advance(to: int) -> None:
                nonlocal cursor
                while cursor < to:
                    n = min(_CHUNK, to - cursor)
                    blocks.append(np.asarray(synth.get_samples(n), dtype=np.int16))
                    cursor += n

            for sample, kind, a, b in events:
                advance(sample)
                if kind == 2:
                    synth.noteon(0, a, b)
                elif kind == 1:
                    synth.cc(0, a, b)
                else:
                    synth.noteoff(0, a)
            advance(cursor + round(self.tail_s * rate))
        finally:
            synth.delete()

        stereo = np.concatenate(blocks).reshape(-1, 2).astype(np.float64) / 32768.0
        mono = stereo.mean(axis=1)
        if rate != sample_rate:
            ratio = Fraction(sample_rate, rate)
            mono = signal.resample_poly(mono, ratio.numerator, ratio.denominator)
        return mono[round(lead * sample_rate) :].astype(np.float32)
