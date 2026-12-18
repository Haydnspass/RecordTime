"""Render notes with FluidSynth and a SoundFont (e.g. a sampled grand piano).

Needs the FluidSynth library (``brew install fluid-synth`` / ``apt install
libfluidsynth3``) and the ``render`` extra (``uv sync --extra render``).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from recordtime.audio.notes import as_render_notes

if TYPE_CHECKING:
    from numpy.typing import NDArray

#: Environment variable naming a default SoundFont file.
SOUNDFONT_ENV = "RECORDTIME_SOUNDFONT"
_CHUNK = 4096


def default_soundfont() -> Path | None:
    """SoundFont from ``$RECORDTIME_SOUNDFONT`` if it is set and exists."""
    value = os.environ.get(SOUNDFONT_ENV)
    return Path(value) if value and Path(value).is_file() else None


def fluidsynth_available() -> bool:
    """Whether pyfluidsynth and the FluidSynth library can be loaded."""
    try:
        import fluidsynth  # noqa: F401, PLC0415
    except (ImportError, OSError):
        return False
    return True


class FluidSynthPiano:
    """Offline SoundFont renderer. Reverb and chorus are off: rooms are added separately."""

    def __init__(
        self,
        soundfont: str | Path,
        *,
        bank: int = 0,
        preset: int = 0,
        gain: float = 0.4,
        tail_s: float = 2.0,
    ) -> None:
        """Configure a renderer for one SoundFont preset (General MIDI piano by default)."""
        self.soundfont = Path(soundfont)
        if not self.soundfont.is_file():
            msg = f"SoundFont not found: {self.soundfont}"
            raise FileNotFoundError(msg)
        self.bank, self.preset, self.gain, self.tail_s = bank, preset, gain, tail_s

    def render(self, notes: NDArray, sample_rate: int) -> NDArray[np.float32]:
        """Render notes to mono float audio at ``sample_rate``.

        Events are scheduled sample-accurately; the synth is run block-wise between them.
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
        synth = fluidsynth.Synth(
            gain=self.gain,
            samplerate=float(sample_rate),
            **{"synth.reverb.active": 0, "synth.chorus.active": 0},
        )
        try:
            sfid = synth.sfload(str(self.soundfont))
            if sfid < 0:
                msg = f"FluidSynth could not load {self.soundfont}"
                raise RuntimeError(msg)
            synth.program_select(0, sfid, self.bank, self.preset)

            # (sample, order, pitch, velocity): note-offs (order 0) before note-ons.
            events = [
                (round(n["onset"] * sample_rate), 1, int(n["pitch"]), int(n["velocity"]))
                for n in notes
            ]
            events += [(round(n["offset"] * sample_rate), 0, int(n["pitch"]), 0) for n in notes]
            events.sort()

            blocks: list[NDArray[np.int16]] = []
            cursor = 0

            def advance(to: int) -> None:
                nonlocal cursor
                while cursor < to:
                    n = min(_CHUNK, to - cursor)
                    blocks.append(np.asarray(synth.get_samples(n), dtype=np.int16))
                    cursor += n

            for sample, is_on, pitch, velocity in events:
                advance(sample)
                if is_on:
                    synth.noteon(0, pitch, velocity)
                else:
                    synth.noteoff(0, pitch)
            advance(cursor + round(self.tail_s * sample_rate))
        finally:
            synth.delete()

        stereo = np.concatenate(blocks).reshape(-1, 2).astype(np.float32) / 32768.0
        return stereo.mean(axis=1)
