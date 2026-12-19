"""Workarounds for third-party behaviour."""

from __future__ import annotations

import contextlib
import importlib
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path
    from types import ModuleType


def import_partitura() -> ModuleType:
    """Import partitura without its import-time SoundFont download.

    When pyfluidsynth is importable, ``partitura.utils.fluidsynth`` downloads a ~40 MB
    MuseScore SoundFont over FTP into partitura's package folder as a side effect of
    ``import partitura``. That hangs offline and in sandboxes. We hide ``fluidsynth``
    from partitura while it is first imported; :func:`partitura_fluidsynth` turns its
    synthesis back on, with a SoundFont of our choosing.
    """
    if (module := sys.modules.get("partitura")) is not None:
        return module
    had_fluidsynth = "fluidsynth" in sys.modules
    saved = sys.modules.get("fluidsynth")
    sys.modules["fluidsynth"] = None  # ty: ignore[invalid-assignment]  # import now fails
    try:
        return importlib.import_module("partitura")
    finally:
        if had_fluidsynth and saved is not None:
            sys.modules["fluidsynth"] = saved
        else:
            del sys.modules["fluidsynth"]


@contextlib.contextmanager
def partitura_fluidsynth(soundfont: Path) -> Generator[None]:
    """Let partitura synthesize audio with FluidSynth and ``soundfont``, temporarily.

    Matchmaker's audio followers synthesize the score with partitura, which (after
    :func:`import_partitura`) believes FluidSynth is missing and whose default SoundFont
    is the one it would have downloaded.
    """
    import fluidsynth  # noqa: PLC0415  (optional dependency, ``render`` extra)

    import_partitura()
    from partitura.io import exportaudio  # noqa: PLC0415
    from partitura.utils import fluidsynth as pt_fluidsynth  # noqa: PLC0415

    functions = (pt_fluidsynth.synthesize_fluidsynth, exportaudio.save_wav_fluidsynth)
    saved = (
        pt_fluidsynth.HAS_FLUIDSYNTH,
        pt_fluidsynth.Synth,
        exportaudio.HAS_FLUIDSYNTH,
        [f.__defaults__ for f in functions],
    )
    default = pt_fluidsynth.DEFAULT_SOUNDFONT
    pt_fluidsynth.HAS_FLUIDSYNTH = exportaudio.HAS_FLUIDSYNTH = True
    pt_fluidsynth.Synth = fluidsynth.Synth
    for f in functions:
        f.__defaults__ = tuple(str(soundfont) if d == default else d for d in f.__defaults__ or ())
    try:
        yield
    finally:
        pt_fluidsynth.HAS_FLUIDSYNTH, pt_fluidsynth.Synth, exportaudio.HAS_FLUIDSYNTH, defaults = (
            saved
        )
        for f, d in zip(functions, defaults, strict=True):
            f.__defaults__ = d
