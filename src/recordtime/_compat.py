"""Workarounds for third-party behaviour."""

from __future__ import annotations

import importlib
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import ModuleType


def import_partitura() -> ModuleType:
    """Import partitura without its import-time SoundFont download.

    When pyfluidsynth is importable, ``partitura.utils.fluidsynth`` downloads a ~40 MB
    MuseScore SoundFont over FTP into partitura's package folder as a side effect of
    ``import partitura``. That hangs offline and in sandboxes. We never use partitura's
    audio synthesis, so we hide ``fluidsynth`` from partitura while it is first imported.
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
