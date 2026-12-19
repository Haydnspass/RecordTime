"""Sound devices for the Settings window.

Uses `sounddevice <https://python-sounddevice.readthedocs.io>`_ (PortAudio), the library
the live follower opens the microphone with, so the names listed are names it can open.
It is optional (``uv sync --extra audio``); without it the list is empty and says why.
"""

from __future__ import annotations

import dataclasses
import threading
from typing import TYPE_CHECKING, Any

from recordtime.app.protocol import AudioDevice, AudioDevices

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

WIRELESS_HINTS = ("airplay", "airpods", "homepod", "bluetooth")
"""Name fragments of devices that add a large, varying output delay."""

_lock = threading.Lock()


def _query() -> tuple[Sequence[dict[str, Any]], int, int]:
    import sounddevice as sd  # noqa: PLC0415

    with _lock:
        # PortAudio keeps the list from start-up; restart it to see devices plugged in since.
        sd._terminate()
        sd._initialize()
        default_in, default_out = sd.default.device
        return list(sd.query_devices()), int(default_in), int(default_out)


def list_devices(
    query: Callable[[], tuple[Sequence[dict[str, Any]], int, int]] = _query,
) -> AudioDevices:
    """Every input and output device, defaults marked."""
    try:
        raw, default_in, default_out = query()
    except ImportError:
        return AudioDevices(
            devices=[], error="Audio support is not installed (uv sync --extra audio)."
        )
    except OSError as err:  # PortAudio library missing or failing
        return AudioDevices(devices=[], error=f"Cannot list sound devices: {err}")
    devices = [
        AudioDevice(
            name=str(d["name"]),
            inputs=int(d["max_input_channels"]),
            outputs=int(d["max_output_channels"]),
            default_input=i == default_in,
            default_output=i == default_out,
            sample_rate=float(d["default_samplerate"]),
            wireless=any(h in str(d["name"]).lower() for h in WIRELESS_HINTS),
        )
        for i, d in enumerate(raw)
    ]
    # Two identical displays list the same device twice; one entry, defaults kept.
    unique: dict[tuple[str, int, int], AudioDevice] = {}
    for d in devices:
        key = (d.name, d.inputs, d.outputs)
        seen = unique.get(key)
        unique[key] = (
            d
            if seen is None
            else dataclasses.replace(
                seen,
                default_input=seen.default_input or d.default_input,
                default_output=seen.default_output or d.default_output,
            )
        )
    return AudioDevices(devices=list(unique.values()), error=None)
