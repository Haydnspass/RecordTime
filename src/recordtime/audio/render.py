"""Turn performed notes into (augmented) audio and save it next to the ground truth."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import soundfile as sf

from recordtime.audio.augment import AugmentConfig, augment_audio

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

DEFAULT_SAMPLE_RATE = 22_050


class Renderer(Protocol):
    """Anything that turns notes into mono audio (see :mod:`recordtime.audio`)."""

    def render(
        self, notes: NDArray, sample_rate: int, pedal: NDArray | None = None
    ) -> NDArray[np.float32]:
        """Render notes and optional sustain pedal events to mono audio.

        Notes have ``onset``/``offset`` in seconds, ``pitch`` and ``velocity``; pedal
        events follow :data:`~recordtime.pedal.PEDAL_DTYPE`.
        """
        ...


@dataclass(frozen=True, eq=False)
class RenderedAudio:
    """Audio of a performance.

    Sample ``i`` is at time ``i / sample_rate`` seconds, the same clock as the notes and
    ground-truth trajectory it was rendered from.
    """

    audio: NDArray[np.float32]
    sample_rate: int
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        """Length in seconds."""
        return len(self.audio) / self.sample_rate

    def save(self, path: str | Path) -> Path:
        """Write audio and a ``.json`` sidecar with renderer and augmentation parameters.

        The format follows the extension, e.g. ``.flac`` or ``.wav``.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, self.audio, self.sample_rate)
        path.with_suffix(".json").write_text(json.dumps(self.info, indent=2, default=str))
        return path


def render_notes(
    notes: NDArray,
    renderer: Renderer,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    pedal: NDArray | None = None,
    augment: AugmentConfig | None = None,
    rng: np.random.Generator | int | None = None,
) -> RenderedAudio:
    """Render notes and optionally pass them through a random acoustic chain.

    Args:
        notes: Performed notes, e.g. :attr:`SimulatedPerformance.notes`.
        renderer: An :class:`~recordtime.audio.synth.AdditivePiano`,
            :class:`~recordtime.audio.fluid.FluidSynthPiano`, ...
        sample_rate: Output sample rate.
        pedal: Sustain pedal events, e.g. :attr:`SimulatedPerformance.pedal`.
        augment: Augmentation ranges; ``None`` renders dry.
        rng: Random generator or seed for the augmentation.
    """
    audio = renderer.render(notes, sample_rate, pedal)
    info: dict[str, Any] = {"renderer": type(renderer).__name__, "sample_rate": sample_rate}
    for attr in ("soundfont", "config", "preset"):
        if hasattr(renderer, attr):
            info[attr] = getattr(renderer, attr)
    if augment is not None:
        audio, info["augment"] = augment_audio(audio, sample_rate, augment, rng)
    return RenderedAudio(audio, sample_rate, info)


def load_audio(path: str | Path) -> tuple[NDArray[np.float32], int]:
    """Read an audio file as mono float32 and its sample rate."""
    data, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    return data.mean(axis=1), int(sample_rate)
