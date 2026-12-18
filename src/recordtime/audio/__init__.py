"""Audio rendering of performances, and acoustic augmentation."""

from recordtime.audio.augment import AugmentConfig, augment_audio, synthetic_room_ir
from recordtime.audio.calibration import OnsetDelayTable, measure_onset_delays
from recordtime.audio.fluid import FluidSynthPiano, default_soundfont, fluidsynth_available
from recordtime.audio.notes import RENDER_NOTE_DTYPE, as_render_notes
from recordtime.audio.render import (
    DEFAULT_SAMPLE_RATE,
    RenderedAudio,
    Renderer,
    load_audio,
    render_notes,
)
from recordtime.audio.synth import AdditivePiano, AdditivePianoConfig

__all__ = [
    "DEFAULT_SAMPLE_RATE",
    "RENDER_NOTE_DTYPE",
    "AdditivePiano",
    "AdditivePianoConfig",
    "AugmentConfig",
    "FluidSynthPiano",
    "OnsetDelayTable",
    "RenderedAudio",
    "Renderer",
    "as_render_notes",
    "augment_audio",
    "default_soundfont",
    "fluidsynth_available",
    "load_audio",
    "measure_onset_delays",
    "render_notes",
    "synthetic_room_ir",
]
