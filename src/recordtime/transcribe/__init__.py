"""Real-time piano transcription: audio in, note onsets per key every 10 ms out.

The transcriber is causal with a fixed, small lookahead: its output for a frame may use
audio up to ``lookahead`` frames after it, and nothing later. It is the audio frontend
of the score follower.

Needs the ``transcribe`` extra (PyTorch).
"""

from recordtime.transcribe.features import FeatureConfig, log_mel
from recordtime.transcribe.targets import N_KEYS, Targets, note_targets

__all__ = ["N_KEYS", "FeatureConfig", "Targets", "log_mel", "note_targets"]
