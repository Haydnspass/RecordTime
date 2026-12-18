"""A small additive piano synthesizer with no system dependencies.

It is not meant to sound like a concert grand. It produces piano-like signals (sharp
attacks, inharmonic partials, pitch-dependent decay, dampers on release) quickly and
deterministically, so audio pipelines can be tested anywhere, and its parameters can be
randomized for domain randomization alongside sampled pianos.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from recordtime.audio.notes import as_render_notes
from recordtime.pedal import as_pedal, sounding_offsets

if TYPE_CHECKING:
    from numpy.typing import NDArray

_LN1000 = np.log(1000.0)  # -60 dB


@dataclass(frozen=True)
class AdditivePianoConfig:
    """Timbre parameters of :class:`AdditivePiano`."""

    n_partials: int = 14
    inharmonicity: float = 4e-4
    """String inharmonicity coefficient B at middle C; scales up with pitch."""
    brightness: float = 1.1
    """Partial amplitude roll-off exponent at full velocity (higher = darker)."""
    decay_s_c4: float = 4.0
    """Time for the fundamental of middle C to decay by 60 dB while held."""
    release_s: float = 0.12
    """60 dB decay time after the key is released (damper)."""
    attack_s: float = 0.002
    hammer_noise: float = 0.08
    """Level of the broadband hammer-strike burst relative to the tone."""
    max_note_s: float = 6.0
    detune_cents: float = 0.0
    """Global tuning offset."""

    @classmethod
    def sample(cls, rng: np.random.Generator) -> AdditivePianoConfig:
        """Random but plausible timbre, for domain randomization."""
        return cls(
            n_partials=int(rng.integers(8, 20)),
            inharmonicity=float(rng.uniform(1e-4, 1e-3)),
            brightness=float(rng.uniform(0.8, 1.6)),
            decay_s_c4=float(rng.uniform(2.0, 7.0)),
            release_s=float(rng.uniform(0.06, 0.3)),
            hammer_noise=float(rng.uniform(0.02, 0.2)),
            detune_cents=float(rng.normal(0.0, 8.0)),
        )


class AdditivePiano:
    """Render notes by summing decaying, slightly inharmonic partials."""

    def __init__(self, config: AdditivePianoConfig | None = None, *, seed: int = 0) -> None:
        """Create a synth; ``seed`` fixes the hammer-noise bursts."""
        self.config = config or AdditivePianoConfig()
        self.seed = seed

    def render(
        self, notes: NDArray, sample_rate: int, pedal: NDArray | None = None
    ) -> NDArray[np.float32]:
        """Render notes (see :func:`~recordtime.audio.notes.as_render_notes`) to mono audio.

        Note onsets are sample-accurate: every note starts at
        ``round(onset * sample_rate)``. With ``pedal`` events, released notes keep
        sounding while the sustain pedal is down. The output is peak-normalized to 0.9
        and lasts until the last note has decayed.
        """
        cfg = self.config
        notes = as_render_notes(notes)
        rng = np.random.default_rng(self.seed)
        if not len(notes):
            return np.zeros(0, dtype=np.float32)

        release = sounding_offsets(notes["onset"], notes["offset"], notes["pitch"], as_pedal(pedal))
        held = np.minimum(release - notes["onset"], cfg.max_note_s)
        total_s = float(np.max(notes["onset"] + held)) + cfg.release_s + 0.05
        out = np.zeros(int(np.ceil(total_s * sample_rate)) + 1, dtype=np.float64)
        nyquist = sample_rate / 2
        k = np.arange(1, cfg.n_partials + 1, dtype=np.float64)

        for note, hold in zip(notes, held, strict=True):
            start = round(float(note["onset"]) * sample_rate)
            n = round((hold + cfg.release_s) * sample_rate)
            t = np.arange(n) / sample_rate
            pitch = float(note["pitch"])
            vel = float(note["velocity"]) / 127.0

            f0 = 440.0 * 2 ** ((pitch - 69 + cfg.detune_cents / 100) / 12)
            b = cfg.inharmonicity * 2 ** ((pitch - 60) / 24)
            freqs = k * f0 * np.sqrt(1 + b * k * k)
            keep = freqs < 0.9 * nyquist
            freqs, kk = freqs[keep], k[keep]
            amps = kk ** -(cfg.brightness * (1.6 - vel))
            t60 = cfg.decay_s_c4 * 2 ** (-(pitch - 60) / 18) / (1 + 0.35 * (kk - 1))

            phases = rng.uniform(0, 2 * np.pi, len(freqs))
            decay = np.exp(-_LN1000 * t[:, None] / t60[None, :])
            tone = (np.sin(2 * np.pi * freqs[None, :] * t[:, None] + phases) * decay) @ amps

            env = np.minimum(t / cfg.attack_s, 1.0)
            released = t > hold
            env[released] *= np.exp(-_LN1000 * (t[released] - hold) / cfg.release_s)
            burst = rng.standard_normal(n) * np.exp(-t / 0.004) * cfg.hammer_noise * amps.sum()
            out[start : start + n] += (tone * env + burst) * vel**1.5

        peak = float(np.max(np.abs(out)))
        if peak > 0:
            out *= 0.9 / peak
        return out.astype(np.float32)
