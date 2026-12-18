# RecordTime

[![CI](https://github.com/Haydnspass/RecordTime/actions/workflows/ci.yml/badge.svg)](https://github.com/Haydnspass/RecordTime/actions/workflows/ci.yml)

From audio recording to score position: real-time score following for piano, aimed at
live orchestra accompaniment for practice and performance.

The system listens to an acoustic piano through a microphone, and continuously estimates
**where in the score** the player is and **how fast** they are going. It is built to cope
with practice: stops, restarts a few bars back, slow passages and wrong notes. Later it
drives a time-stretched minus-one orchestra recording, and learns the player's rubato
from their own earlier takes.

## Status: phase 0

Data and evaluation foundations:

- **Score model** (`recordtime.score`): load MusicXML / MEI / MIDI via
  [partitura](https://github.com/CPJKU/partitura) into onset-sorted notes and chord
  events. Positions are in quarter notes.
- **Performance simulator** (`recordtime.simulate`): turns a score into realistic MIDI
  performances with exact ground truth, so labelled training and test data is unlimited:
  - smooth rubato (Ornstein-Uhlenbeck log-tempo), final ritardando, timing and chord
    asynchrony noise, dynamics;
  - practice sessions: passages with stops, restarts (jump back), skips forward, pauses
    and slow practice;
  - mistakes: missed, wrong and extra notes, hesitations;
  - sustain pedal (CC64): syncopated pedalling, changed shortly after the bass note
    changes, released at stops. `SimulatedPerformance.sounding_offsets` gives when notes
    actually stop sounding.
- **Ground truth** (`recordtime.trajectory`): score position over time as segments of
  continuous playing.
- **Metrics** (`recordtime.evaluation`): causal error in milliseconds (tempo-normalized),
  fraction within 50/100/300 ms, and recovery time after restarts.
- **Audio rendering** (`recordtime.audio`): performances to audio on the same clock as
  the ground truth, so labels stay exact:
  - `AdditivePiano`: dependency-free additive synth (inharmonic partials, pitch-dependent
    decay, dampers) with randomizable timbre; fast, used in tests and CI;
  - `FluidSynthPiano`: sampled pianos from any SoundFont (`.sf2`) via FluidSynth. Each
    SoundFont's onset delay (note-on to audible sound, per key and velocity) is measured
    once and cached next to it, and notes are scheduled early by that delay so they
    sound at their labelled time (median error < 0.3 ms);
  - augmentation: synthetic rooms (RT60, direct-to-reverb ratio), mic EQ and filters,
    coloured background noise at a target SNR, gain. The direct sound is never delayed.
- **Baselines** (`recordtime.baselines`): reference followers from
  [Matchmaker](https://pymatchmaker.readthedocs.io) (OLTW, HMM).

## Development

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-extras          # create .venv with all dependencies
uv run prek install           # git hooks: ruff, ty, lockfile check
uv run pytest                 # tests (add --cov for coverage)
uv run ruff check . && uv run ruff format . && uv run ty check
```

Simulate practice sessions of a score:

```bash
uv run recordtime simulate path/to/score.musicxml out/ --n 10 --mode practice --qpm 66
```

Each take is written as `<name>_<mode>_<i>.mid` (the performance) plus `.npz` (labelled
notes, ground-truth trajectory and passages).

Render them to augmented audio:

```bash
uv run recordtime render out/ --out audio/                        # additive synth
uv run recordtime render out/ --out audio/ --soundfont piano.sf2  # sampled piano
```

Refresh the onset calibration with `uv run recordtime calibrate piano.sf2`.
SoundFont rendering needs the FluidSynth library (`brew install fluid-synth`) and
`uv sync --extra render`. Set `RECORDTIME_SOUNDFONT` to skip `--soundfont`.

## Conventions

- Score position: quarter notes from the start of the score ("quarters"); repeats are
  not unfolded.
- Tempo: quarters per minute (QPM) in configs, quarters per second internally.
- Time: seconds.
