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
  - mistakes: missed, wrong and extra notes, hesitations; incomplete chords (inner
    voices dropped first), fumbles (bursts of misses and wrong notes), and corrections
    (stop after a wrong note, go back a few chords, replay). Mistake rates rise with the
    notes per second a passage demands at the tempo it is played;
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
  [Matchmaker](https://pymatchmaker.readthedocs.io) (OLTW, HMM), and a naive
  sequential follower as a floor.
- **Benchmark** (`recordtime.benchmark`): a fixed, reproducible test set and a runner.
  - simulated run-throughs and practice sessions of each score, as MIDI and as audio
    rendered on several pianos with room and mic augmentation;
  - real performances from the [ASAP dataset](https://github.com/fosfrancesco/asap-dataset),
    evaluated at annotated beats where a note starts (the true position is known only at
    beats, and at a beat without a new note a follower cannot know it yet);
  - the same real performances with their recorded audio from
    [MAESTRO](https://magenta.tensorflow.org/datasets/maestro), where available
    (`--maestro-root`), for audio followers;
  - every follower runs on every case; results per case (`results.jsonl`) and a summary
    table (`summary.md`) with accuracy, recovery after restarts, how often a follower sits
    in a look-alike passage, and run time. Audio followers synthesize the score with
    `--score-soundfont`; pick a piano that did not render the benchmark audio.
- **Splits by piece** (`splits/asap.json`, `recordtime.benchmark.splits`): ASAP's 235
  pieces are divided into train (150), validation (34) and test (50) by piece, never by
  performance, with repeat variants of a piece kept together. Composers with fewer than
  five pieces (Rachmaninoff, Ravel, Debussy, Scriabin, ...) are test-only, to check that
  results carry over to unfamiliar styles. The user's own pieces form a separate `own`
  group, used for testing only. Develop and tune on `val`; report `test` and `own`.
- **Real-time transcriber** (`recordtime.transcribe`, extra `transcribe`): audio in,
  per-key note onsets every 10 ms out, as the follower's audio frontend.
  - causal log-mel features (each window ends at its frame time) and a small
    convolutional-recurrent network (~2M parameters) that never looks back further than
    its state or ahead further than a fixed `--lookahead` (default 30 ms): it is trained
    to label each frame that many frames late; streaming one block at a time gives the
    same output as offline;
  - trained on benchmarks built from **train** pieces only (rendered real and simulated
    performances; recordings to come), validated on real recordings of val pieces;
  - scored by note-onset precision, recall and F1 within 50 ms, and the mean lag.
- **Repeated passages** (`recordtime.repeats`): finds long repeats and positions that
  sound the same as others given the last few chords, where a restart is ambiguous
  (`recordtime info` warns about them), and ranks candidate restart points by how players
  practise: going back a short way, recently practised spots and phrase beginnings first.
- **Accompaniment bar maps** (`recordtime.accompany`): aligns a recording of the
  accompaniment (e.g. a minus-one track) to the matching part of the score, offline, and
  writes where every bar starts in the recording, its tempo there and how sure the match
  is. Silence before the first sound is skipped; where the accompaniment rests (the
  soloist plays alone) the bars are spread over the silence up to the re-entry; bars the
  recording leaves out (optional cuts) are found as jumps and reported. Recordings stay
  local; only the bar map is meant to be kept.
- **Time-stretching playback** (`recordtime.accompany.stretch`): plays the accompaniment
  block by block at whatever rate the follower asks for, at constant pitch, in stereo
  float32, with numpy/scipy only. `process(n, rate)` takes a new rate (0.25-2) every
  block; `seek(sample)` jumps anywhere with a crossfade; `position` says which source
  sample is being heard.
  - default: a **phase vocoder** with identity phase locking and peak tracking (partials
    stay coherent; both channels get one phase rotation, so the stereo image holds),
    phase resets at transients (attacks stay sharp), and exact reconstruction at rate 1.
    Frame 2048 / hop 512 at 44.1-48 kHz; latency from a block's rate or seek to hearing
    it at most 1535 samples (35 ms at 44.1 kHz). A seek crossfades over 1536 samples.
  - alternative: **WSOLA** (frame 1024, latency 23 ms, about twice as fast). It keeps
    attacks crisper, but polyphonic sound has no single period to lock onto, so it tends
    to make sustained chords warble and to double bits of attacks. On 40 s of the Rach 3
    Intermezzo minus-one track the phase vocoder stays closer to the source spectrum
    near rate 1, where practice mostly runs (log-spectral distance 0.7 against 0.8 dB at
    0.9x and 1.1x), and at 1.6x (1.2 against 1.3 dB); the two tie at 0.8x and 1.25x,
    and WSOLA is closer at 0.6x (1.1 against 1.2 dB). The phase vocoder is the default
    for that, for its exact output at rate 1 and its stereo handling; listen to both
    with `--method` before settling it.
  - realtime factor on an M1 Max, stereo 44.1 kHz, a new rate every block:
    phase vocoder ~35x, WSOLA ~70x (`recordtime accompany stretch-bench`).
  - tested on tempo curves a live player asks for (from ASAP performance pairs): 0.9x
    and 1.1x, a +-10 % drift over 8 s, a ritardando from 1.0 to 0.5 over 3 s, a fermata
    at 0.3x for 1 s, and a new rate every 30 ms in 3 % steps; pitch, clicks and the
    source played (the integral of the rate) are checked in each.
  - `recordtime.accompany.Steer` is a stateless adapter for the accompaniment
    controller: score position (quarters) to recording seconds through the bar map,
    and tempo (quarters per second) to stretch rate, `qps / recording_qps(position)`.
- **Mac app** (`app/`, SwiftUI): the playing view (large bar number, beat, rehearsal mark,
  tempo, what comes next), bookmarks you reach with keys or a page-turner pedal, and the
  library, fed by `recordtime serve` (`recordtime.app`), which streams the follower's
  position to the app. For now a fake follower plays a demo piece; see `app/README.md`.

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

Build and run the benchmark (with a local copy of ASAP for real performances):

```bash
uv run recordtime benchmark build bench/ \
    -s ballade=path/to/ballade.musicxml -s nocturne=path/to/op48-1.mxl@50 \
    --asap-root path/to/asap --asap-piece Chopin/Ballades/1 --maestro-root path/to/maestro \
    --soundfont piano.sf2
uv run recordtime benchmark run bench/ --score-soundfont other-piano.sf2

# train the transcriber: a corpus from the train pieces, validated on val recordings
uv run recordtime benchmark build bench-train/ --asap-root data/asap \
    --split-file splits/asap.json --split train --max-real-per-piece 3 --simulate-asap \
    --n-performance 1 --n-practice 1 --sr 16000 --soundfont piano.sf2
uv run recordtime transcribe train runs/t0 --train bench-train/ --val bench-val/ \
    --val-kind recorded

# a broad benchmark: every validation piece of ASAP, simulated and real, plus your pieces
git clone --depth 1 https://github.com/fosfrancesco/asap-dataset data/asap
uv run recordtime benchmark fetch-maestro data/maestro --asap-root data/asap \
    --split-file splits/asap.json --split val --max-per-piece 2
uv run recordtime benchmark build bench-val/ --asap-root data/asap \
    --split-file splits/asap.json --split val --max-real-per-piece 2 --simulate-asap \
    --n-performance 1 --n-practice 1 --maestro-root data/maestro \
    -s my-piece=scores/mine.mxl --soundfont piano.sf2
uv run recordtime benchmark run bench/ -f mm-audio-arzt --kind practice

# map a minus-one track to the orchestra part (here the second piano of a reduction)
uv run recordtime accompany parts score.mxl
uv run recordtime accompany align score.mxl minus-one.mp3 data/align/piece.json --part P2

# listen to the stretcher: 45 s of the track ramped from 0.6x to 1.6x, with two jumps
uv run recordtime accompany stretch minus-one.mp3 data/stretch/ramp.wav --duration 45 \
    --rate 0.6 --to-rate 1.6 --seek 10=30 --seek 20=5 [--method wsola]
uv run recordtime accompany stretch-bench
```

Scores are given as `[name=]path[@qpm]`. A simulated piece named like an ASAP folder
(`chopin-ballades-1`) takes its tempo from the real performances. Followers report
positions after each note; `--grace-ms` (default 10) sets how long after a note onset or
beat their report is read.

Refresh the onset calibration with `uv run recordtime calibrate piano.sf2`.
SoundFont rendering needs the FluidSynth library (`brew install fluid-synth`) and
`uv sync --extra render`. Set `RECORDTIME_SOUNDFONT` to skip `--soundfont`.

## Cloud training

Training runs on a rented RTX 4090/5090 through [SkyPilot](https://skypilot.co); a small
k3s server on Hetzner is the home base (SkyPilot API server and jobs controller, CPU
jobs) and a Cloudflare R2 bucket holds data and checkpoints. Nothing with a GPU is left
running: each job's machine is removed when it ends.

| Piece | Cost |
| --- | --- |
| Hetzner cx32 (k3s node, 4 vCPU, 8 GB) | about €7/month while it exists |
| R2 bucket (~50 GB: MAESTRO subset, corpora, cache, runs) | about $0.75/month, no egress fees |
| RTX 4090 spot on RunPod/vast.ai | about $0.25–0.45/h, ~20–30 min per 20k-step run |
| One training run | well under $1 |

**Images.** `.github/workflows/images.yml` builds `docker/Dockerfile` in a CPU and a CUDA
variant on every push to `main` and on tags, smoke-tests them (CLI, torch, CUDA build,
FluidSynth, GPU frontend) and pushes `ghcr.io/haydnspass/recordtime:<sha>-{cpu,cuda}`
plus `latest-{cpu,cuda}`. Pull requests build and test without pushing. Images contain
no data, SoundFonts or credentials.

**Bucket layout** (`r2://recordtime/`):

```
maestro/            MAESTRO subset + maestro-train-40h.json (transcribe fetch-maestro)
corpora/<name>/     rendered benchmarks (benchmark build), e.g. train-rendered, val
cache/audio-16k/    16 kHz mono copies of the audio
soundfonts/         SoundFonts for rendering (never in git or the image)
runs/<name>/        config.json, history.jsonl, last.pt, best.pt
```

### What the repo owner creates (once)

| Account | Credential | Where it goes |
| --- | --- | --- |
| Hetzner Cloud project | API token (read & write) | `HCLOUD_TOKEN` env var for Terraform |
| Cloudflare (R2 enabled) | API token, "Workers R2 Storage: Edit" | `CLOUDFLARE_API_TOKEN` env var for Terraform |
| Cloudflare R2 | S3 access key id + secret for the bucket | `r2-credentials` secret on k3s; `~/.cloudflare/` locally |
| RunPod | API key | `runpod-credentials` secret on k3s |
| vast.ai | API key | `vast-credentials` secret on k3s |
| W&B or MLflow (optional) | `WANDB_API_KEY` / `MLFLOW_TRACKING_*` | `--secret` on `sky jobs launch` |

GHCR needs nothing: the workflow pushes with its own `GITHUB_TOKEN`. After the first
push, make the `recordtime` package public in GitHub's package settings (or give RunPod
and vast.ai a pull token) so the GPU hosts can pull it.

### Create the home base

```bash
cd infra/terraform
cp terraform.tfvars.example terraform.tfvars   # SSH key, your IP, Cloudflare account id
export HCLOUD_TOKEN=... CLOUDFLARE_API_TOKEN=...
terraform init && terraform apply              # k3s node + R2 bucket
eval "$(terraform output -raw kubeconfig_command)" && export KUBECONFIG=$PWD/kubeconfig
```

Secrets (values from your shell, never files in the repo):

```bash
kubectl create namespace skypilot
kubectl -n skypilot create secret generic runpod-credentials --from-literal=api_key="$RUNPOD_API_KEY"
kubectl -n skypilot create secret generic vast-credentials --from-literal=api_key="$VAST_API_KEY"
kubectl -n skypilot create secret generic r2-credentials \
  --from-file=r2.credentials=$HOME/.cloudflare/r2.credentials \
  --from-file=accountid=$HOME/.cloudflare/accountid
kubectl -n skypilot create secret generic skypilot-basic-auth \
  --from-literal=auth="$(htpasswd -nb admin "$SKY_PASSWORD")"
```

Then the SkyPilot API server, and point your local `sky` at it:

```bash
helm repo add skypilot https://helm.skypilot.co
helm upgrade --install skypilot skypilot/skypilot-nightly --devel \
  -n skypilot -f infra/k8s/skypilot-values.yaml
uv tool install "skypilot[runpod,vast,kubernetes]"
sky api login -e http://<server_ip>   # basic-auth user admin
```

Fill the bucket once, from the cluster (MAESTRO is downloaded straight from Google
Storage, never uploaded from home): run `transcribe fetch-maestro` and `benchmark build`
as CPU jobs (`sky/render.yaml`) writing into the mounted bucket.

### Launch

```bash
sky jobs launch sky/train.yaml --env RUN=la3 --env SHA=$(git rev-parse HEAD)
sky jobs queue                  # status; sky jobs logs <id> streams the log
sky/sweep.sh                    # lookahead x model size, one GPU per job, in parallel
```

`sky/train.yaml` asks for the cheapest spot RTX 4090 or 5090 on RunPod or vast.ai. When a
spot machine is reclaimed SkyPilot relaunches the job elsewhere and `--resume` continues
from `runs/<name>/last.pt`. Log-mel features are computed on the GPU
(`recordtime.transcribe.features_torch`, identical to the causal NumPy frontend), so the
loader workers only read audio. `--tracker wandb` or `--tracker mlflow` (or
`RECORDTIME_TRACKER`) sends metrics to W&B or MLflow; install with `--extra track`.

**Choosing an instance.** Every progress line reports how the machine is used, e.g.
`data wait 35%, CPU load 98% of 8, GPU 52%, GPU mem 3.1/24 GB`; the same numbers
(`sys/*`) go to `history.jsonl` and the tracker. A high data-wait share with busy CPUs
means the job needs more cores (`cpus:` in `sky/train.yaml`); low GPU use with idle CPUs
means a cheaper GPU or a bigger batch would do. W&B additionally charts the host's CPU,
GPU and memory over time. To use it: `sky jobs launch sky/train.yaml --env
RECORDTIME_TRACKER=wandb --secret WANDB_API_KEY ...` (with `WANDB_API_KEY` in your shell).

### Tear down

```bash
sky jobs cancel -a && sky down -a      # any GPU job and machine still alive
sky status                             # should list nothing
cd infra/terraform && terraform destroy   # k3s node (and the bucket, if empty)
```

R2 refuses to delete a bucket that still holds objects: empty it first
(`rclone purge r2:recordtime`) if you want it gone, or keep the data and destroy only the
server with `terraform destroy -target=hcloud_server.k3s`. Also check the RunPod and
vast.ai consoles once after the first runs.

## Conventions

- Score position: quarter notes from the start of the score ("quarters"); repeats are
  not unfolded.
- Tempo: quarters per minute (QPM) in configs, quarters per second internally.
- Time: seconds.
