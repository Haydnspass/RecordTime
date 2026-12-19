"""A fixed, reproducible benchmark set: simulated and real performances with ground truth.

Layout of a built benchmark::

    <root>/manifest.json
    <root>/<piece>/score.<ext>             # copy of the score
    <root>/<piece>/<case>/performance.mid  # what the follower hears (MIDI input)
    <root>/<piece>/<case>/performance.flac # ... or its rendering (audio input)
    <root>/<piece>/<case>/truth.npz        # trajectory and evaluation times
"""

from __future__ import annotations

import json
import re
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from recordtime.audio import (
    AdditivePiano,
    AdditivePianoConfig,
    AugmentConfig,
    FluidSynthPiano,
    render_notes,
)
from recordtime.audio.render import load_audio
from recordtime.benchmark.asap import AsapPerformance, asap_performances
from recordtime.midi import read_midi_notes, read_midi_pedal
from recordtime.score import load_score
from recordtime.simulate import SimulationConfig, simulate_performance
from recordtime.trajectory import Trajectory

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from numpy.typing import NDArray

    from recordtime.audio.render import Renderer

MANIFEST = "manifest.json"
FORMAT_VERSION = 4
DEFAULT_QPM = 72.0


class CaseKind(StrEnum):
    """What a benchmark case tests."""

    performance = "performance"
    """Simulated run-through: rubato, timing noise, few mistakes."""
    practice = "practice"
    """Simulated practice session: stops, restarts, jumps, slow passages, mistakes."""
    real = "real"
    """Real performance MIDI (ASAP), evaluated at annotated beats; audio is rendered."""
    recorded = "recorded"
    """The same real performances with their recorded audio (MAESTRO); audio only."""


@dataclass(frozen=True)
class Case:
    """One performance to follow. Paths are relative to the benchmark root."""

    id: str
    piece: str
    kind: CaseKind
    score: str
    midi: str
    truth: str
    duration_s: float
    qpm: float
    """Typical tempo of the piece (quarters per minute), known to followers."""
    audio: str | None = None
    group: str = ""
    """Which set the piece belongs to, e.g. ``val``, ``test`` or ``own``."""
    meta: dict[str, object] = field(default_factory=dict)

    def load_truth(self, root: Path) -> tuple[Trajectory, NDArray[np.float64]]:
        """Ground-truth trajectory and the times to evaluate at."""
        with np.load(root / self.truth) as data:
            traj = Trajectory.from_arrays(
                data["trajectory_time"], data["trajectory_position"], data["trajectory_segment"]
            )
            return traj, data["eval_times"]


@dataclass(frozen=True)
class Benchmark:
    """A built benchmark: its root directory and cases."""

    root: Path
    cases: tuple[Case, ...]
    meta: dict[str, object] = field(default_factory=dict)

    @classmethod
    def load(cls, root: Path) -> Benchmark:
        """Read ``manifest.json`` under ``root``."""
        data = json.loads((root / MANIFEST).read_text())
        if data.get("format_version") != FORMAT_VERSION:
            msg = f"unsupported benchmark format {data.get('format_version')!r}"
            raise ValueError(msg)
        cases = tuple(_case_from_json(c) for c in data["cases"])
        return cls(root, cases, data.get("meta", {}))

    def save(self) -> Path:
        """Write ``manifest.json``."""
        path = self.root / MANIFEST
        data = {
            "format_version": FORMAT_VERSION,
            "meta": self.meta,
            "cases": [asdict(c) for c in self.cases],
        }
        path.write_text(json.dumps(data, indent=1))
        return path


def _case_from_json(data: dict[str, Any]) -> Case:
    fields = dict(data)
    fields["kind"] = CaseKind(fields["kind"])
    return Case(**fields)


@dataclass(frozen=True)
class PieceSpec:
    """A score to simulate performances of."""

    name: str
    score: Path
    qpm: float | None = None
    """Base tempo for simulation; ``None``: from real performances, else the default."""

    @classmethod
    def parse(cls, spec: str) -> PieceSpec:
        """Parse ``[name=]path[@qpm]``, e.g. ``nocturne=scores/op48.mxl@50``."""
        name, _, rest = spec.rpartition("=") if "=" in spec else ("", "", spec)
        path, _, qpm = rest.partition("@")
        score = Path(path)
        return cls(name or slug(score.stem), score, float(qpm) if qpm else None)


def slug(text: str) -> str:
    """File-name friendly lower-case id."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _eval_times_simulated(notes: NDArray[np.void], traj: Trajectory) -> NDArray[np.float64]:
    """Onsets of performed score notes while playing (unique, ascending)."""
    onsets = np.unique(notes["onset"][notes["score_index"] >= 0])
    return onsets[~np.isnan(traj.position_at(onsets))]


NOTE_BEAT_TOLERANCE_S = 0.03


def _beats_with_notes(beat_times: NDArray[np.float64], midi: Path) -> NDArray[np.float64]:
    """Beats at which a performed note starts (within :data:`NOTE_BEAT_TOLERANCE_S`).

    At other beats (held notes, rests) a follower that updates on notes cannot know the
    position yet, so these are left out, as in the note-onset evaluation of simulated
    performances.
    """
    onsets = np.sort(read_midi_notes(midi)[:, 0])
    if not len(onsets):
        return beat_times[:0]
    i = np.searchsorted(onsets, beat_times)
    after = onsets[np.minimum(i, len(onsets) - 1)]
    before = onsets[np.maximum(i - 1, 0)]
    gap = np.minimum(np.abs(after - beat_times), np.abs(before - beat_times))
    return beat_times[gap <= NOTE_BEAT_TOLERANCE_S]


def _save_truth(path: Path, traj: Trajectory, eval_times: NDArray[np.float64]) -> None:
    arrays = traj.to_arrays()
    np.savez_compressed(
        path,
        trajectory_time=arrays["time"],
        trajectory_position=arrays["position"],
        trajectory_segment=arrays["segment"],
        eval_times=eval_times,
    )


def _copy_recording(src: Path, dest: Path, sample_rate: int) -> float:
    """Store a recording as mono FLAC at ``sample_rate``; returns its duration."""
    import soundfile as sf  # noqa: PLC0415
    from scipy.signal import resample_poly  # noqa: PLC0415

    audio, rate = load_audio(src)
    if rate != sample_rate:
        g = np.gcd(rate, sample_rate)
        audio = resample_poly(audio, sample_rate // g, rate // g).astype(np.float32)
    peak = float(np.max(np.abs(audio), initial=0.0))
    if peak > 1.0:
        audio /= peak
    sf.write(dest, audio, sample_rate)
    return len(audio) / sample_rate


@dataclass(frozen=True)
class RendererFactory:
    """Renderer per case: cycle through SoundFonts, or a random additive timbre.

    A plain class rather than a closure so it can be sent to worker processes.
    """

    soundfonts: tuple[Path, ...] = ()

    def __call__(self, i: int, rng: np.random.Generator) -> Renderer:
        """The renderer for the ``i``-th case."""
        if self.soundfonts:
            return FluidSynthPiano(self.soundfonts[i % len(self.soundfonts)])
        return AdditivePiano(AdditivePianoConfig.sample(rng), seed=int(rng.integers(2**31)))


def make_renderer_factory(soundfonts: Sequence[Path] = ()) -> RendererFactory:
    """Renderer per case: cycle through SoundFonts, or a random additive timbre."""
    return RendererFactory(tuple(soundfonts))


@dataclass(frozen=True)
class _AudioJob:
    """Audio to make for one case: render its MIDI, or copy a recording."""

    index: int
    case_dir: Path
    sample_rate: int
    rng: np.random.Generator
    renderer: Callable[[int, np.random.Generator], Renderer] | None = None
    recording: Path | None = None


def _make_audio(job: _AudioJob) -> tuple[float, str | None]:
    """Write ``performance.flac`` for a case; returns its duration and renderer name."""
    dest = job.case_dir / "performance.flac"
    if job.recording is not None:
        return _copy_recording(job.recording, dest, job.sample_rate), None
    assert job.renderer is not None
    midi = job.case_dir / "performance.mid"
    rendered = render_notes(
        read_midi_notes(midi),
        job.renderer(job.index, job.rng),
        sample_rate=job.sample_rate,
        pedal=read_midi_pedal(midi),
        augment=AugmentConfig(),
        rng=job.rng,
    )
    rendered.save(dest)
    return rendered.duration, str(rendered.info["renderer"])


class _Builder:
    def __init__(
        self,
        root: Path,
        *,
        renderer: Callable[[int, np.random.Generator], Renderer] | None,
        sample_rate: int,
        log: Callable[[str], None],
        groups: Mapping[str, str],
    ) -> None:
        self.root = root
        self.groups = groups
        self.renderer = renderer
        self.sample_rate = sample_rate
        self.log = log
        self.cases: list[Case] = []
        self.scores: dict[str, str] = {}
        self.jobs: list[_AudioJob] = []

    def copy_score(self, piece: str, score: Path) -> str:
        if piece not in self.scores:
            dest = self.root / piece / f"score{score.suffix}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(score, dest)
            self.scores[piece] = dest.relative_to(self.root).as_posix()
        return self.scores[piece]

    def add(
        self,
        *,
        piece: str,
        case_id: str,
        kind: CaseKind,
        write_midi: Callable[[Path], object],
        traj: Trajectory,
        eval_times: NDArray[np.float64],
        rng: np.random.Generator,
        qpm: float,
        meta: dict[str, object],
        recording: Path | None = None,
    ) -> None:
        case_dir = self.root / piece / case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        midi = case_dir / "performance.mid"
        write_midi(midi)
        _save_truth(case_dir / "truth.npz", traj, eval_times)
        duration = float(traj.segments[-1].end_time)
        rel = f"{piece}/{case_id}"
        audio = None
        if recording is not None or self.renderer is not None:
            audio = f"{rel}/performance.flac"
            self.jobs.append(
                _AudioJob(
                    index=len(self.cases),
                    case_dir=case_dir,
                    sample_rate=self.sample_rate,
                    rng=rng,
                    renderer=None if recording is not None else self.renderer,
                    recording=recording,
                )
            )
        self.cases.append(
            Case(
                id=f"{piece}/{case_id}",
                piece=piece,
                kind=kind,
                score=self.scores[piece],
                midi=f"{rel}/performance.mid",
                truth=f"{rel}/truth.npz",
                duration_s=duration,
                qpm=qpm,
                audio=audio,
                group=self.groups.get(piece, ""),
                meta=meta,
            )
        )
        self.log(f"{piece}/{case_id}: {kind}, {duration:.0f} s planned")

    def make_audio(self, jobs: int) -> None:
        """Render or copy the audio of every case, in ``jobs`` worker processes."""
        if not self.jobs:
            return
        self.log(f"making audio for {len(self.jobs)} cases with {jobs} worker(s)")
        start = time.monotonic()
        if jobs <= 1:
            results = map(_make_audio, self.jobs)
        else:
            pool = ProcessPoolExecutor(jobs)
            results = pool.map(_make_audio, self.jobs)
        try:
            for n, (job, (seconds, renderer)) in enumerate(zip(self.jobs, results, strict=True)):
                case = self.cases[job.index]
                meta = case.meta if renderer is None else {**case.meta, "renderer": renderer}
                duration = max(case.duration_s, seconds)
                self.cases[job.index] = replace(case, duration_s=duration, meta=meta)
                elapsed = time.monotonic() - start
                eta = elapsed / (n + 1) * (len(self.jobs) - n - 1)
                self.log(
                    f"[{n + 1}/{len(self.jobs)}] audio {case.id}: {seconds:.0f} s "
                    f"(elapsed {elapsed / 60:.1f} min, ETA {eta / 60:.1f} min)"
                )
        finally:
            if jobs > 1:
                pool.shutdown(cancel_futures=True)
        self.jobs.clear()


_Annotated = tuple[AsapPerformance, "NDArray[np.float64]", "NDArray[np.float64]"]


def _usable_performances(
    asap_root: Path, folder: str, max_n: int | None, log: Callable[[str], None]
) -> list[_Annotated]:
    """Performances of an ASAP piece with beats paired to the score; recorded first."""
    perfs = asap_performances(asap_root, folder)
    try:
        load_score(perfs[0].score_midi_file)
    except Exception as exc:  # a score partitura cannot read
        log(f"skipping {folder}: score does not load ({exc})")
        return []
    annotated: list[_Annotated] = []
    for perf in perfs:
        try:
            annotated.append((perf, *perf.beats()))
        except ValueError as exc:  # beats that cannot be paired with the score
            log(f"skipping {folder}/{perf.name}: {exc}")
    if not annotated:
        log(f"skipping {folder}: no usable performance")
    annotated.sort(key=lambda a: a[0].maestro_audio is None)
    return annotated[:max_n] if max_n is not None else annotated


def build_benchmark(
    root: Path,
    pieces: Sequence[PieceSpec] = (),
    *,
    asap_root: Path | None = None,
    asap_pieces: Sequence[str] = (),
    maestro_root: Path | None = None,
    groups: Mapping[str, str] | None = None,
    max_real_per_piece: int | None = None,
    simulate_asap: bool = False,
    n_performance: int = 4,
    n_practice: int = 4,
    renderer: Callable[[int, np.random.Generator], Renderer] | None = None,
    sample_rate: int = 22_050,
    seed: int = 0,
    jobs: int = 1,
    log: Callable[[str], None] = lambda _: None,
) -> Benchmark:
    """Build a benchmark under ``root`` (must not contain one already).

    Args:
        root: Output directory.
        pieces: Scores to simulate ``n_performance`` run-throughs and ``n_practice``
            practice sessions of.
        asap_root: Local copy of the ASAP dataset (with ``metadata.csv``).
        asap_pieces: ASAP folders (e.g. ``Chopin/Ballades/1``) whose real performances
            to include. A simulated piece with the same score name (the folder as a slug,
            e.g. ``chopin-ballades-1``) gets its simulation tempo from them.
        maestro_root: Local MAESTRO v3 folder. Real performances whose recording is
            there are added again as ``recorded`` cases, with that audio.
        groups: Group label per piece (name or ASAP folder), e.g. its split; results
            are summarized per group.
        max_real_per_piece: Keep at most this many real performances per ASAP piece,
            preferring those with a recording.
        simulate_asap: Also simulate run-throughs and practice on the ASAP scores.
        n_performance: Simulated run-throughs per piece.
        n_practice: Simulated practice sessions per piece.
        renderer: Makes the renderer for each case (see :func:`make_renderer_factory`);
            ``None`` writes MIDI only.
        sample_rate: Audio sample rate.
        seed: Seed for everything random; the same arguments give the same benchmark.
        jobs: Worker processes for making audio; the result does not depend on it.
        log: Progress callback.
    """
    if (root / MANIFEST).exists():
        msg = f"{root} already contains a benchmark"
        raise FileExistsError(msg)
    if asap_pieces and asap_root is None:
        msg = "asap_pieces needs asap_root"
        raise ValueError(msg)
    groups = {slug(k): v for k, v in (groups or {}).items()}
    builder = _Builder(root, renderer=renderer, sample_rate=sample_rate, log=log, groups=groups)
    rng = np.random.default_rng(seed)
    real_qpm: dict[str, float] = {}
    simulate = list(pieces)

    for folder in asap_pieces:
        assert asap_root is not None
        piece = slug(folder)
        annotated = _usable_performances(asap_root, folder, max_real_per_piece, log)
        if not annotated:
            continue
        # ASAP's score MIDI, not its MusicXML: it is what the beat annotations refer to,
        # with repeats written out and the same quarter positions (pickups included)
        score_file = annotated[0][0].score_midi_file
        builder.copy_score(piece, score_file)
        if simulate_asap and piece not in {spec.name for spec in simulate}:
            simulate.append(PieceSpec(piece, score_file))
        tempi = [60 * (q[-1] - q[0]) / (t[-1] - t[0]) for _, t, q in annotated]
        real_qpm[piece] = float(np.median(tempi))
        for (perf, times, _), case_rng in zip(annotated, rng.spawn(len(annotated)), strict=True):
            builder.add(
                piece=piece,
                case_id=f"real-{slug(perf.name)}",
                kind=CaseKind.real,
                write_midi=lambda p, src=perf.performance_file: shutil.copyfile(src, p),
                traj=perf.trajectory(),
                eval_times=_beats_with_notes(times, perf.performance_file),
                rng=case_rng,
                qpm=real_qpm[piece],
                meta={"source": "asap", "performance": perf.name, "beats": len(times)},
            )
            recording = (
                maestro_root / perf.maestro_audio
                if maestro_root is not None and perf.maestro_audio
                else None
            )
            if recording is not None and recording.is_file():
                builder.add(
                    piece=piece,
                    case_id=f"recorded-{slug(perf.name)}",
                    kind=CaseKind.recorded,
                    write_midi=lambda p, src=perf.performance_file: shutil.copyfile(src, p),
                    traj=perf.trajectory(),
                    eval_times=_beats_with_notes(times, perf.performance_file),
                    rng=case_rng,
                    qpm=real_qpm[piece],
                    meta={"source": "maestro", "performance": perf.name},
                    recording=recording,
                )

    for spec in simulate:
        # a piece that is also an ASAP piece is simulated on the score followers get
        source = (
            builder.root / builder.scores[spec.name] if spec.name in builder.scores else spec.score
        )
        score = load_score(source)
        builder.copy_score(spec.name, source)
        qpm = spec.qpm or real_qpm.get(spec.name, DEFAULT_QPM)
        configs = [(CaseKind.performance, SimulationConfig.performance(qpm))] * n_performance
        configs += [(CaseKind.practice, SimulationConfig.practice(qpm))] * n_practice
        counts = dict.fromkeys(CaseKind, 0)
        for (kind, config), case_rng in zip(configs, rng.spawn(len(configs)), strict=True):
            perf = simulate_performance(score, config, case_rng)
            builder.add(
                piece=spec.name,
                case_id=f"{kind}-{counts[kind]:02d}",
                kind=kind,
                write_midi=perf.to_midi,
                traj=perf.trajectory,
                eval_times=_eval_times_simulated(perf.notes, perf.trajectory),
                rng=case_rng,
                qpm=qpm,
                meta={"base_qpm": perf.base_qpm, "passages": len(perf.passages)},
            )
            counts[kind] += 1

    builder.make_audio(jobs)
    bench = Benchmark(
        root,
        tuple(builder.cases),
        {
            "seed": seed,
            "sample_rate": sample_rate,
            "audio": renderer is not None,
            "pieces": [{"name": p.name, "score": str(p.score), "qpm": p.qpm} for p in pieces],
            "asap_pieces": list(asap_pieces),
            "maestro": maestro_root is not None,
            "groups": dict(sorted(groups.items())),
        },
    )
    bench.save()
    return bench
