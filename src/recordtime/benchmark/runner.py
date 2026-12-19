"""Run score followers over a benchmark and summarize the results."""

from __future__ import annotations

import contextlib
import io
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

import numpy as np

from recordtime.benchmark.dataset import Benchmark, Case, CaseKind
from recordtime.evaluation import evaluate_follower, latest_report
from recordtime.repeats import context_signatures
from recordtime.score import load_score

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence
    from pathlib import Path

    from numpy.typing import NDArray


class RunFn(Protocol):
    """Run a follower offline on a performance file."""

    def __call__(
        self, score: Path, performance: Path, /, *, qpm: float | None, soundfont: Path | None
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return ``(report_times, report_positions)``.

        ``qpm`` is the expected tempo; ``soundfont`` the piano to synthesize the score with,
        for followers that need score audio.
        """
        ...


InputType = Literal["midi", "audio"]
Row = dict[str, Any]
"""One result: case and follower identity, metrics, run time, or an ``error``."""
DEFAULT_GRACE_S = 0.01
"""Reaction allowance: reports are read this long after each note onset or beat."""
DEFAULT_FOLLOWERS = (
    "sequential",
    "mm-midi-pthmm",
    "mm-midi-arzt",
    "mm-midi-dixon",
    "mm-audio-arzt",
)
"""Matchmaker's audio ``dixon`` is left out: it returns an empty path (pymatchmaker 0.x)."""


@dataclass(frozen=True)
class Follower:
    """A score follower that can be run offline on a performance file."""

    name: str
    input: InputType
    run: RunFn


def get_follower(name: str) -> Follower:
    """Look up a follower by name.

    ``sequential`` is the naive floor; ``mm-<midi|audio>-<method>`` is any Matchmaker
    method (needs the ``baselines`` extra).
    """
    if name == "sequential":
        from recordtime.baselines.naive import run_sequential  # noqa: PLC0415

        return Follower(name, "midi", run_sequential)
    parts = name.split("-", 2)
    if len(parts) == 3 and parts[0] == "mm" and parts[1] in {"midi", "audio"}:
        input_type: InputType = "midi" if parts[1] == "midi" else "audio"
        method = parts[2]

        def run(
            score: Path, perf: Path, *, qpm: float | None, soundfont: Path | None
        ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
            from recordtime.baselines.matchmaker import run_matchmaker  # noqa: PLC0415

            return run_matchmaker(
                score, perf, input_type=input_type, method=method, qpm=qpm, soundfont=soundfont
            )

        return Follower(name, input_type, run)
    msg = f"unknown follower {name!r} (use 'sequential' or 'mm-<midi|audio>-<method>')"
    raise ValueError(msg)


def run_case(
    root: Path,
    case: Case,
    follower_name: str,
    *,
    grace_s: float = DEFAULT_GRACE_S,
    score_soundfont: Path | None = None,
) -> Row:
    """Run one follower on one case; failures are recorded, not raised."""
    follower = get_follower(follower_name)
    row: Row = {
        "case": case.id,
        "piece": case.piece,
        "kind": str(case.kind),
        "group": case.group,
        "follower": follower.name,
        "input": follower.input,
        "duration_s": case.duration_s,
    }
    perf = case.midi if follower.input == "midi" else case.audio
    if perf is None:
        return {**row, "error": "no audio in this benchmark"}
    truth, eval_times = case.load_truth(root)
    start = time.perf_counter()
    try:
        with (
            contextlib.redirect_stdout(io.StringIO()),
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("ignore")
            times, positions = follower.run(
                root / case.score, root / perf, qpm=case.qpm, soundfont=score_soundfont
            )
    except Exception as exc:  # a broken follower must not stop the run
        return {**row, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
    runtime = time.perf_counter() - start
    report = evaluate_follower(truth, times, positions, eval_times=eval_times, grace_s=grace_s)
    confused = _repeat_confusions(
        root / case.score,
        truth.position_at(eval_times),
        latest_report(times, positions, eval_times + grace_s),
    )
    recovered = report.recovery_s[np.isfinite(report.recovery_s)]
    return {
        **row,
        **report.summary(),
        "runtime_s": runtime,
        "realtime_factor": runtime / max(case.duration_s, 1e-9),
        "repeat_confusion": confused,
        "n_restarts": len(report.recovery_s),
        "n_recovered": len(recovered),
        "error": None,
    }


REPEAT_CONFUSION_MIN_Q = 1.0


def _repeat_confusions(
    score_file: Path, true_q: NDArray[np.float64], reported_q: NDArray[np.float64]
) -> float:
    """Share of evaluation instants where the follower sits in a look-alike passage.

    Counts instants at least :data:`REPEAT_CONFUSION_MIN_Q` quarters off where the
    reported and true events sound the same given 4 events of context.
    """
    ok = ~np.isnan(true_q) & ~np.isnan(reported_q)
    if not ok.any():
        return float("nan")
    score = load_score(score_file)
    sig = context_signatures(score, context=4)
    pos = score.event_positions

    def event_at(q: NDArray[np.float64]) -> NDArray[np.intp]:
        return np.clip(np.searchsorted(pos, q + 1e-6, side="right") - 1, 0, len(pos) - 1)

    t, r = true_q[ok], reported_q[ok]
    far = np.abs(t - r) >= REPEAT_CONFUSION_MIN_Q
    same = sig[event_at(t)] == sig[event_at(r)]
    return float(np.mean(far & same))


def run_benchmark(
    bench: Benchmark,
    followers: Sequence[str] = DEFAULT_FOLLOWERS,
    *,
    kinds: Iterable[CaseKind] | None = None,
    jobs: int = 1,
    grace_s: float = DEFAULT_GRACE_S,
    score_soundfont: Path | None = None,
    log: Callable[[str], None] = lambda _: None,
) -> list[Row]:
    """Run every follower on every case (of the given kinds); one result row each.

    ``grace_s`` is the reaction allowance (see :func:`~recordtime.evaluation.error_seconds`).
    ``score_soundfont`` is the piano audio followers synthesize the score with; use one
    that did not render the benchmark audio. MIDI followers skip ``recorded`` cases,
    whose MIDI is the same as that of the ``real`` cases.
    """
    for name in followers:
        get_follower(name)  # fail early on typos
    wanted = set(kinds) if kinds is not None else set(CaseKind)
    inputs = {name: get_follower(name).input for name in followers}
    tasks = [
        (c, f)
        for c in bench.cases
        if c.kind in wanted
        for f in followers
        if not (c.kind is CaseKind.recorded and inputs[f] == "midi")
    ]
    rows: list[Row] = []

    def done(row: Row) -> None:
        rows.append(row)
        status = row["error"] or f"within 100 ms {row['within_100ms']:.2f}"
        log(f"[{len(rows)}/{len(tasks)}] {row['follower']:<16} {row['case']}: {status}")

    if jobs <= 1:
        for case, name in tasks:
            done(run_case(bench.root, case, name, grace_s=grace_s, score_soundfont=score_soundfont))
    else:
        with ProcessPoolExecutor(jobs) as pool:
            futures = [
                pool.submit(
                    run_case, bench.root, c, f, grace_s=grace_s, score_soundfont=score_soundfont
                )
                for c, f in tasks
            ]
            for fut in futures:
                done(fut.result())
    return rows


def summarize(rows: Sequence[Row]) -> list[Row]:
    """One row per (follower, piece group, case kind): pooled accuracy, recovery, speed."""
    groups: dict[tuple[str, str, str], list[Row]] = {}
    for row in rows:
        key = (str(row["follower"]), str(row.get("group", "")), str(row["kind"]))
        groups.setdefault(key, []).append(row)
    out = []
    for (follower, piece_group, kind), group in sorted(groups.items()):
        ok = [r for r in group if r["error"] is None]
        n_eval = np.array([float(r["n_eval"]) for r in ok])

        def pooled(key: str, ok: list = ok, n_eval: NDArray = n_eval) -> float:
            vals = np.array([float(r[key]) for r in ok])
            return float(np.sum(vals * n_eval) / np.sum(n_eval)) if np.sum(n_eval) else np.nan

        restarts = sum(int(r["n_restarts"]) for r in ok)
        recovered = sum(int(r["n_recovered"]) for r in ok)
        recov = [float(r["median_recovery_s"]) for r in ok]
        out.append(
            {
                "follower": follower,
                "group": piece_group,
                "kind": kind,
                "cases": len(group),
                "failed": len(group) - len(ok),
                "within_50ms": pooled("within_50ms"),
                "within_100ms": pooled("within_100ms"),
                "within_300ms": pooled("within_300ms"),
                "repeat_confusion": pooled("repeat_confusion"),
                "median_error_ms": float(np.median([r["median_error_ms"] for r in ok]))
                if ok
                else np.nan,
                "recovered": f"{recovered}/{restarts}" if restarts else "-",
                "median_recovery_s": float(np.nanmedian(recov))
                if restarts and recovered
                else np.nan,
                "realtime_factor": float(np.median([r["realtime_factor"] for r in ok]))
                if ok
                else np.nan,
            }
        )
    return out


def markdown_table(summary: Sequence[Row]) -> str:
    """Render :func:`summarize` output as a Markdown table."""
    headers = [
        ("follower", "Follower"),
        ("group", "Pieces"),
        ("kind", "Cases"),
        ("within_50ms", "≤50 ms"),
        ("within_100ms", "≤100 ms"),
        ("within_300ms", "≤300 ms"),
        ("median_error_ms", "Median error"),
        ("repeat_confusion", "In a look-alike"),
        ("recovered", "Recovered restarts"),
        ("median_recovery_s", "Recovery time"),
        ("realtime_factor", "Run time / audio"),
    ]

    formats = {
        "within_50ms": "{:.0%}",
        "within_100ms": "{:.0%}",
        "within_300ms": "{:.0%}",
        "repeat_confusion": "{:.1%}",
        "median_error_ms": "{:.0f} ms",
        "median_recovery_s": "{:.1f} s",
        "realtime_factor": "{:.3f}",
    }

    def fmt(key: str, row: Row) -> str:
        v = row[key]
        if key == "kind":
            failed = f", {row['failed']} failed" if row["failed"] else ""
            return f"{v} ({row['cases']}{failed})"
        if isinstance(v, float):
            if np.isnan(v):
                return "-"
            return "never" if np.isinf(v) else formats[key].format(v)
        return str(v)

    lines = [
        "| " + " | ".join(h for _, h in headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines += ["| " + " | ".join(fmt(k, row) for k, _ in headers) + " |" for row in summary]
    return "\n".join(lines)
