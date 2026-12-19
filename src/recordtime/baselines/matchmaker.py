"""Reference score followers from `Matchmaker <https://pymatchmaker.readthedocs.io>`_.

Install with the ``baselines`` extra (``uv sync --extra baselines``); needs Python < 3.14.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray


def _beats_to_quarters(score_file: Path) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Monotone (beat, quarter) support points from the score's notes."""
    from recordtime._compat import import_partitura  # noqa: PLC0415

    pt = import_partitura()

    notes = pt.load_score(str(score_file)).note_array()
    beats, idx = np.unique(notes["onset_beat"], return_index=True)
    return beats.astype(np.float64), notes["onset_quarter"][idx].astype(np.float64)


def run_matchmaker(
    score_file: Path,
    performance_file: Path,
    *,
    input_type: str = "midi",
    method: str | None = None,
    soundfont: Path | None = None,
    qpm: float | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Run a Matchmaker follower offline over a performance file.

    The follower still processes the input causally, frame by frame; it is just fed from
    a file instead of a live device.

    Args:
        score_file: Score readable by partitura (MusicXML, MIDI, ...).
        performance_file: Performance MIDI (``input_type="midi"``) or audio file.
        input_type: ``"midi"`` or ``"audio"``.
        method: Matchmaker method name (e.g. ``"arzt"``, ``"dixon"``, ``"pthmm"``);
            defaults to Matchmaker's default for the input type.
        soundfont: SoundFont that audio followers synthesize the score with; defaults to
            ``$RECORDTIME_SOUNDFONT``. Unused for MIDI.
        qpm: Expected tempo (quarters per minute). Audio followers align against the
            score synthesized at this tempo; defaults to the score's tempo marking.

    Returns:
        ``(report_times, report_positions)``: the alignment path as performance time in
        seconds and score position in quarters, ready for
        :func:`recordtime.evaluation.evaluate_follower`.
    """
    from recordtime._compat import import_partitura, partitura_fluidsynth  # noqa: PLC0415

    import_partitura()  # before matchmaker imports it, to avoid partitura's downloads
    from matchmaker import Matchmaker  # noqa: PLC0415  (optional dependency)

    support_beats, support_quarters = _beats_to_quarters(score_file)
    tempo = None
    if qpm is not None:  # Matchmaker's tempo is in score beats per minute
        tempo = qpm * support_beats[-1] / max(support_quarters[-1], 1e-9)
    synth: contextlib.AbstractContextManager[None] = contextlib.nullcontext()
    if input_type == "audio":
        from recordtime.audio.fluid import default_soundfont  # noqa: PLC0415

        soundfont = soundfont or default_soundfont()
        if soundfont is None:
            msg = "audio followers need a SoundFont: pass one or set $RECORDTIME_SOUNDFONT"
            raise ValueError(msg)
        synth = partitura_fluidsynth(soundfont)
    with synth:
        mm = Matchmaker(
            score_file=score_file,
            performance_file=performance_file,
            input_type=input_type,
            method=method,  # ty: ignore[invalid-argument-type]  (upstream hint misses None)
            unfold_score=False,
            tempo=tempo,
        )
        positions = mm.run(verbose=False)
        while True:
            try:
                next(positions)
            except StopIteration as stop:
                path = np.asarray(stop.value, dtype=np.float64)
                break

    if path.size == 0:
        msg = f"Matchmaker {input_type}/{method} returned an empty alignment path"
        raise RuntimeError(msg)
    # Documented as (2, T), but some followers return (T, 2) rows.
    if path.ndim == 2 and path.shape[0] != 2 and path.shape[1] == 2:
        path = path.T
    times, beats = path[0], path[1]
    quarters = np.interp(beats, support_beats, support_quarters)
    order = np.argsort(times, kind="stable")
    return times[order], quarters[order]
