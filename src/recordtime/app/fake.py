"""A fake follower for building the UI before the real one is wired in.

It "plays" a made-up demo piece beat by beat, with gentle rubato, a cut and the
orchestra resting and re-entering, so every part of the UI gets exercised.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from recordtime.app.protocol import NextEvent, Piece, Position

if TYPE_CHECKING:
    from collections.abc import Iterator


@dataclass(frozen=True)
class DemoBar:
    """One bar of the demo piece."""

    number: str
    beats: int
    rehearsal: str | None = None
    section: str | None = None
    marked_qpm: float | None = None
    orchestra: bool = True
    cut: bool = False
    """Left out by the accompaniment recording."""


@dataclass(frozen=True)
class DemoPiece:
    """A made-up piece: bars with rehearsal marks, tempo words, a cut and rests."""

    id: str
    title: str
    composer: str
    bars: tuple[DemoBar, ...] = field(repr=False)

    def as_piece(self) -> Piece:
        """Library entry for the UI."""
        return Piece(
            id=self.id,
            title=self.title,
            composer=self.composer,
            kind="concerto",
            bars=len(self.bars),
            has_score=True,
            accompaniment="ready",
            detail="Demo data from the fake follower",
        )


def demo_piece() -> DemoPiece:
    """The demo: 48 bars in 3/4, rehearsal marks every 8 bars, one cut, one solo."""
    bars = []
    for n in range(1, 49):
        rehearsal = str(20 + (n - 1) // 8) if (n - 1) % 8 == 0 else None
        section = {1: "Adagio", 17: "Più mosso", 33: "Meno mosso"}.get(n)
        marked = {1: 54.0, 17: 72.0, 33: 58.0}.get(n)
        bars.append(
            DemoBar(
                number=str(n),
                beats=3,
                rehearsal=rehearsal,
                section=section,
                marked_qpm=marked,
                orchestra=not 9 <= n <= 14,
                cut=37 <= n <= 40,
            )
        )
    return DemoPiece("demo", "Demo concerto, slow movement", "RecordTime", tuple(bars))


def library() -> list[Piece]:
    """What the fake backend's library shows: the demo plus placeholder entries."""
    return [
        demo_piece().as_piece(),
        Piece(
            id="placeholder-solo",
            title="A solo piece (placeholder)",
            composer="—",
            kind="solo",
            bars=120,
            has_score=True,
            accompaniment="not_needed",
            detail="Piano solo: score follow only",
        ),
        Piece(
            id="placeholder-missing",
            title="A piece without a score yet (placeholder)",
            composer="—",
            kind="solo",
            bars=0,
            has_score=False,
            accompaniment="not_needed",
            detail="Import a MusicXML score",
        ),
    ]


class FakeFollower:
    """Yields one :class:`Position` per beat, timed like a real player.

    Args:
        piece: What to play.
        start_bar: Index of the bar to start from (a restart point).
        rubato: Relative tempo swing (0.06 = ±6 %).
    """

    def __init__(self, piece: DemoPiece, *, start_bar: int = 0, rubato: float = 0.06) -> None:
        self.piece = piece
        self.start_bar = start_bar
        self.rubato = rubato

    def _marked(self, index: int) -> tuple[float, str | None]:
        qpm, section = 60.0, None
        for bar in self.piece.bars[: index + 1]:
            if bar.marked_qpm is not None:
                qpm, section = bar.marked_qpm, bar.section
        return qpm, section

    def _rehearsal(self, index: int) -> tuple[str | None, int]:
        for back in range(index, -1, -1):
            if (mark := self.piece.bars[back].rehearsal) is not None:
                return mark, index - back
        return None, index

    def _next_event(self, index: int, horizon: int = 8) -> NextEvent | None:
        bars = self.piece.bars
        here = bars[index]
        for ahead in range(1, horizon + 1):
            j = index + ahead
            if j >= len(bars):
                return None
            bar = bars[j]
            if bar.cut and not here.cut:
                after = next((k for k in range(j, len(bars)) if not bars[k].cut), None)
                if after is None:
                    return None
                mark, offset = self._rehearsal(after)
                target = (
                    f"rehearsal {mark}" if mark and offset == 0 else f"bar {bars[after].number}"
                )
                return NextEvent(
                    kind="cut", bar=bar.number, in_bars=ahead, text=f"Cut: jump to {target}"
                )
            if bar.orchestra != bars[j - 1].orchestra:
                kind = "orchestra_enters" if bar.orchestra else "orchestra_rests"
                text = "Orchestra comes in" if bar.orchestra else "Orchestra stops: solo"
                return NextEvent(kind=kind, bar=bar.number, in_bars=ahead, text=text)
            if bar.section is not None:
                return NextEvent(kind="section", bar=bar.number, in_bars=ahead, text=bar.section)
        return None

    def positions(self) -> Iterator[tuple[float, Position]]:
        """``(seconds to wait before sending, message)`` pairs, ending after the last bar."""
        t = 0.0
        beat_count = 0
        pause = 0.0  # time since the previous beat
        bars = self.piece.bars
        index = self.start_bar
        while index < len(bars):
            bar = bars[index]
            if bar.cut:  # the player follows the recording's cut
                index += 1
                continue
            marked, section = self._marked(index)
            mark, after = self._rehearsal(index)
            for beat in range(1, bar.beats + 1):
                qpm = marked * (1 + self.rubato * math.sin(beat_count / 7.0))
                wait = 60.0 / qpm
                confidence = 0.55 if beat_count < 3 else 0.9 + 0.08 * math.sin(beat_count / 5.0)
                yield (
                    pause,
                    Position(
                        t=round(t, 3),
                        state="listening" if beat_count < 3 else "following",
                        bar=bar.number,
                        beat=beat,
                        beats_per_bar=bar.beats,
                        rehearsal=mark,
                        bars_after_rehearsal=after,
                        section=section,
                        qpm=round(qpm, 1),
                        confidence=round(confidence, 2),
                        orchestra_playing=bar.orchestra and beat_count >= 3,
                        next_event=self._next_event(index),
                    ),
                )
                pause = wait
                t += wait
                beat_count += 1
            index += 1
