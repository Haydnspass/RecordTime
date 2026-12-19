"""Messages between the backend and the UI.

Every message is a JSON object with a ``type`` field. The UI mirrors these types in
``app/Sources/RecordTime/Protocol.swift``; ``tests/test_app.py`` checks that both sides
list the same fields, so change them together.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Literal

PROTOCOL_VERSION = 1

FollowState = Literal["stopped", "listening", "following", "lost"]
EventKind = Literal["cut", "orchestra_enters", "orchestra_rests", "section"]
AccompanimentStatus = Literal["not_needed", "missing", "aligning", "review", "ready"]
ACTIONS: tuple[str, ...] = (
    "start_stop",
    "bookmark",
    "previous_bookmark",
    "next_bookmark",
    *(f"goto_bookmark_{n}" for n in range(1, 10)),
)
"""What a key can do in the playing view."""


@dataclass(frozen=True, kw_only=True)
class NextEvent:
    """Something coming up that the player should know about."""

    kind: EventKind
    bar: str
    """Printed number of the bar where it happens."""
    in_bars: int
    """How many bars from the current one."""
    text: str
    """Short description for the UI, e.g. 'Cut: jump to rehearsal 28'."""


@dataclass(frozen=True, kw_only=True)
class Position:
    """Where the player is, sent on every beat (and on state changes)."""

    type: Literal["position"] = "position"
    t: float
    """Seconds since the session started."""
    state: FollowState
    bar: str
    """Printed bar number, as in the player's edition."""
    beat: int
    """Beat within the bar, from 1."""
    beats_per_bar: int
    rehearsal: str | None
    """Last rehearsal mark at or before this bar."""
    bars_after_rehearsal: int
    section: str | None
    """Tempo word in force, e.g. 'Meno mosso'."""
    qpm: float
    """Current tempo, quarters per minute."""
    confidence: float
    """0 to 1."""
    orchestra_playing: bool
    next_event: NextEvent | None


@dataclass(frozen=True, kw_only=True)
class Piece:
    """A library entry, as the UI lists it."""

    type: Literal["piece"] = "piece"
    id: str
    title: str
    composer: str
    kind: Literal["solo", "concerto"]
    bars: int
    has_score: bool
    accompaniment: AccompanimentStatus
    detail: str
    """One line on the accompaniment, e.g. '3 spots to check'."""


@dataclass(frozen=True, kw_only=True)
class Hello:
    """First message of every event stream."""

    type: Literal["hello"] = "hello"
    protocol: int = PROTOCOL_VERSION
    backend: str
    """'fake' for the demo follower, later 'live'."""
    piece: str
    """Id of the piece the session follows."""


@dataclass(frozen=True, kw_only=True)
class AudioDevice:
    """A sound device as the system lists it (GET /audio/devices)."""

    name: str
    inputs: int
    """Input channels; 0 for an output-only device."""
    outputs: int
    default_input: bool
    default_output: bool
    sample_rate: float
    wireless: bool
    """AirPlay or Bluetooth: too much latency to play the accompaniment through."""


@dataclass(frozen=True, kw_only=True)
class AudioDevices:
    """Answer of GET /audio/devices."""

    devices: list[AudioDevice]
    error: str | None
    """Why the list is empty, e.g. the audio extra is not installed."""


@dataclass(frozen=True, kw_only=True)
class Settings:
    """What the Settings window edits (GET/POST /settings); saved between runs."""

    input_device: str | None = None
    """Microphone or interface the piano is heard through; None follows the system."""
    output_device: str | None = None
    """Where the accompaniment plays; None follows the system."""
    allow_wireless_output: bool = False
    """AirPlay and Bluetooth add a delay the follower cannot hide."""
    output_latency_ms: int = 0
    """Extra delay of the speakers, played ahead to make up for it."""
    shortcut_layout: str = "pedal_bookmarks"
    """Id of the layout the keys came from, or 'custom' once one was changed."""
    shortcuts: dict[str, list[str]] = field(default_factory=dict)
    """Keys (``KeyboardEvent.key``) per action; filled from the layout when empty.

    A page-turner pedal is a keyboard to the Mac: its pedals are keys in this map.
    """


@dataclass(frozen=True, kw_only=True)
class ShortcutLayout:
    """A ready-made key map (GET /shortcuts/layouts)."""

    id: str
    name: str
    description: str
    shortcuts: dict[str, list[str]]


@dataclass(frozen=True, kw_only=True)
class SettingsChanged:
    """Sent to every event stream when settings change, so all windows follow."""

    type: Literal["settings"] = "settings"
    settings: Settings


Message = Position | Piece | Hello | SettingsChanged


def to_json(message: Message) -> str:
    """Serialize a message (one line, no spaces)."""
    return json.dumps(asdict(message), separators=(",", ":"))
