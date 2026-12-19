"""Settings the user changes in the Settings window, kept in a small JSON file."""

from __future__ import annotations

import dataclasses
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

from recordtime.app.protocol import ACTIONS, Settings, ShortcutLayout

MAX_LATENCY_MS = 1000
MAX_KEY_LENGTH = 32

# Page-turner pedals (AirTurn, PageFlip, …) send one of these per pedal, depending on mode.
PEDAL_BACK = ["ArrowLeft", "ArrowUp", "PageUp"]
PEDAL_FORWARD = ["ArrowRight", "ArrowDown", "PageDown"]
_DIGITS = {f"goto_bookmark_{n}": [str(n)] for n in range(1, 10)}

LAYOUTS: tuple[ShortcutLayout, ...] = (
    ShortcutLayout(
        id="pedal_bookmarks",
        name="Pedal: previous / next bookmark",
        description="Left pedal goes back a bookmark, right pedal on to the next.",
        shortcuts={
            "start_stop": [" "],
            "bookmark": ["b"],
            "previous_bookmark": [*PEDAL_BACK, ","],
            "next_bookmark": [*PEDAL_FORWARD, "."],
            **_DIGITS,
        },
    ),
    ShortcutLayout(
        id="pedal_mark_back",
        name="Pedal: bookmark / back",
        description="Right pedal bookmarks the bar you are in, left pedal jumps back.",
        shortcuts={
            "start_stop": [" "],
            "bookmark": [*PEDAL_FORWARD, "b"],
            "previous_bookmark": [*PEDAL_BACK, ","],
            "next_bookmark": ["."],
            **_DIGITS,
        },
    ),
    ShortcutLayout(
        id="keyboard",
        name="Keyboard only",
        description="No pedal: arrow and page keys do nothing, so a stray press can't jump.",
        shortcuts={
            "start_stop": [" "],
            "bookmark": ["b"],
            "previous_bookmark": [","],
            "next_bookmark": ["."],
            **_DIGITS,
        },
    ),
)
CUSTOM = "custom"


def layout(layout_id: str) -> ShortcutLayout:
    """The ready-made layout ``layout_id``.

    Raises:
        ValueError: No such layout.
    """
    for candidate in LAYOUTS:
        if candidate.id == layout_id:
            return candidate
    msg = f"unknown shortcut layout {layout_id!r}"
    raise ValueError(msg)


def default_dir() -> Path:
    """``$RECORDTIME_CONFIG_DIR``, else the platform's place for app settings."""
    if env := os.environ.get("RECORDTIME_CONFIG_DIR"):
        return Path(env)
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "RecordTime"
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "recordtime"


class SettingsStore:
    """Load, change and save :class:`Settings`; a broken or missing file gives defaults."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or default_dir() / "settings.json"
        self._lock = threading.Lock()
        self._settings = self._load()

    def _load(self) -> Settings:
        try:
            raw = json.loads(self.path.read_text())
        except (OSError, ValueError):
            raw = {}
        return _validated(Settings(), raw if isinstance(raw, dict) else {}, strict=False)

    def get(self) -> Settings:
        """The current settings."""
        return self._settings

    def update(self, changes: dict[str, Any]) -> Settings:
        """Apply ``changes`` (a subset of the fields) and save.

        Raises:
            ValueError: An unknown field or a value of the wrong type or range.
        """
        with self._lock:
            new = _validated(self._settings, changes, strict=True)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(dataclasses.asdict(new), indent=2) + "\n")
            tmp.replace(self.path)
            self._settings = new
            return new


def _validated(base: Settings, changes: dict[str, Any], *, strict: bool) -> Settings:
    """``base`` with ``changes`` applied; bad entries raise, or are skipped unless strict."""
    good: dict[str, Any] = {}
    for key, value in changes.items():
        try:
            good[key] = _check(key, value)
        except ValueError:
            if strict:
                raise
    if "shortcut_layout" in good and "shortcuts" not in good:
        if good["shortcut_layout"] == CUSTOM:
            good.pop("shortcut_layout")
        else:
            good["shortcuts"] = layout(good["shortcut_layout"]).shortcuts
    elif "shortcuts" in good and "shortcut_layout" not in good:
        good["shortcut_layout"] = CUSTOM
    settings = dataclasses.replace(base, **good)
    if not settings.shortcuts:  # a new install, or a file without them
        try:
            fill = layout(settings.shortcut_layout)
        except ValueError:
            fill = LAYOUTS[0]
        settings = dataclasses.replace(settings, shortcut_layout=fill.id, shortcuts=fill.shortcuts)
    return settings


def _check(key: str, value: object) -> object:
    if key in {"input_device", "output_device"}:
        if value is None or (isinstance(value, str) and value):
            return value
        msg = f"{key} must be a device name or null"
    elif key == "shortcut_layout":
        if value == CUSTOM:
            return value
        if isinstance(value, str):
            layout(value)
            return value
        msg = f"{key} must be a layout id"
    elif key == "shortcuts":
        return _check_shortcuts(value)
    elif key == "allow_wireless_output":
        if isinstance(value, bool):
            return value
        msg = f"{key} must be true or false"
    elif key == "output_latency_ms":
        whole = isinstance(value, int) and not isinstance(value, bool)
        if whole and 0 <= value <= MAX_LATENCY_MS:
            return value
        msg = f"{key} must be a whole number from 0 to {MAX_LATENCY_MS}"
    else:
        msg = f"unknown setting {key!r}"
    raise ValueError(msg)


def _check_shortcuts(value: object) -> dict[str, list[str]]:
    """A complete, valid key map; each key does one thing."""
    if not isinstance(value, dict):
        msg = "shortcuts must map actions to lists of keys"
        raise ValueError(msg)
    unknown = set(value) - set(ACTIONS)
    if unknown:
        msg = f"unknown action {sorted(unknown)[0]!r}"
        raise ValueError(msg)
    owner: dict[str, str] = {}
    result: dict[str, list[str]] = {}
    for action in ACTIONS:
        keys = value.get(action, [])
        if not isinstance(keys, list) or not all(
            isinstance(k, str) and 0 < len(k) <= MAX_KEY_LENGTH for k in keys
        ):
            msg = f"keys for {action} must be a list of key names"
            raise ValueError(msg)
        for k in keys:
            if k in owner and owner[k] != action:
                msg = f"key {k!r} is used by both {owner[k]} and {action}"
                raise ValueError(msg)
            owner[k] = action
        result[action] = list(dict.fromkeys(keys))
    return result
