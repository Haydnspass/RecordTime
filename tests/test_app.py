from __future__ import annotations

import dataclasses
import json
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from typer.testing import CliRunner

from recordtime.app import protocol
from recordtime.app.audio import list_devices
from recordtime.app.fake import FakeFollower, demo_piece, library
from recordtime.app.server import Hub, make_server
from recordtime.app.settings import LAYOUTS, SettingsStore
from recordtime.cli import app

if TYPE_CHECKING:
    from collections.abc import Iterator
    from http.server import ThreadingHTTPServer

    from _typeshed import DataclassInstance

PROTOCOL_SWIFT = Path(__file__).parents[1] / "app" / "Sources" / "RecordTime" / "Protocol.swift"
DEFAULTS = dataclasses.replace(
    protocol.Settings(), shortcuts={a: LAYOUTS[0].shortcuts.get(a, []) for a in protocol.ACTIONS}
)


@pytest.fixture(autouse=True)
def _config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never read or write the real settings file."""
    monkeypatch.setenv("RECORDTIME_CONFIG_DIR", str(tmp_path / "config"))


def swift_cases(enum_body: str) -> list[tuple[str, str]]:
    """``(name, raw value)`` of each case in a Swift enum body, in order."""
    found = []
    for line in re.findall(r"^\s*case (.+)$", enum_body, re.MULTILINE):
        for item in line.split(","):
            name, _, raw = item.partition("=")
            name = name.strip().strip("`")
            found.append((name, raw.strip().strip('"') or name))
    return found


def swift_structs(source: str) -> dict[str, set[str]]:
    """JSON keys of every top-level Swift struct: its stored properties, renamed by CodingKeys."""
    found = {}
    for name, body in re.findall(
        r"^struct (\w+)\b[^{]*\{(.*?)^\}", source, re.DOTALL | re.MULTILINE
    ):
        stored = re.findall(r"^    var `?(\w+)`?: [^{\n]+$", body, re.MULTILINE)
        keys = re.search(r"enum CodingKeys: String, CodingKey \{(.*?)\n    \}", body, re.DOTALL)
        if keys is None:
            found[name] = set(stored)
        else:
            renamed = dict(swift_cases(keys.group(1)))
            assert set(renamed) == set(stored), f"CodingKeys of {name} must list every property"
            found[name] = set(renamed.values())
    return found


@pytest.mark.parametrize(
    "cls",
    [
        protocol.NextEvent,
        protocol.Position,
        protocol.Piece,
        protocol.Hello,
        protocol.AudioDevice,
        protocol.AudioDevices,
        protocol.Settings,
        protocol.SettingsChanged,
        protocol.ShortcutLayout,
    ],
)
def test_swift_mirrors_the_protocol(cls: type[DataclassInstance]):
    structs = swift_structs(PROTOCOL_SWIFT.read_text())
    assert cls.__name__ in structs, f"add struct {cls.__name__} to {PROTOCOL_SWIFT}"
    assert structs[cls.__name__] == {f.name for f in dataclasses.fields(cls)}


def test_swift_protocol_version_matches():
    version = re.search(r"let protocolVersion = (\d+)", PROTOCOL_SWIFT.read_text())
    assert version is not None
    assert int(version.group(1)) == protocol.PROTOCOL_VERSION


def test_swift_lists_the_same_actions():
    source = PROTOCOL_SWIFT.read_text()
    block = re.search(r"enum Action: String, CaseIterable, Sendable \{(.*?)\n\n", source, re.DOTALL)
    assert block is not None
    assert tuple(raw for _, raw in swift_cases(block.group(1))) == protocol.ACTIONS


def test_fake_follower_plays_every_beat_and_skips_the_cut():
    piece = demo_piece()
    steps = list(FakeFollower(piece).positions())
    bars = [p.bar for _, p in steps]
    assert bars[0] == "1"
    assert bars[-1] == "48"
    assert not {"37", "38", "39", "40"} & set(bars)
    assert len(steps) == (48 - 4) * 3
    assert [p.beat for _, p in steps[:4]] == [1, 2, 3, 1]
    times = [p.t for _, p in steps]
    pauses = [pause for pause, _ in steps]
    assert pauses[0] == 0
    assert times[1:] == pytest.approx(
        list(map(sum, zip(times, pauses[1:], strict=False))), abs=2e-3
    )
    assert all(p.state == "following" for _, p in steps[3:])


def test_fake_follower_announces_what_comes_next():
    by_bar = {p.bar: p for _, p in FakeFollower(demo_piece()).positions()}
    assert by_bar["33"].next_event == protocol.NextEvent(
        kind="cut", bar="37", in_bars=4, text="Cut: jump to rehearsal 25"
    )
    assert by_bar["5"].next_event is not None
    assert by_bar["5"].next_event.kind == "orchestra_rests"
    assert by_bar["12"].next_event is not None
    assert by_bar["12"].next_event.kind == "orchestra_enters"
    assert not by_bar["10"].orchestra_playing
    assert (by_bar["11"].rehearsal, by_bar["11"].bars_after_rehearsal) == ("21", 2)
    assert by_bar["17"].section == "Più mosso"


def test_library_lists_the_demo_first():
    pieces = library()
    assert pieces[0].id == demo_piece().id
    assert json.loads(protocol.to_json(pieces[0]))["type"] == "piece"


def test_hub_greets_replays_and_stops():
    hub = Hub(speed=200.0)
    q = hub.subscribe()
    assert isinstance(q.get(timeout=1), protocol.Hello)
    hub.start("45")
    first = q.get(timeout=2)
    assert isinstance(first, protocol.Position)
    assert (first.bar, first.beat) == ("45", 1)
    hub.stop()
    late = hub.subscribe()
    assert isinstance(late.get(timeout=1), protocol.Hello)
    replay = late.get(timeout=1)
    assert isinstance(replay, protocol.Position)
    assert replay.state == "stopped"
    with pytest.raises(ValueError, match="no bar"):
        hub.start("999")


def test_hub_says_stopped_at_the_end():
    hub = Hub(speed=1000.0)
    q = hub.subscribe()
    hub.start("47")
    states = []
    while True:
        message = q.get(timeout=2)
        if isinstance(message, protocol.Position):
            states.append(message.state)
            if message.state == "stopped":
                break
    assert states[-1] == "stopped"
    assert len(states) == 2 * 3 + 1


@pytest.fixture
def server() -> Iterator[ThreadingHTTPServer]:
    hub = Hub(speed=200.0)
    srv = make_server(hub, port=0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv
    hub.stop()
    srv.shutdown()
    srv.server_close()


def url(server: ThreadingHTTPServer, path: str) -> str:
    return f"http://127.0.0.1:{server.server_address[1]}{path}"


def request(
    server: ThreadingHTTPServer, path: str, *, body: object = None, origin: str | None = None
) -> tuple[int, dict[str, str], object]:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url(server, path), data=data, method="POST" if data else "GET")
    if origin:
        req.add_header("Origin", origin)
    if data:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, dict(resp.headers), json.loads(resp.read())
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), json.loads(err.read())


def test_server_health_library_and_no_browsers(server: ThreadingHTTPServer):
    status, headers, body = request(server, "/health")
    assert status == 200
    assert body == {"ok": True, "protocol": protocol.PROTOCOL_VERSION, "backend": "fake"}
    assert "Access-Control-Allow-Origin" not in headers
    # A web page in a browser always sends an Origin: it may neither read nor change anything.
    for path, body in [
        ("/settings", None),
        ("/control", {"action": "start"}),
        ("/settings", {"output_latency_ms": 5}),
    ]:
        status, _, answer = request(server, path, body=body, origin="https://example.com")
        assert status == 403
        assert isinstance(answer, dict)
        assert "RecordTime app only" in answer["error"]
    settings = request(server, "/settings")[2]
    assert isinstance(settings, dict)
    assert settings["output_latency_ms"] == 0
    status, _, pieces = request(server, "/library")
    assert status == 200
    assert isinstance(pieces, list)
    assert pieces[0]["id"] == "demo"
    assert request(server, "/nope")[0] == 404


def test_server_control_rejects_bad_requests(server: ThreadingHTTPServer):
    assert request(server, "/control", body={"action": "dance"})[0] == 400
    status, _, body = request(server, "/control", body={"action": "start", "bar": "999"})
    assert status == 400
    assert "no bar" in body["error"]  # ty: ignore[not-subscriptable]


def test_server_streams_positions(server: ThreadingHTTPServer):
    with urllib.request.urlopen(url(server, "/events"), timeout=5) as stream:
        assert stream.headers["Content-Type"] == "text/event-stream"
        assert request(server, "/control", body={"action": "start", "bar": "20"})[0] == 200
        messages = []
        while len(messages) < 4:
            line = stream.readline().decode().strip()
            if line.startswith("data: "):
                messages.append(json.loads(line.removeprefix("data: ")))
    assert messages[0]["type"] == "hello"
    positions = [m for m in messages if m["type"] == "position"]
    assert positions[0]["bar"] == "20"
    assert [p["beat"] for p in positions] == [1, 2, 3]
    request(server, "/control", body={"action": "stop"})


def test_cli_serve_needs_the_fake_follower():
    result = CliRunner().invoke(app, ["serve", "--no-fake"])
    assert result.exit_code == 2


def test_backend_quits_when_the_app_is_gone():
    # The app starts the backend via `uv run` and passes its pid; if the app dies
    # without a clean quit, the backend must not stay behind on the port.
    app = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    serve = (
        "import sys; from recordtime.cli import app; "
        f"sys.argv = ['recordtime', 'serve', '--port', '0', '--watch-pid', '{app.pid}']; app()"
    )
    backend = subprocess.Popen([sys.executable, "-c", serve], stderr=subprocess.DEVNULL)
    try:
        time.sleep(1.5)
        assert backend.poll() is None
        app.kill()
        app.wait()
        assert backend.wait(timeout=10) == 0
    finally:
        app.kill()
        backend.kill()
        backend.wait()


def _raw_device(name: str, inputs: int, outputs: int) -> dict[str, object]:
    return {
        "name": name,
        "max_input_channels": inputs,
        "max_output_channels": outputs,
        "default_samplerate": 48000.0,
    }


def test_audio_devices_mark_defaults_wireless_and_merge_duplicates():
    raw = [
        _raw_device("Scarlett 2i2 USB", 2, 2),
        _raw_device("Studio Display Speakers", 0, 8),
        _raw_device("Studio Display Speakers", 0, 8),
        _raw_device("Someone's AirPods Pro", 0, 2),
    ]
    result = list_devices(lambda: (raw, 0, 2))
    assert result.error is None
    assert [d.name for d in result.devices] == [
        "Scarlett 2i2 USB",
        "Studio Display Speakers",
        "Someone's AirPods Pro",
    ]
    scarlett, display, airpods = result.devices
    assert scarlett.default_input
    assert not scarlett.default_output
    assert display.default_output  # the duplicate was the default
    assert airpods.wireless
    assert not scarlett.wireless


def test_audio_devices_say_why_the_list_is_empty():
    def missing() -> tuple[list[dict[str, object]], int, int]:
        raise ImportError

    def broken() -> tuple[list[dict[str, object]], int, int]:
        msg = "PortAudio library not found"
        raise OSError(msg)

    assert "--extra audio" in (list_devices(missing).error or "")
    assert "PortAudio" in (list_devices(broken).error or "")


def test_settings_are_saved_validated_and_survive_a_broken_file(tmp_path: Path):
    path = tmp_path / "s" / "settings.json"
    store = SettingsStore(path)
    assert store.get() == DEFAULTS
    store.update({"input_device": "Scarlett 2i2 USB", "output_latency_ms": 40})
    assert SettingsStore(path).get().input_device == "Scarlett 2i2 USB"
    for bad, why in (
        ({"output_latency_ms": -1}, "whole number"),
        ({"output_latency_ms": True}, "whole number"),
        ({"allow_wireless_output": "yes"}, "true or false"),
        ({"input_device": ""}, "device name"),
        ({"colour": "blue"}, "unknown setting"),
        ({"shortcut_layout": "qwerty"}, "unknown shortcut layout"),
        ({"shortcuts": {"jump": ["j"]}}, "unknown action"),
        ({"shortcuts": {"bookmark": [""]}}, "list of key names"),
        ({"shortcuts": {"bookmark": ["b"], "next_bookmark": ["b"]}}, "used by both"),
    ):
        with pytest.raises(ValueError, match=why):
            store.update(bad)
    assert store.get().output_latency_ms == 40
    path.write_text('{"output_latency_ms": "lots", "allow_wireless_output": true}')
    loaded = SettingsStore(path).get()
    assert loaded.allow_wireless_output
    assert loaded.output_latency_ms == 0
    path.write_text("not json")
    assert SettingsStore(path).get() == DEFAULTS


def test_server_settings_and_devices(tmp_path: Path):
    hub = Hub(speed=200)
    server = make_server(hub, 0, SettingsStore(tmp_path / "settings.json"))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(f"{base}/settings") as r:
            assert json.load(r)["output_device"] is None
        with urllib.request.urlopen(_post(f"{base}/settings", {"output_latency_ms": 25})) as r:
            assert json.load(r)["output_latency_ms"] == 25
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(_post(f"{base}/settings", {"output_latency_ms": "x"}))
        assert err.value.code == 400
        err.value.close()
        with urllib.request.urlopen(f"{base}/audio/devices") as r:
            body = json.load(r)
        assert set(body) == {"devices", "error"}
    finally:
        server.shutdown()
        server.server_close()


def _post(url: str, body: object) -> urllib.request.Request:
    return urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )


def test_shortcut_layouts_fill_and_custom_edits(tmp_path: Path):
    store = SettingsStore(tmp_path / "settings.json")
    keys = store.get().shortcuts
    assert store.get().shortcut_layout == "pedal_bookmarks"
    assert set(keys) == set(protocol.ACTIONS)
    assert "PageDown" in keys["next_bookmark"]
    assert keys["goto_bookmark_3"] == ["3"]

    quiet = store.update({"shortcut_layout": "keyboard"}).shortcuts
    pedal_keys = {"ArrowLeft", "ArrowRight", "PageUp", "PageDown"}
    assert not pedal_keys & {k for ks in quiet.values() for k in ks}

    edited = {action: list(ks) for action, ks in quiet.items()}
    edited["bookmark"] = ["b", "PageDown"]
    assert store.update({"shortcuts": edited}).shortcut_layout == "custom"
    again = SettingsStore(tmp_path / "settings.json").get()
    assert again.shortcuts["bookmark"] == ["b", "PageDown"]
    assert again.shortcut_layout == "custom"

    for each in LAYOUTS:  # every layout is a valid map on its own
        assert store.update({"shortcut_layout": each.id}).shortcuts == {
            action: each.shortcuts.get(action, []) for action in protocol.ACTIONS
        }


def test_settings_changes_reach_every_window(server: ThreadingHTTPServer):
    with urllib.request.urlopen(url(server, "/events"), timeout=5) as stream:
        assert stream.readline().decode().startswith("data: ")  # hello
        body = {"shortcut_layout": "keyboard"}
        assert request(server, "/settings", body=body)[0] == 200
        while not (line := stream.readline().decode().strip()).startswith("data: "):
            pass
    message = json.loads(line.removeprefix("data: "))
    assert message["type"] == "settings"
    assert message["settings"]["shortcut_layout"] == "keyboard"
    status, _, layouts = request(server, "/shortcuts/layouts")
    assert status == 200
    assert isinstance(layouts, list)
    assert [x["id"] for x in layouts] == [x.id for x in LAYOUTS]
