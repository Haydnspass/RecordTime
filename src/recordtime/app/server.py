"""Local HTTP server for the UI: the follower's position as Server-Sent Events.

Endpoints (all on 127.0.0.1):

* ``GET /health``: ``{"ok": true, "protocol": 1, "backend": "fake"}``
* ``GET /library``: the pieces, as :class:`~recordtime.app.protocol.Piece` objects.
* ``GET /events``: a ``text/event-stream``; one :class:`Hello`, then the latest
  :class:`Position` (if any), then a :class:`Position` on every beat.
* ``POST /control``: ``{"action": "start", "bar": "17"}`` or ``{"action": "stop"}``.

Only the standard library: the UI must be able to start this with the plain package.

The UI is the native Mac app, which sends no ``Origin`` header. Browsers always send one on
the requests a web page could make, so any request with an ``Origin`` is refused: no
website you visit can start the follower or change settings on this port.
"""

from __future__ import annotations

import dataclasses
import json
import os
import queue
import sys
import threading
import time
from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, ClassVar

from recordtime.app.audio import list_devices
from recordtime.app.fake import DemoPiece, FakeFollower, demo_piece, library
from recordtime.app.protocol import PROTOCOL_VERSION, Hello, Position, SettingsChanged, to_json
from recordtime.app.settings import LAYOUTS, SettingsStore

if TYPE_CHECKING:
    import socket

from recordtime.app.protocol import Message

DEFAULT_PORT = 8765
KEEPALIVE_S = 10.0


class Hub:
    """Runs the (fake) follower and fans its messages out to every open stream.

    Args:
        piece: The piece to follow.
        speed: Time factor; tests run the follower many times faster than real time.
    """

    def __init__(self, piece: DemoPiece | None = None, *, speed: float = 1.0) -> None:
        self.piece = piece or demo_piece()
        self.speed = speed
        self._lock = threading.Lock()
        self._subscribers: list[queue.Queue[Message]] = []
        self._latest: Position | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def subscribe(self) -> queue.Queue[Message]:
        """A queue that receives every message from now on, starting with a greeting."""
        q: queue.Queue[Message] = queue.Queue()
        q.put(Hello(backend="fake", piece=self.piece.id))
        with self._lock:
            if self._latest is not None:
                q.put(self._latest)
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[Message]) -> None:
        """Stop sending to ``q``."""
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def publish(self, message: Message) -> None:
        """Send ``message`` to every subscriber."""
        with self._lock:
            if isinstance(message, Position):
                self._latest = message
            for q in self._subscribers:
                q.put(message)

    def start(self, bar: str | None = None) -> None:
        """(Re)start following, from ``bar`` or the beginning."""
        self.stop()
        numbers = [b.number for b in self.piece.bars]
        if bar is not None and bar not in numbers:
            msg = f"no bar {bar!r} in {self.piece.id}"
            raise ValueError(msg)
        follower = FakeFollower(self.piece, start_bar=numbers.index(bar) if bar else 0)
        self._stop = threading.Event()
        stop = self._stop

        def run() -> None:
            for pause, position in follower.positions():
                if stop.wait(pause / self.speed):
                    return
                self.publish(position)
            if not stop.is_set() and self._latest is not None:
                self.publish(replace(self._latest, state="stopped", next_event=None))

        self._thread = threading.Thread(target=run, name="fake-follower", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop following; streams stay open and get a final 'stopped' position."""
        thread = self._thread
        if thread is None:
            return
        self._stop.set()
        thread.join(timeout=2.0)
        self._thread = None
        if self._latest is not None and self._latest.state != "stopped":
            self.publish(replace(self._latest, state="stopped", next_event=None))


class Handler(BaseHTTPRequestHandler):
    """HTTP endpoints; one instance per request, sharing :attr:`hub`."""

    hub: ClassVar[Hub]
    settings: ClassVar[SettingsStore]
    protocol_version = "HTTP/1.1"
    server_version = "recordtime"

    def log_message(self, format: str, *args: object) -> None:
        """Quiet: the UI polls and streams, which would flood the console."""

    def _from_browser(self) -> bool:
        """Refuse requests from web pages (see the module docstring)."""
        if self.headers.get("Origin") is None:
            return False
        self._json(HTTPStatus.FORBIDDEN, {"error": "this server is for the RecordTime app only"})
        return True

    def _json(self, status: HTTPStatus, body: object) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        """Health, library and the event stream."""
        if self._from_browser():
            return
        if self.path == "/health":
            self._json(HTTPStatus.OK, {"ok": True, "protocol": PROTOCOL_VERSION, "backend": "fake"})
        elif self.path == "/library":
            self._json(HTTPStatus.OK, [json.loads(to_json(p)) for p in library()])
        elif self.path == "/events":
            self._stream()
        elif self.path == "/settings":
            self._json(HTTPStatus.OK, dataclasses.asdict(self.settings.get()))
        elif self.path == "/shortcuts/layouts":
            self._json(HTTPStatus.OK, [dataclasses.asdict(x) for x in LAYOUTS])
        elif self.path == "/audio/devices":
            self._json(HTTPStatus.OK, dataclasses.asdict(list_devices()))
        else:
            self._json(HTTPStatus.NOT_FOUND, {"error": f"no such path: {self.path}"})

    def do_POST(self) -> None:
        """Start or stop following; change settings."""
        if self._from_browser():
            return
        if self.path not in {"/control", "/settings"}:
            self._json(HTTPStatus.NOT_FOUND, {"error": f"no such path: {self.path}"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(body, dict):
                msg = "expected a JSON object"
                raise ValueError(msg)
            if self.path == "/settings":
                changed = self.settings.update(body)
                self.hub.publish(SettingsChanged(settings=changed))
                self._json(HTTPStatus.OK, dataclasses.asdict(changed))
                return
            action = body.get("action")
            if action == "start":
                self.hub.start(body.get("bar"))
            elif action == "stop":
                self.hub.stop()
            else:
                msg = f"unknown action {action!r}; use start or stop"
                raise ValueError(msg)
        except (ValueError, AttributeError, TypeError) as err:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(err)})
            return
        self._json(HTTPStatus.OK, {"ok": True})

    def _stream(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        q = self.hub.subscribe()
        try:
            while True:
                try:
                    message = q.get(timeout=KEEPALIVE_S)
                    chunk = f"data: {to_json(message)}\n\n"
                except queue.Empty:
                    chunk = ": keepalive\n\n"
                self.wfile.write(chunk.encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            self.hub.unsubscribe(q)


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(
        self, request: socket.socket | tuple[bytes, socket.socket], client_address: object
    ) -> None:
        # A window closing its event stream resets the connection: not an error.
        if isinstance(sys.exc_info()[1], ConnectionError):
            return
        super().handle_error(request, client_address)


def make_server(
    hub: Hub, port: int = DEFAULT_PORT, settings: SettingsStore | None = None
) -> ThreadingHTTPServer:
    """A server on 127.0.0.1 (``port=0`` picks a free one); call ``serve_forever``."""
    store = settings or SettingsStore()
    handler = type("BoundHandler", (Handler,), {"hub": hub, "settings": store})
    return _Server(("127.0.0.1", port), handler)


def stop_when_gone(
    server: ThreadingHTTPServer, pid: int, interval: float = 1.0
) -> threading.Thread:
    """Shut ``server`` down once process ``pid`` has exited.

    The desktop app passes its own pid: it starts the backend through ``uv run``, and
    if the app crashes or is killed, neither ``uv`` nor this process would notice.
    """

    def alive() -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def watch() -> None:
        while alive():
            time.sleep(interval)
        server.shutdown()

    thread = threading.Thread(target=watch, name="app-watch", daemon=True)
    thread.start()
    return thread
