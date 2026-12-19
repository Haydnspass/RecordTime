"""Fetch single recordings out of the remote MAESTRO v3 archive.

MAESTRO ships as one ~108 GB zip. Zip files keep a directory at their end, so with HTTP
range requests we can read that directory and then only the bytes of the wanted files.
MAESTRO is licensed CC BY-NC-SA 4.0.
"""

from __future__ import annotations

import io
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

MAESTRO_URL = (
    "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0.zip"
)


class _HttpFile(io.RawIOBase):
    """A read-only, seekable file over HTTP range requests."""

    def __init__(self, url: str, *, timeout: float = 120.0) -> None:
        self.url, self.timeout, self.pos = url, timeout, 0
        head = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(head, timeout=timeout) as resp:
            self.size = int(resp.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def readinto(self, buffer: memoryview) -> int:  # ty: ignore[incompatible-method-override]
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buffer), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = resp.read()
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def _open_archive(url: str) -> tuple[zipfile.ZipFile, dict[str, str]]:
    archive = zipfile.ZipFile(io.BufferedReader(_HttpFile(url), buffer_size=8 << 20))
    return archive, {n.split("/", 1)[1]: n for n in archive.namelist() if "/" in n}


def fetch_maestro_files(
    out: Path,
    files: Iterable[str],
    *,
    url: str = MAESTRO_URL,
    parallel: int = 4,
    log: Callable[[str], None] = lambda _: None,
) -> list[Path]:
    """Download MAESTRO files (paths as in its metadata, e.g. ``2017/x.wav``) into ``out``.

    Files already there with the right size are kept. ``parallel`` files are fetched at
    once, each over its own connection.
    """
    archive, members = _open_archive(url)
    files = list(files)
    missing = [f for f in files if f not in members]
    if missing:
        msg = f"not in MAESTRO: {', '.join(missing)}"
        raise KeyError(msg)
    paths = [out / name for name in files]
    sizes = {name: archive.getinfo(members[name]).file_size for name in files}
    todo = [
        (name, dest)
        for name, dest in zip(files, paths, strict=True)
        if not (dest.is_file() and dest.stat().st_size == sizes[name])
    ]
    progress = _Progress(sum(sizes[name] for name, _ in todo), len(todo), log)
    local = threading.local()

    def fetch(item: tuple[str, Path]) -> None:
        name, dest = item
        if not hasattr(local, "archive"):  # one connection and zip reader per thread
            local.archive = _open_archive(url)[0]
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with local.archive.open(members[name]) as src, tmp.open("wb") as dst:
            while chunk := src.read(4 << 20):
                dst.write(chunk)
                progress.add(len(chunk))
        tmp.replace(dest)
        progress.file_done(name)

    with ThreadPoolExecutor(max(1, parallel)) as pool:
        list(pool.map(fetch, todo))
    return paths


def _fmt_duration(seconds: float) -> str:
    seconds = int(seconds)
    if seconds >= 3600:
        return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"
    return f"{seconds // 60}m{seconds % 60:02d}s"


class _Progress:
    """Bytes done, throughput and time left, logged per file and every ``every_s``."""

    def __init__(
        self, total: int, n_files: int, log: Callable[[str], None], every_s: float = 30
    ) -> None:
        self.total, self.n_files, self.log, self.every_s = total, n_files, log, every_s
        self.done = self.files = 0
        self.start = self.last = time.monotonic()
        self.lock = threading.Lock()
        log(f"{n_files} files to fetch, {total / 1e9:.1f} GB")

    def status(self) -> str:
        elapsed = max(time.monotonic() - self.start, 1e-9)
        rate = self.done / elapsed
        eta = (self.total - self.done) / rate if rate > 0 else float("inf")
        left = _fmt_duration(eta) if eta != float("inf") else "?"
        return f"{self.done / 1e9:.2f}/{self.total / 1e9:.2f} GB, {rate / 1e6:.0f} MB/s, ETA {left}"

    def add(self, n: int) -> None:
        with self.lock:
            self.done += n
            now = time.monotonic()
            if now - self.last >= self.every_s:
                self.last = now
                self.log(f"  ... {self.status()}")

    def file_done(self, name: str) -> None:
        with self.lock:
            self.files += 1
            self.last = time.monotonic()
            self.log(f"[{self.files}/{self.n_files}] {name} | {self.status()}")
