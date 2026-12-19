"""Fetch single recordings out of the remote MAESTRO v3 archive.

MAESTRO ships as one ~108 GB zip. Zip files keep a directory at their end, so with HTTP
range requests we can read that directory and then only the bytes of the wanted files.
MAESTRO is licensed CC BY-NC-SA 4.0.
"""

from __future__ import annotations

import io
import shutil
import urllib.request
import zipfile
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


def fetch_maestro_files(
    out: Path,
    files: Iterable[str],
    *,
    url: str = MAESTRO_URL,
    log: Callable[[str], None] = lambda _: None,
) -> list[Path]:
    """Download MAESTRO files (paths as in its metadata, e.g. ``2017/x.wav``) into ``out``.

    Files already there with the right size are kept.
    """
    raw = _HttpFile(url)
    archive = zipfile.ZipFile(io.BufferedReader(raw, buffer_size=8 << 20))
    members = {n.split("/", 1)[1]: n for n in archive.namelist() if "/" in n}
    paths = []
    for name in files:
        member = members.get(name)
        if member is None:
            msg = f"not in MAESTRO: {name}"
            raise KeyError(msg)
        dest = out / name
        size = archive.getinfo(member).file_size
        if not (dest.is_file() and dest.stat().st_size == size):
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            with archive.open(member) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst, 8 << 20)
            tmp.replace(dest)
            log(f"got {name} ({size / 2**20:.0f} MB)")
        paths.append(dest)
    return paths
