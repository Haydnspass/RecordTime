"""Train / validation / test splits by piece, so no piece is seen on both sides.

Rules:

- variants of the same music (``17-1`` and ``17-1_no_repeat``) share a split;
- the user's own pieces are kept out of every split (group ``own``): they are test
  material only, reported separately;
- composers with fewer than ``min_composer_pieces`` pieces go to ``test`` entirely, to
  measure how results carry over to unfamiliar styles;
- every other composer's pieces are divided ``fractions`` into train / val / test by a
  seeded shuffle.

The split is versioned in the repository (``splits/asap.json``) so results stay
comparable as code changes.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import unicodedata
from collections import defaultdict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

SPLITS = ("train", "val", "test")
OWN = "own"
OWN_PIECES = ("Chopin/Ballades/1",)
"""ASAP folders of the user's pieces (Chopin Ballade No. 1)."""
_VARIANT = re.compile(r"_no(_\d+)?_repeat$")


def piece_group(folder: str) -> str:
    """Folder of the music itself: repeat variants map to the same group."""
    return _VARIANT.sub("", folder)


def _rank(key: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def split_pieces(
    folders: Iterable[str],
    *,
    seed: int = 0,
    fractions: tuple[float, float, float] = (0.7, 0.15, 0.15),
    min_composer_pieces: int = 5,
    own: Sequence[str] = OWN_PIECES,
) -> dict[str, str]:
    """Assign every folder (``Composer/...``) to ``train``, ``val``, ``test`` or ``own``."""
    groups: dict[str, list[str]] = defaultdict(list)
    for folder in folders:
        groups[piece_group(folder)].append(folder)
    own_groups = {piece_group(f) for f in own}
    by_composer: dict[str, list[str]] = defaultdict(list)
    for group in groups:
        if group not in own_groups:
            by_composer[group.split("/", 1)[0]].append(group)

    assignment: dict[str, str] = {}
    for composer, comp_groups in by_composer.items():
        if len(comp_groups) < min_composer_pieces:
            assignment.update(dict.fromkeys(comp_groups, "test"))
            continue
        ordered = sorted(comp_groups, key=lambda g: _rank(g, seed))
        n = len(ordered)
        n_val = max(1, round(fractions[1] * n))
        n_test = max(1, round(fractions[2] * n))
        for i, group in enumerate(ordered):
            assignment[group] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
        del composer
    assignment.update(dict.fromkeys(own_groups, OWN))
    return {f: assignment[piece_group(f)] for fs in groups.values() for f in fs}


def asap_folders(asap_root: Path) -> list[str]:
    """All piece folders listed in ASAP's ``metadata.csv``."""
    with (asap_root / "metadata.csv").open(newline="") as f:
        return sorted({row["folder"] for row in csv.DictReader(f)})


def write_split(path: Path, split: dict[str, str], *, seed: int) -> None:
    """Save a split as JSON (sorted, stable diff)."""
    data = {
        "description": "ASAP pieces by split; see recordtime.benchmark.splits",
        "seed": seed,
        "pieces": dict(sorted(split.items())),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n")


def read_split(path: Path) -> dict[str, str]:
    """Load a split written by :func:`write_split`."""
    return json.loads(path.read_text())["pieces"]


OWN_TITLES = (
    ("chopin", "ballade", frozenset({"1", "23"})),
    ("chopin", "nocturne", frozenset({"48", "1"})),
    ("schubert", "klavierstucke", frozenset({"946", "2"})),
    ("schubert", "piece", frozenset({"946", "2"})),
)
"""The user's pieces as (composer, form, numbers) keys; see :func:`title_key`."""


def title_key(composer: str, title: str) -> tuple[str, str, frozenset[str]]:
    """A spelling-tolerant key for a piece: composer surname, first word, numbers.

    "Nocturne in C Minor, Op. 48 No. 1" and "Nocturne Op. 48 No. 1 in C Minor" both give
    ``("chopin", "nocturne", {"48", "1"})``. Keys may lump some different pieces
    together; for excluding held-out pieces that only errs on the safe side.
    """

    def plain(text: str) -> str:
        text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
        return text.lower()

    surname = plain(composer).split()[-1] if composer.strip() else ""
    words = re.findall(r"[a-z]+", plain(title))
    numbers = frozenset(re.findall(r"\d+", title))
    return surname, words[0] if words else "", numbers


def _is_own(key: tuple[str, str, frozenset[str]]) -> bool:
    surname, form, numbers = key
    return any(surname == c and form.startswith(f) and n <= numbers for c, f, n in OWN_TITLES)


def maestro_training_files(
    maestro_csv: Path,
    asap_root: Path,
    split: dict[str, str],
    *,
    hours: float | None = None,
    seed: int = 0,
) -> list[dict[str, str]]:
    """MAESTRO train recordings safe to train on, optionally a random ``hours`` subset.

    Leaves out every recording of a piece (by :func:`title_key`) that is one of the
    user's pieces, or that ASAP holds out (``val``, ``test``, ``own``) in ``split``.
    Returns MAESTRO metadata rows.
    """
    with maestro_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    by_audio = {r["audio_filename"]: r for r in rows}
    held_out = set()
    with (asap_root / "metadata.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            audio = row.get("maestro_audio_performance", "").removeprefix("{maestro}/")
            if split.get(row["folder"], "test") != "train" and audio in by_audio:
                m = by_audio[audio]
                held_out.add(title_key(m["canonical_composer"], m["canonical_title"]))
    safe = []
    for r in rows:
        key = title_key(r["canonical_composer"], r["canonical_title"])
        if r["split"] == "train" and key not in held_out and not _is_own(key):
            safe.append(r)
    if hours is None:
        return safe
    random.Random(seed).shuffle(safe)
    chosen, total = [], 0.0
    for r in safe:
        if total >= hours * 3600:
            break
        chosen.append(r)
        total += float(r["duration"])
    return sorted(chosen, key=lambda r: r["audio_filename"])
