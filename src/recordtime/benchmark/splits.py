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
import re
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
