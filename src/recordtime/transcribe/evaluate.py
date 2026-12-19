"""Note-onset evaluation: are the right keys detected at the right time?

Onsets are read off causally: a key's onset is reported at the first frame its onset
probability reaches the threshold. A detected onset counts as correct if it matches a
true onset of the same key within ``tolerance_s`` (each true onset matched at most once).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from recordtime.transcribe.targets import LOWEST_PITCH

if TYPE_CHECKING:
    from numpy.typing import NDArray


@dataclass(frozen=True)
class OnsetScores:
    """Note-onset precision, recall and F1, and the timing of the correct ones."""

    precision: float
    recall: float
    f1: float
    n_true: int
    n_detected: int
    mean_offset_ms: float
    """Mean (detected - true) time of matched onsets: the systematic lag."""
    mad_ms: float
    """Mean absolute timing error of matched onsets."""


def detect_onsets(
    onset_prob: NDArray[np.floating], frame_rate: float, threshold: float = 0.5
) -> NDArray[np.float64]:
    """Rows ``(time_s, pitch)`` where onset probabilities ``(time, 88)`` cross ``threshold``."""
    above = onset_prob >= threshold
    rising = above & ~np.vstack([np.zeros((1, above.shape[1]), bool), above[:-1]])
    t, k = np.nonzero(rising)
    out = np.column_stack([t / frame_rate, k + LOWEST_PITCH]).astype(np.float64)
    return out[np.argsort(out[:, 0], kind="stable")]


def score_onsets(
    detected: NDArray[np.float64], true: NDArray[np.float64], tolerance_s: float = 0.05
) -> OnsetScores:
    """Match ``detected`` against ``true`` onsets, both rows ``(time_s, pitch)``."""
    matched_offsets = []
    for pitch in np.union1d(detected[:, 1], true[:, 1]):
        d = np.sort(detected[detected[:, 1] == pitch, 0])
        t = np.sort(true[true[:, 1] == pitch, 0])
        used = np.zeros(len(t), bool)
        for time in d:  # greedy in time order: nearest unused true onset in tolerance
            dist = np.where(used, np.inf, np.abs(t - time))
            j = int(np.argmin(dist)) if len(t) else -1
            if j >= 0 and dist[j] <= tolerance_s:
                used[j] = True
                matched_offsets.append(time - t[j])
    n_match, n_det, n_true = len(matched_offsets), len(detected), len(true)
    precision = n_match / n_det if n_det else 0.0
    recall = n_match / n_true if n_true else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    off = np.array(matched_offsets) * 1e3
    return OnsetScores(
        precision,
        recall,
        f1,
        n_true,
        n_det,
        float(off.mean()) if n_match else float("nan"),
        float(np.abs(off).mean()) if n_match else float("nan"),
    )
