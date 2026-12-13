"""Put every recorded drive on one route coordinate s (metres from the base drive's start).

Drives start at different spots and wheel odometry drifts by a few percent, so each drive's own
distance is mapped onto the base drive's with corners as anchors: corner k of a drive is pinned to
corner k of the base drive and distance is stretched linearly in between. Drives without usable
corners (broken telemetry) are placed with a vision search instead: the constant offset that makes
their frames look most like the base drive's frames at the same s.

This alignment uses no image matching for drives that have corners, so it can serve as independent
ground truth when evaluating vision-based localization.
"""

from __future__ import annotations

import numpy as np


def match_turns(run_turns: list[dict], base_turns: list[dict]) -> list[tuple[dict, dict]]:
    """Pair a drive's corners with the base drive's, in order and by direction."""
    pairs, j = [], 0
    for base in base_turns:
        while j < len(run_turns) and run_turns[j]["direction"] != base["direction"]:
            j += 1
        if j == len(run_turns):
            break
        pairs.append((run_turns[j], base))
        j += 1
    return pairs


def anchored_route_s(own_s: np.ndarray, pairs: list[tuple[dict, dict]]) -> np.ndarray:
    """Map a drive's own distance to route s through its corner anchors."""
    if not pairs:
        raise ValueError("no anchors")
    src = np.array([run["s"] for run, _ in pairs])
    dst = np.array([base["s"] for _, base in pairs])
    out = np.interp(own_s, src, dst)
    # Outside the anchors: shift only (no stretch), so starts and ends keep their true spacing
    out = np.where(own_s < src[0], dst[0] - (src[0] - own_s), out)
    out = np.where(own_s > src[-1], dst[-1] + (own_s - src[-1]), out)
    return out


def vision_offset(own_s: np.ndarray, desc: np.ndarray, base_s: np.ndarray, base_desc: np.ndarray,
                  search: tuple[float, float] = (-60.0, 140.0), step: float = 0.5) -> tuple[float, float]:
    """Constant offset c (route s = own s + c) that best lines a drive up with the base drive.

    Returns (offset, mean similarity at that offset).
    """
    order = np.argsort(base_s)
    base_s, base_desc = base_s[order], base_desc[order]
    sims = desc @ base_desc.T  # (frames, base frames)
    best = (0.0, -1.0)
    for c in np.arange(search[0], search[1], step):
        target = own_s + c
        valid = (target >= base_s[0]) & (target <= base_s[-1])
        if valid.mean() < 0.5:
            continue
        j = np.clip(np.searchsorted(base_s, target[valid]), 0, len(base_s) - 1)
        score = float(np.mean(sims[np.flatnonzero(valid), j]))
        if score > best[1]:
            best = (float(c), score)
    return best
