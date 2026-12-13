import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rovernav.mapping.route_map import NODE_DTYPE, RouteMap  # noqa: E402


@pytest.fixture
def toy_map() -> RouteMap:
    """A 60 m route with one left corner at 30 m: 2 drives, a keyframe every 0.5 m, random descriptors
    that change smoothly along the route (so neighbouring places look alike, far ones do not)."""
    rng = np.random.default_rng(0)
    s = np.arange(0, 60, 0.5)
    anchors = rng.normal(size=(int(60 / 5) + 2, 64))
    base = np.array([anchors[int(x // 5)] * (1 - (x % 5) / 5) + anchors[int(x // 5) + 1] * ((x % 5) / 5) for x in s])
    nodes, front = [], []
    for run in range(2):
        d = base + rng.normal(scale=0.15, size=base.shape)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        for k, x in enumerate(s):
            in_turn = 30 <= x < 31.5
            nodes.append((x, 0.0 if x < 30 else 80.0, run, k, k * 0.1, 0 if in_turn else -1,
                          (x - 30) / 1.5 if in_turn else np.nan, False, 40.0))
        front.append(d)
    image = cv2.imencode(".jpg", np.zeros((8, 8, 3), np.uint8))[1].tobytes()
    turns = [{"id": 0, "direction": "left", "angle_deg": 80.0, "s_start": 30.0, "s_end": 31.5, "drives": 2}]
    return RouteMap(60.0, ["a/run_1", "a/run_2"], np.array(nodes, dtype=NODE_DTYPE),
                    np.vstack(front).astype(np.float16), None, [image] * len(nodes), turns, {})
