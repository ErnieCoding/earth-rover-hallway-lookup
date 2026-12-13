"""RouteMap: what the rover knows about the route, stored in one HDF5 file.

Every node is one keyframe from one recorded drive ("experience"), placed at a distance s (metres)
along the route measured from the base drive's start. Several drives of the same route give several
nodes per place, which is what makes localization robust to lighting, start position and line.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import h5py
import numpy as np

NODE_DTYPE = np.dtype([
    ("s", "f4"),  # metres along the route
    ("yaw", "f4"),  # gyro heading of the source drive (deg, drifts slowly; compare within a turn only)
    ("run", "i2"),  # index into RouteMap.runs
    ("frame", "i4"),  # front frame index in that run
    ("t", "f4"),  # seconds since that run's start
    ("turn", "i2"),  # corner id if the node was taken during a corner, else -1
    ("turn_progress", "f4"),  # 0 = corner start heading, 1 = corner finished (nan outside corners)
    ("low_info", "?"),  # plain-wall / white-corridor view: weak evidence
    ("detail", "f4"),
])


@dataclass
class RouteMap:
    length: float
    runs: list[str]
    nodes: np.ndarray  # NODE_DTYPE
    front: np.ndarray  # (N, D) float16 MegaLoc descriptors, front camera
    rear: np.ndarray | None  # (N, D) float16, rear camera (None if not recorded)
    jpeg: list[bytes]  # front keyframe images, for geometric verification
    turns: list[dict] = field(default_factory=list)  # id, direction, angle_deg, s_start, s_end
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.nodes)

    @property
    def s(self) -> np.ndarray:
        return self.nodes["s"]

    def image(self, i: int) -> np.ndarray:
        return cv2.imdecode(np.frombuffer(self.jpeg[i], np.uint8), cv2.IMREAD_COLOR)

    def front_f32(self) -> np.ndarray:
        if not hasattr(self, "_front32"):
            self._front32 = self.front.astype(np.float32)
        return self._front32

    def rear_f32(self) -> np.ndarray | None:
        if self.rear is None:
            return None
        if not hasattr(self, "_rear32"):
            self._rear32 = self.rear.astype(np.float32)
        return self._rear32

    def nodes_near(self, s: float, radius: float) -> np.ndarray:
        return np.flatnonzero(np.abs(self.s - s) <= radius)

    def without_run(self, *names: str) -> "RouteMap":
        """The map without some drives' keyframes (to test on those drives as if they were new)."""
        keep = ~np.isin(self.nodes["run"], [self.runs.index(n) for n in names])
        idx = np.flatnonzero(keep)
        return RouteMap(self.length, self.runs, self.nodes[keep], self.front[keep],
                        None if self.rear is None else self.rear[keep], [self.jpeg[i] for i in idx],
                        self.turns, dict(self.meta, excluded=list(names)))

    def turn_at(self, s: float) -> dict | None:
        for turn in self.turns:
            if turn["s_start"] - 1.0 <= s <= turn["s_end"] + 1.0:
                return turn
        return None

    def next_turn(self, s: float, until: float | None = None) -> dict | None:
        """First corner starting at or after s (and before `until`, if given)."""
        for turn in self.turns:
            if turn["s_start"] >= s and (until is None or turn["s_start"] < until):
                return turn
        return None

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".partial.h5")
        with h5py.File(tmp, "w") as f:
            f.attrs["length"] = self.length
            f.attrs["runs"] = json.dumps(self.runs)
            f.attrs["turns"] = json.dumps(self.turns)
            f.attrs["meta"] = json.dumps(self.meta)
            f.create_dataset("nodes", data=self.nodes)
            f.create_dataset("front", data=self.front.astype(np.float16), compression="gzip", compression_opts=1)
            if self.rear is not None:
                f.create_dataset("rear", data=self.rear.astype(np.float16), compression="gzip", compression_opts=1)
            jpeg = f.create_dataset("jpeg", (len(self.jpeg),), dtype=h5py.vlen_dtype(np.uint8))
            for i, data in enumerate(self.jpeg):
                jpeg[i] = np.frombuffer(data, np.uint8)
        tmp.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> "RouteMap":
        with h5py.File(path, "r") as f:
            return cls(
                length=float(f.attrs["length"]),
                runs=json.loads(f.attrs["runs"]),
                nodes=f["nodes"][:],
                front=f["front"][:],
                rear=f["rear"][:] if "rear" in f else None,
                jpeg=[bytes(x) for x in f["jpeg"][:]],
                turns=json.loads(f.attrs["turns"]),
                meta=json.loads(f.attrs["meta"]),
            )
