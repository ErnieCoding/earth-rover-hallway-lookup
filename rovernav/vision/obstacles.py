"""Is the path just ahead blocked? Monocular depth compared with how the empty floor looks to it.

A depth model (Depth Anything V2 metric-indoor small: ~25M parameters, ~15 ms per frame on a laptop
GPU) gives a depth map. Its metric scale is unreliable for this camera (0.15 m above the floor; the
model learned from cameras at head height and overestimates the floor distance 2.5-6x), so the scale
is never used directly:

1. floor reference: the per-pixel median depth the model predicts on clear corridor frames (fitted
   once from the map keyframes, `python -m rovernav.vision.obstacles --fit`);
2. a pixel "stands up" from the floor when the model puts it much nearer than the empty floor there
   (ratio < `closer`), with a few such pixels stacked vertically;
3. the obstacle's distance comes from geometry, not from the depth model: the lowest standing pixel
   in a column is where the obstacle meets the floor, and the camera height plus the fisheye model
   (focal 535 px, horizon ~0.40 of the frame height) give the floor distance of that pixel;
4. blocked if enough columns inside the rover's lane (+-lane_half_width_m) meet the floor within
   check_m.

Alternatives worth knowing (see docs/how-it-works.md): newer metric depth models (Depth Anything 3,
Depth Pro, UniDepthV2, Metric3D v2, MoGe-2) are larger and slower but may need no floor reference;
open-vocabulary detectors (YOLO-World, Grounding DINO, OWLv2) find named objects; SAM 2 segments
them; comparing the live view with the map keyframe at the same place flags anything new; a small
time-of-flight sensor measures distance directly and is the most reliable option if hardware can be
added.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..config import OUTPUTS_DIR
from .cones import CAMERA_HEIGHT_M, HORIZON_FRAC
from .device import pick_device
from .verify import FOCAL_PX

MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
FLOOR_REFERENCE = OUTPUTS_DIR / "maps" / "floor_depth.npy"


@dataclass
class ObstacleResult:
    blocked: bool  # something occupies the lane within check_m
    nearest_m: float  # where the nearest thing in the lane (within look_m) meets the floor; inf if none
    lane_fraction: float  # share of lane columns with something standing within check_m
    left_m: float = float("nan")  # lateral extent of that nearest thing (metres, right positive)
    right_m: float = float("nan")
    depth: np.ndarray | None = None
    standing: np.ndarray | None = None


def floor_geometry(width: int, height: int, focal: float = FOCAL_PX, horizon_frac: float = HORIZON_FRAC):
    """Per pixel: floor point (lateral x, forward z in metres) seen there; inf above the horizon."""
    scale = width / 1024
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    du, dv = u - width / 2, v - height * horizon_frac
    theta = np.hypot(du, dv) / (focal * scale)
    phi = np.arctan2(dv, du)
    ray = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(ray[..., 1] > 1e-3, CAMERA_HEIGHT_M / ray[..., 1], np.inf)
    return t * ray[..., 0], t * ray[..., 2]


class FreeSpace:
    def __init__(self, device: str | None = None, model: str = MODEL, floor_reference: str | Path | None = FLOOR_REFERENCE,
                 check_m: float = 1.0, look_m: float = 2.5, lane_half_width_m: float = 0.3, closer: float = 0.6,
                 min_stack: int = 6, min_height_m: float = 0.12, min_fraction: float = 0.15, width: int = 512) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        self.torch = torch
        self.device = pick_device(device)
        self.processor = AutoImageProcessor.from_pretrained(model)
        self.model = AutoModelForDepthEstimation.from_pretrained(model).eval().to(self.device)
        self.check_m, self.look_m, self.lane, self.closer = check_m, look_m, lane_half_width_m, closer
        self.min_stack, self.min_fraction, self.width = min_stack, min_fraction, width
        self.min_height = min_height_m
        self.floor = np.load(floor_reference) if floor_reference and Path(floor_reference).exists() else None

    def depth(self, image: np.ndarray) -> np.ndarray:
        torch = self.torch
        h, w = image.shape[:2]
        size = (self.width, int(round(h * self.width / w)))
        rgb = cv2.cvtColor(cv2.resize(image, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            predicted = self.model(**inputs).predicted_depth
        depth = torch.nn.functional.interpolate(predicted[:, None], size=(size[1], size[0]), mode="bilinear",
                                                align_corners=False)[0, 0]
        return depth.float().cpu().numpy()

    def fit_floor(self, images, save: str | Path | None = FLOOR_REFERENCE) -> np.ndarray:
        """Median depth over clear corridor frames: how the empty floor looks to the model."""
        self.floor = np.median(np.stack([self.depth(im) for im in images]), axis=0).astype(np.float32)
        if save:
            Path(save).parent.mkdir(parents=True, exist_ok=True)
            np.save(save, self.floor)
        return self.floor

    def __call__(self, image: np.ndarray, keep_depth: bool = False) -> ObstacleResult:
        if self.floor is None:
            raise RuntimeError("No floor reference: run python -m rovernav.vision.obstacles --fit")
        depth = self.depth(image)
        h, w = depth.shape
        x, z = floor_geometry(w, h)
        below = np.isfinite(z)
        standing = below & (depth < self.closer * self.floor)
        # Ignore isolated pixels (reflections, stains): need min_stack standing pixels above each other
        kernel = np.ones((self.min_stack, 1), np.uint8)
        standing = cv2.erode(standing.astype(np.uint8), kernel, anchor=(0, self.min_stack - 1)) > 0
        rows = np.arange(h)[:, None]
        contact = np.where(standing, rows, -1).max(axis=0)  # lowest standing pixel per column
        cols = np.arange(w)
        has = contact >= 0
        cz = np.where(has, z[np.clip(contact, 0, h - 1), cols], np.inf)
        cx = np.where(has, x[np.clip(contact, 0, h - 1), cols], np.inf)
        # Something standing must rise min_height above where it meets the floor; flat patches of
        # floor that the model misjudges (patterned tiles, reflections) do not
        focal = FOCAL_PX * w / 1024
        with np.errstate(divide="ignore", invalid="ignore"):
            needed = np.ceil(focal * (np.arctan(CAMERA_HEIGHT_M / cz)
                                      - np.arctan((CAMERA_HEIGHT_M - self.min_height) / cz)))
        for c in np.flatnonzero(has & (cz <= self.look_m)):
            top = max(int(contact[c] - needed[c]) + 1, 0)
            if standing[top: contact[c] + 1, c].mean() < 0.7:
                has[c] = False
        cz = np.where(has, cz, np.inf)
        # Lane columns: their floor point at check_m distance is within the lane
        lane_row = np.argmin(np.abs(np.where(below, z, np.inf) - self.check_m), axis=0)
        in_lane = np.abs(x[lane_row, cols]) <= self.lane
        hit = has & (np.abs(cx) <= self.lane) & (cz <= self.look_m)
        fraction = float((hit & (cz <= self.check_m)).sum()) / max(int(in_lane.sum()), 1)
        nearest, left, right = float("inf"), float("nan"), float("nan")
        if hit.sum() >= 3:
            nearest = float(np.percentile(cz[hit], 20))
            # Its full width: neighbouring columns that meet the floor at about the same distance
            related = has & (np.abs(cz - nearest) <= 0.35)
            run = np.zeros(w, bool)
            for c in np.flatnonzero(hit & related):
                if run[c]:
                    continue
                a = b = c
                while a > 0 and related[a - 1]:
                    a -= 1
                while b < w - 1 and related[b + 1]:
                    b += 1
                run[a:b + 1] = True
            if run.any():
                left, right = float(cx[run].min()), float(cx[run].max())
        return ObstacleResult(fraction >= self.min_fraction, nearest, fraction, left, right,
                              depth if keep_depth else None, standing if keep_depth else None)


def clear_frames(route_map, rng: np.random.Generator, n: int, exclude: np.ndarray | None = None) -> np.ndarray:
    """Map keyframes on straight corridor stretches (no wall ahead)."""
    nodes = route_map.nodes
    ok = nodes["turn"] < 0
    for t in route_map.turns:
        ok &= ~((nodes["s"] > t["s_start"] - 4.0) & (nodes["s"] < t["s_end"] + 3.0))
    ok &= nodes["s"] < route_map.length - 4.0
    if exclude is not None:
        ok[exclude] = False
    idx = np.flatnonzero(ok)
    return rng.choice(idx, size=min(n, len(idx)), replace=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit the floor reference for the obstacle check from the map.")
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--map", type=Path, default=OUTPUTS_DIR / "maps" / "route_map.h5")
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--out", type=Path, default=FLOOR_REFERENCE)
    parser.add_argument("--device")
    args = parser.parse_args()
    from ..mapping.route_map import RouteMap

    route_map = RouteMap.load(args.map)
    free = FreeSpace(args.device, floor_reference=None)
    picks = clear_frames(route_map, np.random.default_rng(1), args.frames)
    free.fit_floor([route_map.image(int(i)) for i in picks], args.out)
    print(f"Floor reference from {len(picks)} frames -> {args.out}")


if __name__ == "__main__":
    main()
