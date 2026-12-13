"""Cones: drawn into recorded frames (to test robustness offline) and found in live ones.

The cones expected on the route are about as tall as the rover or a little taller (~0.2-0.4 m) and
red, yellow, green or blue (orange traffic cones are covered too).

Rendering puts a 3D cone on the floor in front of the rover and projects it with the front camera's
equidistant fisheye model (focal 535 px for 1024x576, camera ~0.15 m above the floor): coloured body,
optional white bands and square base, shading across the body, slight blur and noise.

Detection: strongly coloured blobs (one colour range at a time), each accepted only if it is shaped
like a cone standing on the floor: touching the floor below the horizon, narrowing upwards, as tall as
a 0.12-0.8 m object at the distance its floor contact implies, and not cut off by the frame edge. The
shape test is what rejects the route's orange doors, red chairs, blue bins and coloured signs.
The mask (0 = cone) is used to
  - drop keypoints on the cone before LightGlue matching (Verifier.features(image, mask)),
  - fill the cone from its surroundings before MegaLoc (inpaint), so the descriptor describes the place,
and cone_positions() gives where each cone stands (metres ahead and to the side).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .verify import FOCAL_PX

CAMERA_HEIGHT_M = 0.15
HORIZON_FRAC = 0.40  # the corridor vanishing point sits ~230 px down a 576 px frame (camera tilted up)


# BGR body colours for drawing, and HSV ranges (OpenCV hue 0-179) for finding them
COLOURS = {"red": (35, 30, 200), "yellow": (25, 205, 230), "green": (60, 160, 40), "blue": (190, 95, 25),
           "orange": (20, 95, 235)}
HSV_RANGES = {
    "red": [((0, 120, 70), (6, 255, 255)), ((168, 120, 70), (179, 255, 255))],
    "orange": [((7, 130, 90), (19, 255, 255))],
    "yellow": [((20, 110, 100), (34, 255, 255))],
    "green": [((40, 90, 50), (85, 255, 255))],
    "blue": [((96, 110, 50), (128, 255, 255))],
}


@dataclass
class Cone:
    distance: float  # metres ahead of the camera
    lateral: float  # metres to the right
    height: float = 0.3
    base_radius: float = 0.09  # body radius at the bottom
    top_radius: float = 0.02
    brightness: float = 1.0
    colour: str = "orange"
    bands: bool = True  # white reflective bands
    base: bool = True  # square base


def pixel_to_floor(u: np.ndarray, v: np.ndarray, width: int = 1024, height: int = 576,
                   focal: float = FOCAL_PX, horizon: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Floor point (lateral x, forward z; metres) seen at pixel (u, v); inf above the horizon."""
    cy = height * HORIZON_FRAC if horizon is None else horizon
    du, dv = np.asarray(u, float) - width / 2, np.asarray(v, float) - cy
    theta = np.hypot(du, dv) / (focal * width / 1024)
    phi = np.arctan2(dv, du)
    rx, ry, rz = np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(ry > 1e-3, CAMERA_HEIGHT_M / ry, np.inf)
    return t * rx, t * rz


def project(points: np.ndarray, width: int = 1024, height: int = 576, focal: float = FOCAL_PX,
            horizon: float | None = None) -> np.ndarray:
    """Camera coordinates (x right, y down, z forward; metres) to pixels, equidistant model."""
    cx, cy = width / 2, (height * HORIZON_FRAC if horizon is None else horizon)
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    theta = np.arctan2(np.hypot(x, y), z)
    phi = np.arctan2(y, x)
    r = focal * theta * width / 1024
    return np.c_[cx + r * np.cos(phi), cy + r * np.sin(phi)]


def draw_cone(image: np.ndarray, cone: Cone, rng: np.random.Generator | None = None,
              horizon: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Returns (image with the cone, mask with 255 where the cone is)."""
    rng = rng or np.random.default_rng()
    h, w = image.shape[:2]
    out = image.astype(np.float32)
    mask = np.zeros((h, w), np.uint8)
    floor_y = CAMERA_HEIGHT_M  # y is down
    z, x = cone.distance, cone.lateral

    # Square base (0.30 m wide, 0.03 m tall), dark orange
    half = cone.base_radius + 0.04
    corners = np.array([[x - half, floor_y, z - half], [x + half, floor_y, z - half],
                        [x + half, floor_y, z + half], [x - half, floor_y, z + half]])
    top_corners = corners - [0, 0.03, 0]
    base_poly = project(np.r_[corners, top_corners], w, h, horizon=horizon)
    hull = cv2.convexHull(base_poly.astype(np.float32)).astype(np.int32)
    base_layer = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(base_layer, hull, 255)
    body_colour = np.array(COLOURS[cone.colour], np.float32)
    base_color = body_colour * 0.6 * cone.brightness

    # Body: silhouette edges at +-radius(height) perpendicular to the viewing direction
    levels = np.linspace(0.0, 1.0, 24)
    lift = 0.03 if cone.base else 0.0
    heights = floor_y - lift - levels * (cone.height - lift)
    radii = cone.base_radius + (cone.top_radius - cone.base_radius) * levels
    view = np.array([x, 0.0, z]) / np.hypot(x, z)
    side = np.array([view[2], 0.0, -view[0]])  # horizontal, perpendicular to the view direction
    left = np.c_[x - radii * side[0], heights, z - radii * side[2]]
    right = np.c_[x + radii * side[0], heights, z + radii * side[2]]
    poly = project(np.r_[left, right[::-1]], w, h, horizon=horizon).astype(np.int32)
    body = np.zeros((h, w), np.uint8)
    cv2.fillPoly(body, [poly], 255)

    # Shading across the body (lit from one side) and white bands at fixed heights up the cone
    ys, xs = np.nonzero(body)
    if len(xs) == 0:
        return image.copy(), mask
    centre_px = project(np.array([[x, floor_y - cone.height / 2, z]]), w, h, horizon=horizon)[0]
    half_width = max(np.ptp(xs) / 2, 1)
    shade = 1.0 - 0.35 * np.clip((xs - centre_px[0]) / half_width, -1, 1) * rng.choice([-1, 1])
    level_px = project(np.c_[np.full(len(levels), x), heights, np.full(len(levels), z)], w, h, horizon=horizon)[:, 1]
    frac = np.interp(ys, level_px[::-1], levels[::-1])  # 0 at the bottom, 1 at the top
    white = (((frac > 0.45) & (frac < 0.58)) | ((frac > 0.68) & (frac < 0.76))) & cone.bands
    colour = np.where(white[:, None], np.array([215, 220, 225], np.float32), body_colour[None, :])
    colour = colour * (shade[:, None] * cone.brightness)

    if not cone.base:
        base_layer[:] = 0
    base_only = (base_layer > 0) & (body == 0)
    out[base_only] = base_color
    out[ys, xs] = colour
    mask[(base_layer > 0) | (body > 0)] = 255
    # Camera look: blur the cone edges into the scene, add sensor noise on the cone
    blurred = cv2.GaussianBlur(out, (0, 0), 1.0)
    edge = cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0
    out[edge] = blurred[edge]
    noise = rng.normal(0, 3.0, out.shape).astype(np.float32)
    out[mask > 0] += noise[mask > 0]
    return np.clip(out, 0, 255).astype(np.uint8), mask


def random_cone(rng: np.random.Generator, near: tuple = (1.0, 4.0), lateral: tuple = (-0.8, 0.8),
                height: tuple = (0.2, 0.4), colours: tuple = ("red", "yellow", "green", "blue")) -> Cone:
    """A cone like the ones expected: about rover height, red/yellow/green/blue, with or without
    bands and base."""
    h = rng.uniform(*height)
    return Cone(distance=rng.uniform(*near), lateral=rng.uniform(*lateral), height=h,
                base_radius=h * rng.uniform(0.28, 0.4), top_radius=h * rng.uniform(0.03, 0.08),
                brightness=rng.uniform(0.7, 1.05), colour=str(rng.choice(colours)),
                bands=bool(rng.random() < 0.5), base=bool(rng.random() < 0.5))


def random_cones(rng: np.random.Generator, count: int = 1, **kw) -> list[Cone]:
    return sorted((random_cone(rng, **kw) for _ in range(count)), key=lambda c: -c.distance)  # far first


def add_cones(image: np.ndarray, rng: np.random.Generator, count: int = 1, **kw) -> tuple[np.ndarray, np.ndarray]:
    mask = np.zeros(image.shape[:2], np.uint8)
    for cone in random_cones(rng, count, **kw):
        image, m = draw_cone(image, cone, rng)
        mask |= m
    return image, mask


def _is_cone_shaped(blob: np.ndarray, x0: int, y0: int, frame_h: int, frame_w: int) -> bool:
    """A cone stands on the floor, narrows upwards and is 0.12-0.8 m tall for its distance. Doors, wall
    panels, chairs, bins and signs along the route fail at least one of these."""
    ys, xs = np.nonzero(blob)
    top, bottom = y0 + ys.min(), y0 + ys.max()
    left, right = x0 + xs.min(), x0 + xs.max()
    if top <= 2 or left <= 2 or right >= frame_w - 3:
        return False  # cut off by the frame: walls and doors, or a cone too far aside to matter
    if not 0.2 <= (right - left + 1) / (bottom - top + 1) <= 1.6:  # tall traffic cones to squat ones with a base
        return False
    horizon = frame_h * HORIZON_FRAC
    scale = frame_w / 1024
    if bottom < horizon + 8 * scale:  # not touching the floor
        return False
    below = (bottom - horizon) / (FOCAL_PX * scale)
    distance = CAMERA_HEIGHT_M / np.tan(below)
    height_px = bottom - top
    lo = FOCAL_PX * scale * (np.arctan((0.12 - CAMERA_HEIGHT_M) / distance) + below)
    hi = FOCAL_PX * scale * (np.arctan((0.8 - CAMERA_HEIGHT_M) / distance) + below)
    if not (0.6 * lo <= height_px <= 1.3 * hi):
        return False
    rows = np.arange(ys.min(), ys.max() + 1)
    widths = np.array([np.count_nonzero(blob[r]) for r in rows])
    n = len(widths)
    if n < 8:
        return True  # too small to judge the shape
    upper = np.median(widths[n // 8: n // 3])
    lower = np.median(widths[n // 2: 7 * n // 8])
    return upper <= 0.75 * lower


def _blobs(image: np.ndarray, min_area: int = 150):
    """(colour, blob mask in its bounding box, x0, y0) for every cone-shaped coloured blob."""
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    for name, ranges in HSV_RANGES.items():
        colour = np.zeros((h, w), np.uint8)
        for lo, hi in ranges:
            colour |= cv2.inRange(hsv, lo, hi)
        colour = cv2.morphologyEx(colour, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        if cv2.countNonZero(colour) < min_area:
            continue
        # Join white bands to the coloured parts around them
        joined = cv2.morphologyEx(colour, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 41)))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
        for k in range(1, count):
            x0, y0, bw, bh, area = stats[k]
            if area < min_area:
                continue
            blob = labels[y0:y0 + bh, x0:x0 + bw] == k
            if _is_cone_shaped(blob, x0, y0, h, w):
                yield name, blob, x0, y0


def find_cones(image: np.ndarray, min_area: int = 150) -> list[dict]:
    """Every cone-shaped coloured blob: colour, where it stands (metres ahead = distance, metres to
    the right = lateral, from where it meets the floor), pixel box, and its pixel mask in that box."""
    h, w = image.shape[:2]
    found = []
    for name, blob, x0, y0 in _blobs(image, min_area):
        ys, xs = np.nonzero(blob)
        bottom = ys.max()
        u = x0 + float(np.median(xs[ys >= bottom - 3]))
        x, z = pixel_to_floor(u, y0 + bottom + 0.5, w, h)
        metres_per_px = float(z) / (FOCAL_PX * w / 1024)  # near the image centre
        found.append({"colour": name, "distance": float(z), "lateral": float(x),
                      "width_m": blob.shape[1] * metres_per_px, "height_m": blob.shape[0] * metres_per_px,
                      "box": (int(x0), int(y0), int(blob.shape[1]), int(blob.shape[0])), "blob": blob})
    return sorted(found, key=lambda c: c["distance"])


def cone_mask(cones: list[dict], shape: tuple) -> np.ndarray:
    """255 over the given cones (from find_cones), slightly grown, else 0."""
    mask = np.zeros(shape[:2], np.uint8)
    for c in cones:
        x0, y0, bw, bh = c["box"]
        mask[y0:y0 + bh, x0:x0 + bw][c["blob"]] = 255
    return cv2.dilate(mask, np.ones((9, 9), np.uint8)) if mask.any() else mask


def detect_cones(image: np.ndarray, min_area: int = 150) -> np.ndarray:
    """255 where a cone is likely, else 0."""
    return cone_mask(find_cones(image, min_area), image.shape)


def cone_positions(image: np.ndarray) -> list[dict]:
    """find_cones without the pixel masks."""
    return [{k: v for k, v in c.items() if k != "blob"} for c in find_cones(image)]


class KnownBlobs:
    """Cone-like things that were already there when the route was recorded (a blue bin, an orange
    door): the same colour at the same spot in the map keyframes. They belong to the place, so they
    are neither masked nor avoided. Cones that appear only later are never in the map.

    Built once per map (~1 min) and cached next to it.
    """

    def __init__(self, route_map, cache: str | Path | None = None) -> None:
        import json

        self.map = route_map
        path = Path(cache) if cache else None
        if path is not None and path.exists():
            rows = json.loads(path.read_text())
        else:
            rows = []
            for i in range(len(route_map)):
                for c in cone_positions(route_map.image(i)):
                    rows.append([i, c["colour"], c["distance"], c["lateral"], c["height_m"]])
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(rows))
        self.rows = rows
        s = route_map.nodes["s"]
        self.node = np.array([r[0] for r in rows], int)
        self.colour = np.array([r[1] for r in rows])
        self.where = np.array([s[r[0]] + r[2] for r in rows]) if rows else np.zeros(0)  # along the route
        self.lateral = np.array([r[3] for r in rows]) if rows else np.zeros(0)
        self.height = np.array([r[4] for r in rows]) if rows else np.zeros(0)

    def is_known(self, s: float, cone: dict, window_m: float = 2.5, min_frames: int = 2) -> bool:
        """Did map keyframes near route position s see the same colour at the same spot?"""
        if not len(self.rows) or not np.isfinite(s):
            return False
        near = np.abs(self.map.nodes["s"][self.node] - s) <= window_m
        same = (near & (self.colour == cone["colour"]) & (np.abs(self.where - (s + cone["distance"])) <= 1.0)
                & (np.abs(self.lateral - cone["lateral"]) <= 0.4)
                & (np.abs(np.log(np.maximum(self.height, 1e-3) / max(cone.get("height_m", 0.3), 1e-3))) <= 0.3))
        return int(same.sum()) >= min_frames

    def new_only(self, s: float, cones: list[dict]) -> list[dict]:
        return [c for c in cones if not self.is_known(s, c)]


def keep_mask(image: np.ndarray) -> np.ndarray | None:
    """Mask for Verifier.features: 0 on detected cones, 255 elsewhere (None if no cone)."""
    cones = detect_cones(image)
    return None if not cones.any() else cv2.bitwise_not(cones)


def remove_cones(image: np.ndarray, cones: np.ndarray | None = None) -> np.ndarray:
    """Fill detected cones from their surroundings (for global descriptors)."""
    cones = detect_cones(image) if cones is None else cones
    if not cones.any():
        return image
    small = cv2.resize(image, (image.shape[1] // 2, image.shape[0] // 2), interpolation=cv2.INTER_AREA)
    small_mask = cv2.resize(cones, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    filled = cv2.inpaint(small, small_mask, 7, cv2.INPAINT_TELEA)
    filled = cv2.resize(filled, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    out = image.copy()
    out[cones > 0] = filled[cones > 0]
    return out
