"""Traffic cones: drawn into recorded frames (to test robustness offline) and found in live ones.

Rendering puts a 3D cone on the floor in front of the rover and projects it with the front camera's
equidistant fisheye model (focal 535 px for 1024x576, camera ~0.15 m above the floor): orange body
with white reflective bands, a darker square base, shading across the body, slight blur and noise.

Detection is colour based (cone orange is rare indoors): HSV threshold, closed so the white bands
join the orange parts, small blobs dropped. The mask (0 = cone) is used to
  - drop keypoints on the cone before LightGlue matching (Verifier.features(image, mask)),
  - fill the cone from its surroundings before MegaLoc (inpaint), so the descriptor describes the place.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .verify import FOCAL_PX

CAMERA_HEIGHT_M = 0.15
HORIZON_FRAC = 0.40  # the corridor vanishing point sits ~230 px down a 576 px frame (camera tilted up)


@dataclass
class Cone:
    distance: float  # metres ahead of the camera
    lateral: float  # metres to the right
    height: float = 0.45
    base_radius: float = 0.12  # body radius at the bottom
    top_radius: float = 0.025
    brightness: float = 1.0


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
    base_color = np.array([10, 45, 150], np.float32) * cone.brightness

    # Body: silhouette edges at +-radius(height) perpendicular to the viewing direction
    levels = np.linspace(0.0, 1.0, 24)
    heights = floor_y - 0.03 - levels * (cone.height - 0.03)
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
    white = ((frac > 0.45) & (frac < 0.58)) | ((frac > 0.68) & (frac < 0.76))
    orange = np.array([20, 95, 235], np.float32)
    colour = np.where(white[:, None], np.array([215, 220, 225], np.float32), orange[None, :])
    colour = colour * (shade[:, None] * cone.brightness)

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


def random_cones(rng: np.random.Generator, count: int = 1, near: tuple = (1.0, 4.0),
                 lateral: tuple = (-0.8, 0.8)) -> list[Cone]:
    cones = []
    for _ in range(count):
        height = rng.choice([0.45, 0.70])
        cones.append(Cone(distance=rng.uniform(*near), lateral=rng.uniform(*lateral), height=height,
                          base_radius=0.12 if height < 0.5 else 0.17, brightness=rng.uniform(0.7, 1.05)))
    return sorted(cones, key=lambda c: -c.distance)  # draw far cones first


def add_cones(image: np.ndarray, rng: np.random.Generator, count: int = 1, **kw) -> tuple[np.ndarray, np.ndarray]:
    mask = np.zeros(image.shape[:2], np.uint8)
    for cone in random_cones(rng, count, **kw):
        image, m = draw_cone(image, cone, rng)
        mask |= m
    return image, mask


def _is_cone_shaped(blob: np.ndarray, x0: int, y0: int, frame_h: int, frame_w: int) -> bool:
    """A cone stands on the floor, narrows upwards and is 0.25-0.9 m tall for its distance. The orange
    doors and wall panels along the route fail at least one of these."""
    ys, xs = np.nonzero(blob)
    top, bottom = y0 + ys.min(), y0 + ys.max()
    left, right = x0 + xs.min(), x0 + xs.max()
    if top <= 2 or left <= 2 or right >= frame_w - 3:
        return False  # cut off by the frame: walls and doors, or a cone too far aside to matter
    if not 0.2 <= (right - left + 1) / (bottom - top + 1) <= 1.0:
        return False
    horizon = frame_h * HORIZON_FRAC
    scale = frame_w / 1024
    if bottom < horizon + 8 * scale:  # not touching the floor
        return False
    below = (bottom - horizon) / (FOCAL_PX * scale)
    distance = CAMERA_HEIGHT_M / np.tan(below)
    height_px = bottom - top
    lo = FOCAL_PX * scale * (np.arctan((0.25 - CAMERA_HEIGHT_M) / distance) + below)
    hi = FOCAL_PX * scale * (np.arctan((0.95 - CAMERA_HEIGHT_M) / distance) + below)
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


def detect_cones(image: np.ndarray, min_area: int = 150) -> np.ndarray:
    """255 where a cone (orange body + white bands + base) is likely, else 0."""
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv, (4, 130, 90), (22, 255, 255))
    orange = cv2.morphologyEx(orange, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # Join the white bands to the orange parts around them
    joined = cv2.morphologyEx(orange, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 41)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    keep = np.zeros_like(orange)
    for k in range(1, count):
        x0, y0, bw, bh, area = stats[k]
        if area < min_area:
            continue
        blob = labels[y0:y0 + bh, x0:x0 + bw] == k
        if _is_cone_shaped(blob, x0, y0, h, w):
            keep[y0:y0 + bh, x0:x0 + bw][blob] = 255
    if not keep.any():
        return keep
    return cv2.dilate(keep, np.ones((9, 9), np.uint8))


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
