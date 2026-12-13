"""How well does the depth-based free-space check separate a clear lane from a blocked one?

    python -m rovernav.experiments.obstacle_test --frames 150

clear       recorded corridor frames away from corners (the lane should be free)
cone_near   a synthetic cone (rover height, red/yellow/green/blue) in the lane 0.5-0.9 m ahead
cone_mid    the same 1-2 m ahead (the range where the rover slows down and decides to step around)
cone_far    the same 3-4.5 m ahead (beyond the 2.5 m look-ahead: should not be reported yet)
corner      frames at a corner's start, facing the end wall (reported, distance unknown)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from ..config import OUTPUTS_DIR
from ..mapping.route_map import RouteMap
from ..vision.cones import draw_cone, random_cone
from ..vision.obstacles import FreeSpace, clear_frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--map", type=Path, default=OUTPUTS_DIR / "maps" / "route_map.h5")
    parser.add_argument("--frames", type=int, default=150)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", type=Path, default=OUTPUTS_DIR / "eval" / "obstacle_test.json")
    parser.add_argument("--examples", type=Path, default=OUTPUTS_DIR / "eval" / "obstacle_examples.jpg")
    args = parser.parse_args()
    route_map = RouteMap.load(args.map)
    free = FreeSpace(device=args.device, floor_reference=None)
    rng = np.random.default_rng(0)
    # The floor reference is fitted on other frames than the ones tested
    reference = clear_frames(route_map, np.random.default_rng(1), 200)
    free.fit_floor([route_map.image(int(i)) for i in reference], save=None)
    picks = clear_frames(route_map, rng, args.frames, exclude=reference)
    rows = {"clear": [], "cone_near": [], "cone_mid": [], "cone_far": [], "corner": []}
    examples = []
    started = time.time()
    for k, i in enumerate(picks):
        image = route_map.image(int(i))
        r = free(image)
        rows["clear"].append({"node": int(i), "blocked": r.blocked, "fraction": r.lane_fraction,
                              "nearest": r.nearest_m})
        for kind, near in (("cone_near", (0.5, 0.9)), ("cone_mid", (1.0, 2.0)), ("cone_far", (3.0, 4.5))):
            cone = random_cone(rng, near=near, lateral=(-0.1, 0.1))
            d = cone.distance
            coned, _ = draw_cone(image, cone, rng)
            r = free(coned, keep_depth=k < 3)
            rows[kind].append({"node": int(i), "true_m": d, "blocked": r.blocked, "fraction": r.lane_fraction,
                               "nearest": r.nearest_m, "left": r.left_m, "right": r.right_m,
                               "true_left": cone.lateral - cone.base_radius, "true_right": cone.lateral + cone.base_radius})
            if k < 3 and r.depth is not None:
                vis = cv2.applyColorMap(np.clip(255 - r.depth / 6.0 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
                vis[r.standing] = (vis[r.standing] * 0.4 + np.array([255, 255, 255]) * 0.6).astype(np.uint8)
                vis = cv2.resize(vis, (coned.shape[1], coned.shape[0]))
                label = f"{kind} {d:.2f} m: blocked={r.blocked} nearest={r.nearest_m:.2f}"
                cv2.putText(coned, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                examples.append(np.hstack([coned, vis]))
    per_frame = (time.time() - started) / (3 * len(picks))
    nodes = route_map.nodes
    for t in route_map.turns:
        near = np.flatnonzero((nodes["s"] > t["s_start"] - 0.8) & (nodes["s"] <= t["s_start"]) & (nodes["turn"] < 0))
        for i in near[:10]:
            r = free(route_map.image(int(i)))
            rows["corner"].append({"node": int(i), "turn": t["id"], "blocked": r.blocked, "fraction": r.lane_fraction,
                                   "nearest": r.nearest_m})
    summary = {"seconds_per_frame": round(per_frame, 3)}
    for kind, r in rows.items():
        if not r:
            continue
        blocked = np.array([x["blocked"] for x in r])
        entry = {"frames": len(r), "blocked_rate": round(float(blocked.mean()), 3)}
        seen = np.array([np.isfinite(x["nearest"]) for x in r])
        entry["seen_within_look_m"] = round(float(seen.mean()), 3)
        entry["within_1_4m"] = round(float(np.mean([x["nearest"] <= 1.4 for x in r])), 3)
        if kind.startswith("cone"):
            found = [x for x in r if np.isfinite(x["nearest"])]
            if found:
                entry["distance_error_median_m"] = round(float(np.median([abs(x["nearest"] - x["true_m"]) for x in found])), 2)
                sides = [max(abs(x["left"] - x["true_left"]), abs(x["right"] - x["true_right"])) for x in found
                         if np.isfinite(x["left"])]
                if sides:
                    entry["side_error_median_m"] = round(float(np.median(sides)), 2)
        summary[kind] = entry
    print(json.dumps(summary, indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, default=float))
    if examples:
        cv2.imwrite(str(args.examples), cv2.resize(np.vstack(examples), (1024, 288 * len(examples))))


if __name__ == "__main__":
    main()
