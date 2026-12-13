"""How well does the depth-based free-space check separate a clear lane from a blocked one?

    python -m rovernav.experiments.obstacle_test --frames 150

clear       recorded corridor frames away from corners (the lane should be free)
cone_near   a synthetic cone in the lane 0.5-0.9 m ahead (should stop)
cone_far    a synthetic cone in the lane 2-4 m ahead (should not stop yet)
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
from ..vision.cones import Cone, draw_cone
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
    rows = {"clear": [], "cone_near": [], "cone_far": [], "corner": []}
    examples = []
    started = time.time()
    for k, i in enumerate(picks):
        image = route_map.image(int(i))
        r = free(image)
        rows["clear"].append({"node": int(i), "blocked": r.blocked, "fraction": r.lane_fraction,
                              "nearest": r.nearest_m})
        for kind, near in (("cone_near", (0.5, 0.9)), ("cone_far", (2.0, 4.0))):
            d = rng.uniform(*near)
            height = rng.choice([0.45, 0.70])
            cone = Cone(distance=d, lateral=rng.uniform(-0.1, 0.1), height=height,
                        base_radius=0.12 if height < 0.5 else 0.17, brightness=rng.uniform(0.7, 1.05))
            coned, _ = draw_cone(image, cone, rng)
            r = free(coned, keep_depth=k < 3)
            rows[kind].append({"node": int(i), "true_m": d, "blocked": r.blocked, "fraction": r.lane_fraction,
                               "nearest": r.nearest_m})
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
        if kind.startswith("cone"):
            found = [x for x in r if np.isfinite(x["nearest"])]
            if found:
                entry["distance_error_median_m"] = round(float(np.median([abs(x["nearest"] - x["true_m"]) for x in found])), 2)
        summary[kind] = entry
    print(json.dumps(summary, indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, default=float))
    if examples:
        cv2.imwrite(str(args.examples), cv2.resize(np.vstack(examples), (1024, 288 * len(examples))))


if __name__ == "__main__":
    main()
