"""Do cones that were not there when the route was recorded break place recognition?

    python -m rovernav.experiments.cone_test --spacing 8

Synthetic cones (rovernav.vision.cones: about rover height, red/yellow/green/blue) are drawn into
held-out frames; the map stays cone-free. "clean+handled" runs the cone handling on frames without
cones: it should change nothing (it shows what the handling costs when there are no cones).
Two tests, each with and without cone handling (detect -> inpaint for MegaLoc, mask for LightGlue):

retrieval   MegaLoc alone, as the route filter uses it on live frames: is the most similar keyframe
            of another drive within 3 m?
goal        the full goal lookup (retrieval + verification + checks) on a goal photo with cones.

Cone placements: "cone" = 1-2 cones 1-4 m ahead, "near" = one cone 0.6-1.5 m ahead (large occlusion).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..config import OUTPUTS_DIR
from ..localize.goal import GoalConfig
from ..mapping.route_map import RouteMap
from ..vision.cones import add_cones, detect_cones, keep_mask, remove_cones
from ..vision.megaloc import MegaLoc
from ..vision.verify import Verifier
from .goal_eval import evaluate


def placement(kind: str):
    if kind == "cone":
        return lambda image, rng: add_cones(image, rng, count=int(rng.integers(1, 3)))
    if kind == "near":
        return lambda image, rng: add_cones(image, rng, count=1, near=(0.6, 1.5), lateral=(-0.4, 0.4))
    raise ValueError(kind)


def make_transform(kind: str | None, handle: bool):
    """transform(image, rng) -> (image, keypoint mask) for goal_eval.evaluate."""
    def transform(image, rng):
        if kind is not None:
            image, _ = placement(kind)(image, rng)
        if not handle:
            return image, None
        cones = detect_cones(image)
        if not cones.any():
            return image, None
        return remove_cones(image, cones), keep_mask(image)
    return transform


def retrieval_test(route_map: RouteMap, megaloc, kinds, n: int = 400, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    nodes = route_map.nodes
    picks = rng.choice(len(nodes), size=min(n, len(nodes)), replace=False)
    front = route_map.front_f32()
    out = {}
    for kind in [None, *kinds]:
        for handle in [False, True]:
            local = np.random.default_rng(seed + 1)
            errors, detected = [], 0
            batch, idx = [], []
            for i in picks:
                image = route_map.image(int(i))
                if kind is not None:
                    image, _ = placement(kind)(image, local)
                if handle:
                    cones = detect_cones(image)
                    detected += bool(cones.any())
                    image = remove_cones(image, cones)
                batch.append(image)
                idx.append(int(i))
            descs = megaloc(batch)
            for i, d in zip(idx, descs):
                sims = np.where(nodes["run"] != nodes["run"][i], front @ d, -1.0)
                errors.append(abs(float(nodes["s"][int(np.argmax(sims))] - nodes["s"][i])))
            e = np.array(errors)
            name = f"{kind or 'clean'}{'+handled' if handle else ''}"
            out[name] = {"within_3m": round(float(np.mean(e <= 3)), 4), "median_err_m": round(float(np.median(e)), 2),
                         "detected": round(detected / len(idx), 3) if handle else None}
            print("retrieval", name, out[name], flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--map", type=Path, default=OUTPUTS_DIR / "maps" / "route_map.h5")
    parser.add_argument("--spacing", type=float, default=8.0, help="goal spacing per drive (m)")
    parser.add_argument("--retrieval-frames", type=int, default=400)
    parser.add_argument("--kinds", nargs="+", default=["cone", "near"])
    parser.add_argument("--out", type=Path, default=OUTPUTS_DIR / "eval" / "cone_test.json")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    route_map = RouteMap.load(args.map)
    megaloc, verifier = MegaLoc(args.device), Verifier(device=args.device)
    results = {"retrieval": retrieval_test(route_map, megaloc, args.kinds, args.retrieval_frames), "goal": {}}
    for kind in [None, *args.kinds]:
        for handle in [False, True]:
            name = f"{kind or 'clean'}{'+handled' if handle else ''}"
            _, summary = evaluate(route_map, megaloc, verifier, args.spacing, 3.0, GoalConfig(),
                                  transform=make_transform(kind, handle))
            results["goal"][name] = summary
            print("goal", name, json.dumps(summary), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
