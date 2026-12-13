"""Leave-one-drive-out evaluation of goal lookup: can a photo from one drive be placed on a map
built from the other drives?

    python -m rovernav.experiments.goal_eval --map outputs/maps/route_map.h5 --spacing 2

Goals are the held-out drive's keyframes every `spacing` metres; ground truth is their route
position from odometry anchored at corners (independent of vision). Three variants are scored:
  retrieval  best MegaLoc keyframe, no checks
  verified   best place after geometric verification, no distinctiveness test
  full       verification + distinctiveness + thresholds (what navigation uses)
"Confident wrong" = answered "ok" but more than `tolerance` metres off: the failure that sends the
rover to the wrong corridor.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..config import OUTPUTS_DIR
from ..localize.goal import GoalConfig, locate_goal
from ..mapping.route_map import RouteMap


def pick_goals(route_map: RouteMap, run: int, spacing: float) -> list[int]:
    idx = np.flatnonzero(route_map.nodes["run"] == run)
    idx = idx[np.argsort(route_map.nodes["s"][idx])]
    goals, last = [], -1e9
    for i in idx:
        if route_map.nodes["s"][i] - last >= spacing:
            goals.append(int(i))
            last = route_map.nodes["s"][i]
    return goals


class FeatureCache:
    """Keypoints of map keyframes, computed once (each keyframe is matched against many goals)."""

    def __init__(self, verifier, route_map, size: int = 800) -> None:
        self.v, self.map, self.cache, self.size = verifier, route_map, {}, size

    def __call__(self, i: int):
        if i not in self.cache:
            if len(self.cache) >= self.size:
                self.cache.pop(next(iter(self.cache)))
            self.cache[i] = self.v.features(self.map.image(i))
        return self.cache[i]


def evaluate(route_map: RouteMap, megaloc, verifier, spacing: float, tolerance: float, cfg: GoalConfig,
             runs: list[int] | None = None, transform=None) -> tuple[list[dict], dict]:
    """transform(image, rng) -> (image, mask) lets experiments alter goals (e.g. add a cone)."""
    nodes = route_map.nodes
    rows = []
    rng = np.random.default_rng(0)
    cache = FeatureCache(verifier, route_map)
    for run in runs if runs is not None else range(len(route_map.runs)):
        for g in pick_goals(route_map, run, spacing):
            truth = float(nodes["s"][g])
            image, mask = route_map.image(g), None
            descriptor = route_map.front_f32()[g]
            if transform is not None:
                image, mask = transform(image, rng)
                descriptor = megaloc([image])[0]
            sims = np.where(nodes["run"] != run, route_map.front_f32() @ descriptor, -1.0)
            top = int(np.argmax(sims))
            result = locate_goal(image, route_map, megaloc, verifier, cfg, mask, descriptor,
                                 exclude_run=run, node_features=cache)
            verified = [p for p in result.candidates if "inliers" in p]
            best_verified = max(verified, key=lambda p: (p["inliers"], p["similarity"])) if verified else None
            rows.append({
                "run": route_map.runs[run], "node": g, "truth_s": truth, "low_info": bool(nodes["low_info"][g]),
                "in_turn": int(nodes["turn"][g]) >= 0,
                "retrieval_s": float(nodes["s"][top]), "retrieval_sim": float(sims[top]),
                "verified_s": best_verified["s"] if best_verified else float("nan"),
                "verified_inliers": best_verified["inliers"] if best_verified else 0,
                "status": result.status, "full_s": result.s, "inliers": result.inliers,
                "similarity": result.similarity, "support": result.support,
            })
    return rows, summarize(rows, tolerance)


def summarize(rows: list[dict], tolerance: float) -> dict:
    n = len(rows)
    err = lambda key: np.array([abs(r[key] - r["truth_s"]) for r in rows])
    out = {"goals": n}
    e = err("retrieval_s")
    out["retrieval"] = {"correct": float(np.mean(e <= tolerance)), "median_err_m": float(np.median(e))}
    e = err("verified_s")
    out["verified"] = {"correct": float(np.nanmean(e <= tolerance)), "median_err_m": float(np.nanmedian(e))}
    ok = np.array([r["status"] == "ok" for r in rows])
    amb = np.array([r["status"] == "ambiguous" for r in rows])
    e = err("full_s")
    good = ok & (e <= tolerance)
    wrong = ok & (e > tolerance)
    out["full"] = {
        "answered_ok": float(ok.mean()), "correct": float(good.mean()), "confident_wrong": float(wrong.mean()),
        "ambiguous": float(amb.mean()), "not_found": float(1 - ok.mean() - amb.mean()),
        "median_err_m_when_ok": float(np.median(e[ok])) if ok.any() else None,
        "precision_when_ok": float(good.sum() / max(ok.sum(), 1)),
    }
    low = np.array([r["low_info"] for r in rows])
    if low.any():
        out["full_low_info_goals"] = {"goals": int(low.sum()), "correct": float(good[low].mean()),
                                      "confident_wrong": float(wrong[low].mean())}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--map", type=Path, default=OUTPUTS_DIR / "maps" / "route_map.h5")
    parser.add_argument("--spacing", type=float, default=2.0)
    parser.add_argument("--tolerance", type=float, default=3.0)
    parser.add_argument("--out", type=Path, default=OUTPUTS_DIR / "eval" / "goal_eval.json")
    parser.add_argument("--device")
    args = parser.parse_args()
    from ..vision.megaloc import MegaLoc
    from ..vision.verify import Verifier

    route_map = RouteMap.load(args.map)
    megaloc, verifier = MegaLoc(args.device), Verifier(device=args.device)
    rows, summary = evaluate(route_map, megaloc, verifier, args.spacing, args.tolerance, GoalConfig())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
