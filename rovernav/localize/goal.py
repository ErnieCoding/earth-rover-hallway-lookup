"""Find where a goal photo was taken on the route, or say that it cannot be told apart.

Look-alike corridors are the main risk: several white hallways give similar global descriptors.
One photo has no time context, so the decision combines independent checks:

1. Retrieval: MegaLoc similarity of the photo to every map keyframe.
2. Places, not frames: shortlisted keyframes within `cluster_m` of each other along the route are one
   candidate place, so twenty near-duplicates of one spot cannot crowd out the real alternative.
3. Geometry: each top candidate place is verified with keypoint matching + a fundamental-matrix fit.
4. Distinctiveness: if a second place at least `min_separation_m` away also verifies with at least
   `distinct_ratio` of the winner's inliers, the answer is "ambiguous", never a guess. Exception: a
   rival on the same straight segment (no corner in between) and within `same_segment_m` is the same
   corridor seen a few metres further on, where views are geometrically consistent by nature; the
   answer is then "ok" with a position range, and the arrival step finds the exact spot by watching
   the match peak as the rover approaches.
5. Support: how many independent drives agree on the place (a real place is recognised in several
   drives; a coincidental match usually comes from one). Strong support lowers the inlier minimum.

Leave-one-drive-out on 429 goal photos (experiments/goal_eval.py): 99.5% within 3 m by retrieval
alone; with all checks 97% answered correctly, the rest marked ambiguous or not found.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass
class GoalConfig:
    top_nodes: int = 80
    cluster_m: float = 3.0
    verify_places: int = 4
    verify_per_place: int = 2
    min_similarity: float = 0.30
    min_inliers: int = 34
    distinct_ratio: float = 0.6
    min_separation_m: float = 6.0
    same_segment_m: float = 15.0
    # With this many drives agreeing and this similarity, fewer inliers suffice (white walls give few)
    supported_runs: int = 3
    supported_similarity: float = 0.5
    supported_min_inliers: int = 15


@dataclass
class GoalResult:
    status: str  # "ok", "ambiguous" or "not_found"
    s: float = float("nan")  # metres along the route
    node: int = -1
    camera: str = "front"
    similarity: float = 0.0
    inliers: int = 0
    heading_deg: float = float("nan")  # goal view relative to the matched keyframe, + = goal faces further left
    support: int = 0
    s_range: tuple = (float("nan"), float("nan"))  # where along the route the goal may be
    candidates: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def candidate_places(sims: np.ndarray, s: np.ndarray, runs: np.ndarray, cfg: GoalConfig) -> list[dict]:
    """Group the most similar keyframes into places along the route."""
    order = np.argsort(-sims)[: cfg.top_nodes]
    places: list[dict] = []
    for i in order:
        for place in places:
            if abs(s[i] - place["s"]) <= cfg.cluster_m:
                place["nodes"].append(int(i))
                break
        else:
            places.append({"s": float(s[i]), "nodes": [int(i)]})
    for place in places:
        nodes = np.array(place["nodes"])
        place["similarity"] = float(sims[nodes].max())
        place["support"] = int(len(set(runs[nodes][sims[nodes] >= cfg.min_similarity].tolist())))
        strong = nodes[sims[nodes] >= place["similarity"] - 0.05]
        weights = np.maximum(sims[strong], 1e-3)
        place["s"] = float(np.sum(s[strong] * weights) / np.sum(weights))
    places.sort(key=lambda p: -p["similarity"])
    return places


def passes(place: dict, cfg: GoalConfig) -> bool:
    if place.get("inliers", -1) < 0 or place["similarity"] < cfg.min_similarity:
        return False
    if place["inliers"] >= cfg.min_inliers:
        return True
    return (place["support"] >= cfg.supported_runs and place["similarity"] >= cfg.supported_similarity
            and place["inliers"] >= cfg.supported_min_inliers)


def decide(places: list[dict], cfg: GoalConfig, segment_of=None) -> tuple[str, dict | None, tuple]:
    """Pick the winning place from verified candidates, or report ambiguity.

    segment_of(s) -> segment id (number of corners before s); rivals on the same segment within
    cfg.same_segment_m widen the position range instead of making the answer ambiguous.
    """
    verified = [p for p in places if p.get("inliers", -1) >= 0]
    if not verified:
        return "not_found", None, (float("nan"),) * 2
    best = max(verified, key=lambda p: (p["inliers"], p["similarity"]))
    if not passes(best, cfg):
        return "not_found", best, (float("nan"),) * 2
    low = high = best["s"]
    for other in verified:
        if other is best or abs(other["s"] - best["s"]) < cfg.min_separation_m:
            continue
        if passes(other, cfg) and other["inliers"] >= cfg.distinct_ratio * best["inliers"]:
            same_corridor = (segment_of is not None and segment_of(other["s"]) == segment_of(best["s"])
                             and abs(other["s"] - best["s"]) <= cfg.same_segment_m)
            if not same_corridor:
                return "ambiguous", best, (min(best["s"], other["s"]), max(best["s"], other["s"]))
            low, high = min(low, other["s"]), max(high, other["s"])
    return "ok", best, (low, high)


def locate_goal(image: np.ndarray, route_map, megaloc, verifier, cfg: GoalConfig | None = None,
                mask: np.ndarray | None = None, descriptor: np.ndarray | None = None,
                exclude_run: int | None = None, node_features=None) -> GoalResult:
    """Route position of a goal photo (BGR, front camera). `mask` hides pixels (e.g. a cone) from
    keypoint matching; `exclude_run` ignores one drive's keyframes (leave-one-out evaluation);
    `node_features(i)` may serve cached keypoints of map keyframe i."""
    cfg = cfg or GoalConfig()
    q = descriptor if descriptor is not None else megaloc([image])[0]
    nodes = route_map.nodes
    keep = np.ones(len(nodes), bool) if exclude_run is None else nodes["run"] != exclude_run
    sims = np.where(keep, route_map.front_f32() @ q, -1.0)
    places = candidate_places(sims, nodes["s"], nodes["run"], cfg)

    goal_feats = verifier.features(image, mask)
    features_of = node_features or (lambda i: verifier.features(route_map.image(i)))
    for place in places[: cfg.verify_places]:
        picked, seen_runs = [], set()
        for i in place["nodes"]:  # the best keyframe of different drives first
            if nodes["run"][i] not in seen_runs:
                picked.append(i)
                seen_runs.add(nodes["run"][i])
            if len(picked) == cfg.verify_per_place:
                break
        best = {"inliers": -1}
        for i in picked:
            m = verifier.match(goal_feats, features_of(i))
            if m.inliers > best["inliers"]:
                best = {"inliers": m.inliers, "node": i, "heading_deg": -m.heading_deg()}
        place.update(best)

    segment_of = lambda pos: sum(t["s_start"] <= pos for t in route_map.turns)
    status, best, s_range = decide(places, cfg, segment_of)
    summary = [{k: p[k] for k in ("s", "similarity", "support", "inliers") if k in p} for p in places[: cfg.verify_places]]
    if best is None:
        return GoalResult("not_found", candidates=summary)
    return GoalResult(status, best["s"], best.get("node", best["nodes"][0]), "front", best["similarity"],
                      best.get("inliers", 0), best.get("heading_deg", float("nan")), best["support"],
                      tuple(s_range), summary)
