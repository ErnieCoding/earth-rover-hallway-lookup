"""Where along the route was this photo taken?

    python -m rovernav.localize.find_goal --goal photo.jpg
    python -m rovernav.localize.find_goal --goal logs/short/run_1.h5:289

Prints the route position (metres from the start), the decision (ok / ambiguous / not_found) with
the evidence, and saves a picture: the goal photo beside the matched map keyframe with the verified
keypoint matches drawn between them (outputs/goal/<name>.jpg).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ..config import OUTPUTS_DIR
from ..data.runs import load_image
from ..mapping.route_map import RouteMap
from ..vision.megaloc import MegaLoc
from ..vision.verify import Verifier
from .goal import locate_goal


def draw(goal: np.ndarray, keyframe: np.ndarray, match, title: str) -> np.ndarray:
    h = 432
    a = cv2.resize(goal, (int(goal.shape[1] * h / goal.shape[0]), h))
    b = cv2.resize(keyframe, (int(keyframe.shape[1] * h / keyframe.shape[0]), h))
    canvas = np.hstack([a, b])
    sa, sb = h / goal.shape[0], h / keyframe.shape[0]
    rng = np.random.default_rng(0)
    for k in rng.permutation(len(match.points0))[:150]:
        p = tuple(int(v) for v in match.points0[k] * sa)
        q = (int(match.points1[k][0] * sb) + a.shape[1], int(match.points1[k][1] * sb))
        cv2.line(canvas, p, q, (80, 220, 80), 1, cv2.LINE_AA)
    cv2.putText(canvas, title, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(canvas, title, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 1, cv2.LINE_AA)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--goal", required=True, help="image file or 'run.h5:frame'")
    parser.add_argument("--map", type=Path, default=OUTPUTS_DIR / "maps" / "route_map.h5")
    parser.add_argument("--mask-cones", action="store_true", help="ignore traffic cones in the photo")
    parser.add_argument("--out", type=Path, default=OUTPUTS_DIR / "goal")
    parser.add_argument("--device")
    args = parser.parse_args()
    route_map = RouteMap.load(args.map)
    megaloc, verifier = MegaLoc(args.device), Verifier(device=args.device)
    image = load_image(args.goal)
    mask = None
    if args.mask_cones:
        from ..vision.cones import keep_mask, remove_cones

        mask = keep_mask(image)
        image = remove_cones(image)
    result = locate_goal(image, route_map, megaloc, verifier, mask=mask)
    print(json.dumps(result.to_dict(), indent=1, default=float))
    if result.node >= 0:
        keyframe = route_map.image(result.node)
        match = verifier.match(verifier.features(image, mask), verifier.features(keyframe))
        title = f"{result.status}: s = {result.s:.1f} m, {match.inliers} inliers, sim {result.similarity:.2f}"
        args.out.mkdir(parents=True, exist_ok=True)
        name = Path(args.goal.replace(":", "_")).stem
        path = args.out / f"{name}.jpg"
        cv2.imwrite(str(path), draw(image, keyframe, match, title))
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
