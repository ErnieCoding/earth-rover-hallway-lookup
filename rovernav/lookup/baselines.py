"""Two classical keypoint baselines, scored on every frame of every run.

ORB: 1200 ORB points (FAST threshold 10), Hamming kNN, Lowe ratio 0.75,
homography RANSAC (5 px); score = RANSAC inliers.
SIFT: full-resolution SIFT (contrast threshold 0.02), ratio 0.75, one-to-one
matching (each frame keypoint used once, closest kept), homography RANSAC; score = inliers.

    python -m rovernav.lookup.baselines --target logs/short/run_1.h5:289 --runs logs/full/*.h5 logs/short/*.h5
"""

from __future__ import annotations

import argparse
import csv
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from .h5io import Run, parse_target
from .power import require_ac
from ..config import OUTPUTS_DIR

RATIO = 0.75
RANSAC_PX = 5.0


def make_detector(method: str) -> tuple[cv2.Feature2D, int]:
    if method == "orb":
        return cv2.ORB_create(nfeatures=1200, fastThreshold=10), cv2.NORM_HAMMING
    if method == "sift":
        return cv2.SIFT_create(contrastThreshold=0.02), cv2.NORM_L2
    raise ValueError(method)


def match_score(method: str, target_kp, target_desc, keypoints, descriptors, norm) -> tuple[int, int, list]:
    """Return (ratio-test matches, RANSAC inliers, inlier match list)."""
    if descriptors is None or len(keypoints) < 2:
        return 0, 0, []
    pairs = cv2.BFMatcher(norm).knnMatch(target_desc, descriptors, k=2)
    good = [a for a, b in (p for p in pairs if len(p) == 2) if a.distance < RATIO * b.distance]
    if method == "sift":
        # v3 fix: a frame keypoint may be used by only one target point (keep the closest)
        best: dict[int, cv2.DMatch] = {}
        for match in good:
            if match.trainIdx not in best or match.distance < best[match.trainIdx].distance:
                best[match.trainIdx] = match
        good = list(best.values())
    if len(good) < 4:
        return len(good), 0, []
    src = np.float32([target_kp[m.queryIdx].pt for m in good])
    dst = np.float32([keypoints[m.trainIdx].pt for m in good])
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, RANSAC_PX)
    if mask is None:
        return len(good), 0, []
    inliers = [m for m, keep in zip(good, mask.ravel()) if keep]
    return len(good), len(inliers), inliers


def _score_chunk(args, method: str, target_spec: str) -> list[tuple]:
    path, indices = args
    cv2.setNumThreads(1)
    detector, norm = make_detector(method)
    target_path, target_index = parse_target(target_spec)
    target = cv2.cvtColor(Run(target_path).front(target_index), cv2.COLOR_BGR2GRAY)
    target_kp, target_desc = detector.detectAndCompute(target, None)
    run = Run(path)
    rows = []
    for index in indices:
        start = time.perf_counter()
        gray = cv2.cvtColor(run.front(index), cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = detector.detectAndCompute(gray, None)
        n_good, n_inliers, _ = match_score(method, target_kp, target_desc, keypoints, descriptors, norm)
        ms = (time.perf_counter() - start) * 1000
        rows.append((run.name, index, round(float(run.elapsed[index]), 3), len(keypoints), n_good, n_inliers, round(ms, 1)))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", default="logs/short/run_1.h5:289")
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", default=["orb", "sift"])
    parser.add_argument("--out", type=Path, default=OUTPUTS_DIR / "lookup" / "baselines")
    parser.add_argument("--workers", type=int, default=4, help="CPU processes (keep low on laptops)")
    parser.add_argument("--allow-battery", action="store_true")
    args = parser.parse_args()
    require_ac(args.allow_battery)
    args.out.mkdir(parents=True, exist_ok=True)

    chunks = []
    for path in args.runs:
        run = Run(path)
        for start in range(0, len(run), 50):
            chunks.append((str(path), list(range(start, min(start + 50, len(run))))))
        run.close()

    for method in args.methods:
        started = time.time()
        with Pool(args.workers) as pool:
            results = pool.map(partial(_score_chunk, method=method, target_spec=args.target), chunks)
        out = args.out / f"{method}_scores.csv"
        with out.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["run", "frame", "elapsed_s", "keypoints", "ratio_matches", "ransac_inliers", "ms"])
            for rows in results:
                writer.writerows(rows)
        print(f"{method}: {sum(len(r) for r in results)} frames in {time.time() - started:.0f} s -> {out}")


if __name__ == "__main__":
    main()
