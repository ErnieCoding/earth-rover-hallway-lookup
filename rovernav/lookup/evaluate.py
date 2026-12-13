"""Score every target-lookup method on the same labelled runs.

Per run with the target (labels.json "positives"):
  hit          best-scoring frame within +/-2 s of the labelled frame
  peak         best score within +/-2 s of the label
  background   best score more than 10 s from the label (a different place)
  separation   peak / background (counts) or peak - background (similarity)
Runs without the target ("negatives") only contribute background. The two stationary clips face the same
doorway head-on ("same_place_other_viewpoint"): a method finds them if any frame clears the threshold.

One-threshold test: the threshold is calibrated on the target's own run, more than 10 s away from the
target, and then applied unchanged to every other run.

    python -m rovernav.lookup.evaluate
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .h5io import Run
from ..config import OUTPUTS_DIR

HIT_S, BACKGROUND_S = 2.0, 10.0
OUT = OUTPUTS_DIR / "lookup"


def load_counts(path: Path, column: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """run -> (elapsed seconds, score) sorted by frame."""
    rows = defaultdict(list)
    with path.open() as file:
        for row in csv.DictReader(file):
            rows[row["run"]].append((int(row["frame"]), float(row["elapsed_s"]), float(row[column])))
    out = {}
    for run, values in rows.items():
        values.sort()
        out[run] = (np.array([v[1] for v in values]), np.array([v[2] for v in values]))
    return out


def load_dir(folder: Path, column: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out = {}
    for path in sorted(folder.glob("*.csv")):
        out.update(load_counts(path, column))
    return out


def load_megaloc(out_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    target = np.load(out_dir / "target_descriptor.npy")
    scores = {}
    for path in sorted((out_dir / "megaloc_cache").glob("*.npy")):
        folder, _, stem = path.stem.partition("_")
        run = Run(Path("logs") / folder / f"{stem}.h5")
        scores[run.name] = (run.elapsed, np.load(path).astype(np.float32) @ target)
        run.close()
    return scores


def load_pipeline(out_dir: Path, min_similarity: float = 0.0) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Two-stage score: LightGlue inliers on MegaLoc-shortlisted frames that also clear the similarity gate."""
    scores = {}
    for path in sorted((out_dir / "shortlist").glob("*.csv")):
        rows = list(csv.DictReader(path.open()))
        folder, _, stem = path.stem.partition("_")
        run = Run(Path("logs") / folder / f"{stem}.h5")
        score = np.zeros(len(run))
        for row in rows:
            if float(row["similarity"]) >= min_similarity:
                score[int(row["frame"])] = float(row["inliers"])
        scores[run.name] = (run.elapsed, score)
        run.close()
    return scores


def evaluate(scores: dict, labels: dict, kind: str, threshold: float | None = None) -> dict:
    per_run, background_max = {}, []
    for run, gt in labels["positives"].items():
        if run not in scores:
            continue
        t, s = scores[run]
        gt_t = Run(Path("logs") / f"{run}.h5").elapsed[gt]
        near, far = np.abs(t - gt_t) <= HIT_S, np.abs(t - gt_t) > BACKGROUND_S
        best = int(np.argmax(s))
        peak, background = float(s[near].max()), float(s[far].max())
        per_run[run] = {
            "best_dt_s": round(float(t[best] - gt_t), 2),
            "hit": bool(abs(t[best] - gt_t) <= HIT_S),
            "peak": round(peak, 4),
            "background": round(background, 4),
            "separation": round(peak / max(background, 1.0), 2) if kind == "count" else round(peak - background, 4),
        }
        background_max.append(background)
    for run in labels["negatives"]:
        if run in scores:
            per_run[run] = {"max": round(float(scores[run][1].max()), 4)}
            background_max.append(float(scores[run][1].max()))

    # Threshold calibrated only on the target's own run, away from the target (never on the test runs)
    if threshold is None:
        target_frame = int(labels["target"].rpartition(":")[2])
        t, s = scores[labels["calibration"]]
        target_t = Run(Path("logs") / f"{labels['calibration']}.h5").elapsed[target_frame]
        threshold = float(s[np.abs(t - target_t) > BACKGROUND_S].max()) + (1.0 if kind == "count" else 0.01)

    viewpoint = {run: round(float(scores[run][1].max()), 4) for run in labels["same_place_other_viewpoint"] if run in scores}
    positives = [v for k, v in per_run.items() if k in labels["positives"]]
    false_runs = [k for k, v in per_run.items() if v.get("background", v.get("max", 0)) >= threshold]
    return {
        "runs": per_run,
        "hits": sum(v["hit"] for v in positives),
        "positives": len(positives),
        "weakest_peak": min(v["peak"] for v in positives),
        "strongest_background": max(background_max),
        "one_threshold_separates_all": min(v["peak"] for v in positives) > max(background_max),
        "calibrated_threshold": threshold,
        "recall_at_calibrated_threshold": sum(v["peak"] >= threshold for v in positives),
        "false_trigger_runs_at_calibrated_threshold": false_runs,
        "other_viewpoint_max": viewpoint,
        "other_viewpoint_found": sum(v >= threshold for v in viewpoint.values()),
        "median_separation": float(np.median([v["separation"] for v in positives])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", type=Path, default=Path(__file__).with_name("labels.json"))
    args = parser.parse_args()
    labels = json.loads(args.labels.read_text())
    ours = OUT / "megaloc_lightglue"
    methods = {
        "orb": (load_counts(OUT / "baselines/orb_scores.csv", "ransac_inliers"), "count", None),
        "sift": (load_counts(OUT / "baselines/sift_scores.csv", "ransac_inliers"), "count", None),
    }
    if (ours / "dense").exists():
        methods["lightglue"] = (load_dir(ours / "dense", "inliers"), "count", None)
    results = {name: evaluate(scores, labels, kind, thr) for name, (scores, kind, thr) in methods.items()}
    if (ours / "target_descriptor.npy").exists():
        results["megaloc"] = evaluate(load_megaloc(ours), labels, "similarity")
    if (ours / "shortlist").exists() and (ours / "calibration.json").exists():
        # Both stages calibrated on the target's own run: similarity gate (MegaLoc) + inlier threshold (LightGlue)
        inlier_threshold = json.loads((ours / "calibration.json").read_text())["threshold"]
        results["lightglue_on_shortlist"] = evaluate(load_pipeline(ours), labels, "count", inlier_threshold)
        results["megaloc_lightglue"] = evaluate(
            load_pipeline(ours, results["megaloc"]["calibrated_threshold"]), labels, "count", inlier_threshold)
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2))
    for name, r in results.items():
        print(f"{name:18s} hits {r['hits']}/{r['positives']}  weakest peak {r['weakest_peak']:8.3f}  "
              f"strongest background {r['strongest_background']:8.3f}  one threshold works: {r['one_threshold_separates_all']}  "
              f"calibrated thr {r['calibrated_threshold']}: recall {r['recall_at_calibrated_threshold']}/{r['positives']}, "
              f"false-trigger runs {len(r['false_trigger_runs_at_calibrated_threshold'])}  median sep {r['median_separation']:.2f}  "
              f"head-on clips found {r['other_viewpoint_found']}/2 {r['other_viewpoint_max']}")


if __name__ == "__main__":
    main()
