"""Target image in, matching frames out: MegaLoc shortlist + ALIKED/LightGlue verification.

1. Index: one MegaLoc descriptor (8448 numbers) per front frame of every run, cached on disk.
2. Shortlist: cosine similarity of the target descriptor to every frame; keep the top K per run.
3. Verify: ALIKED keypoints + LightGlue matching + MAGSAC++ epipolar check on the shortlist.
4. Decide: a shortlisted frame matches when its similarity is at least --min-similarity and it keeps at
   least --min-inliers verified inliers (defaults from calibrate.py on the target's own run).

    python -m rovernav.lookup.lookup --target logs/short/run_1.h5:289 \
        --runs logs/full/*.h5 logs/short/*.h5 logs/stationary/*.h5

--dense-stride N also verifies every Nth frame (not only the shortlist), for evaluation plots;
--duty 0.5 halves sustained GPU power on a laptop.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .h5io import Run, parse_target
from .models import LightGlueVerifier, MegaLocDescriptor
from .power import require_ac, stop_if_unsafe
from ..config import OUTPUTS_DIR

BATCH = 16


def run_key(name: str) -> str:
    return name.replace("/", "_")


def frames_in_batches(run: Run, indices: list[int], size: int = BATCH):
    """Yield (indices, decoded frames), decoding the next batch while the GPU works."""
    with ThreadPoolExecutor(max_workers=4) as pool:
        batches = [indices[i : i + size] for i in range(0, len(indices), size)]
        pending = pool.map(lambda batch: [run.front(i) for i in batch], batches)
        for batch, images in zip(batches, pending):
            yield batch, images


ALLOW_BATTERY = False


def pace(started: float, duty: float) -> None:
    """Sleep so the GPU works only `duty` of the time (lower sustained power on laptops); stop if power drops."""
    if duty < 1:
        time.sleep((time.perf_counter() - started) * (1 / duty - 1))
    stop_if_unsafe(ALLOW_BATTERY)


def index_run(run: Run, describe: MegaLocDescriptor, cache: Path, duty: float) -> tuple[np.ndarray, float]:
    """MegaLoc descriptors for every frame of a run (cached). Returns (descriptors, ms per frame)."""
    path = cache / f"{run_key(run.name)}.npy"
    if path.exists():
        return np.load(path).astype(np.float32), float("nan")
    out = np.zeros((len(run), 8448), dtype=np.float16)
    busy = 0.0
    for batch, images in frames_in_batches(run, list(range(len(run)))):
        started = time.perf_counter()
        out[batch] = describe(images)
        busy += time.perf_counter() - started
        pace(started, duty)
    cache.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial.npy")
    np.save(partial, out)
    partial.replace(path)  # atomic: a power cut never leaves a truncated cache file
    return out.astype(np.float32), busy / len(run) * 1000


def write_csv(path: Path, header: list[str], rows: list[tuple]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


SHORTLIST_HEADER = ["run", "frame", "elapsed_s", "rank", "similarity", "lg_matches", "inliers", "median_dx_px", "match"]
DENSE_HEADER = ["run", "frame", "elapsed_s", "similarity", "lg_matches", "inliers", "median_dx_px"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", default="logs/short/run_1.h5:289", help="run.h5:frame_index")
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=20, help="frames per run passed to LightGlue")
    parser.add_argument("--min-similarity", type=float, default=0.30, help="MegaLoc similarity needed to call a match")
    parser.add_argument("--min-inliers", type=int, default=34, help="verified inliers needed to call a match")
    parser.add_argument("--dense-stride", type=int, default=0,
                        help="evaluation only: also verify every Nth frame (0 = shortlist only)")
    parser.add_argument("--duty", type=float, default=1.0, help="fraction of time the GPU may work (0-1]")
    parser.add_argument("--out", type=Path, default=OUTPUTS_DIR / "lookup" / "megaloc_lightglue")
    parser.add_argument("--allow-battery", action="store_true")
    args = parser.parse_args()
    require_ac(args.allow_battery)
    global ALLOW_BATTERY
    ALLOW_BATTERY = args.allow_battery
    args.out.mkdir(parents=True, exist_ok=True)

    target_path, target_index = parse_target(f"{args.target}")
    target = Run(target_path).front(target_index)
    describe = MegaLocDescriptor()
    verifier = LightGlueVerifier()
    verifier.set_target(target)
    target_descriptor = describe([target])[0]
    np.save(args.out / "target_descriptor.npy", target_descriptor)

    summary_path = args.out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {"runs": {}, "timing": {}}
    summary["target"] = args.target
    summary["settings"] = {"top_k": args.top_k, "min_similarity": args.min_similarity, "min_inliers": args.min_inliers,
                           "dense_stride": args.dense_stride}

    def is_match(sim: float, inliers: int) -> bool:
        return sim >= args.min_similarity and inliers >= args.min_inliers

    for path in args.runs:
        stop_if_unsafe(args.allow_battery)
        run = Run(path)
        key = run_key(run.name)
        done = (args.out / "shortlist" / f"{key}.csv").exists() and run.name in summary["runs"]
        if done and (not args.dense_stride or (args.out / "dense" / f"{key}.csv").exists()):
            continue
        descriptors, index_ms = index_run(run, describe, args.out / "megaloc_cache", args.duty)
        similarity = descriptors @ target_descriptor

        # Stage 2: verify the K most similar frames
        shortlist = np.argsort(-similarity)[: args.top_k]
        verified, busy = {}, 0.0
        for index in shortlist:
            started = time.perf_counter()
            verified[int(index)] = verifier.verify(run.front(int(index)))
            busy += time.perf_counter() - started
            pace(started, args.duty)
        rows = []
        for rank, index in enumerate(shortlist, 1):
            v = verified[int(index)]
            rows.append((run.name, int(index), round(float(run.elapsed[index]), 3), rank, round(float(similarity[index]), 4),
                         v.matches, v.inliers, round(v.median_dx, 1), int(is_match(similarity[index], v.inliers))))
        write_csv(args.out / "shortlist" / f"{key}.csv", SHORTLIST_HEADER, rows)

        matched = sorted(i for i, v in verified.items() if is_match(similarity[i], v.inliers))
        best = max(verified, key=lambda i: verified[i].inliers)
        summary["runs"][run.name] = {
            "frames": len(run),
            "best_frame": best,
            "best_time_s": round(float(run.elapsed[best]), 2),
            "best_similarity": round(float(similarity[best]), 4),
            "best_inliers": verified[best].inliers,
            "matching_frames": matched,
            "found": bool(matched),
            "megaloc_ms_per_frame": None if np.isnan(index_ms) else round(index_ms, 1),
            "verify_ms_per_pair": round(busy / len(shortlist) * 1000, 1),
        }
        summary_path.write_text(json.dumps(summary, indent=2))
        print(f"{run.name:24s} best #{best:5d} ({run.elapsed[best]:6.1f} s) sim {similarity[best]:.3f} "
              f"inliers {verified[best].inliers:4d}  matches: {len(matched)} frames", flush=True)

        dense_path = args.out / "dense" / f"{key}.csv"
        if args.dense_stride and not dense_path.exists():
            indices = sorted(set(range(0, len(run), args.dense_stride)) | set(verified))
            rows = []
            for batch, images in frames_in_batches(run, indices):
                for index, image in zip(batch, images):
                    started = time.perf_counter()
                    v = verified.get(index) or verifier.verify(image)
                    pace(started, args.duty)
                    rows.append((run.name, index, round(float(run.elapsed[index]), 3),
                                 round(float(similarity[index]), 4), v.matches, v.inliers, round(v.median_dx, 1)))
            write_csv(dense_path, DENSE_HEADER, rows)
            print(f"{run.name:24s} dense: {len(rows)} frames verified", flush=True)
        run.close()


if __name__ == "__main__":
    main()
