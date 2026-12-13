"""Build a route map from recorded drives of the route.

    python -m rovernav.mapping.build --runs "logs/full/*.h5" "logs/short/*.h5" \
        --exclude FAILED --base logs/full/run_2.h5 --out outputs/maps/route_map.h5

Patterns are expanded here (quote them), so the same command works in Windows shells.

Steps per drive: frame quality (drop repeated frames), odometry (distance + gyro heading +
corners), alignment onto the base drive's route coordinate, keyframes every 0.25 m and every 8
degrees of rotation, MegaLoc descriptors (front, and rear when recorded).
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import OUTPUTS_DIR
from ..data.odometry import OdometryModel, Track, track_run
from ..data.quality import RunQuality, assess_run
from ..data.runs import Run, find_runs
from .align import anchored_route_s, match_turns, vision_offset
from .route_map import NODE_DTYPE, RouteMap

# A frame shows the world as it was this long before it reached the laptop (measured 0.6-1.3 s on
# this rover); map positions are taken at that earlier moment so they describe what the image shows.
FRAME_LAG_S = 0.8
CACHE = OUTPUTS_DIR / "cache" / "megaloc"


def run_key(name: str) -> str:
    return name.replace("/", "_")


@dataclass
class PreparedRun:
    run: Run
    quality: RunQuality
    track: Track
    route_s: np.ndarray  # route coordinate of every front frame
    frame_yaw: np.ndarray  # gyro heading at the moment each frame shows
    turns: list[dict]  # this drive's corners with route-aligned s_start/s_end
    aligned_by: str


def front_descriptors(run: Run, megaloc=None, cache: Path = CACHE) -> np.ndarray:
    """MegaLoc descriptor of every front frame (cached per run as float16)."""
    path = cache / f"{run_key(run.name)}.npy"
    if path.exists():
        desc = np.load(path)
        if len(desc) == len(run):
            return desc.astype(np.float32)
    if megaloc is None:
        from ..vision.megaloc import MegaLoc

        megaloc = MegaLoc()
    out = np.zeros((len(run), 8448), np.float16)
    for start in range(0, len(run), 32):
        idx = list(range(start, min(start + 32, len(run))))
        out[idx] = megaloc([run.front(i) for i in idx])
    cache.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial.npy")
    np.save(tmp, out)
    tmp.replace(path)
    return out.astype(np.float32)


def prepare(path: Path, model: OdometryModel, base: "PreparedRun | None" = None, base_desc=None,
            desc=None) -> PreparedRun:
    run = Run(path)
    quality = assess_run(run)
    track = track_run(run, model)
    shown_at = np.clip(run.elapsed - FRAME_LAG_S, 0, None)
    own_s = track.at(shown_at)
    frame_yaw = track.at(shown_at, "yaw")
    if base is None:
        route_s, aligned_by, pairs = own_s, "base", [(t, t) for t in track.turns]
    else:
        pairs = match_turns(track.turns, base.turns)
        if pairs:
            route_s, aligned_by = anchored_route_s(own_s, pairs), f"{len(pairs)} corners"
        else:
            offset, score = vision_offset(own_s, desc, base.route_s, base_desc)
            route_s, aligned_by = own_s + offset, f"vision offset {offset:+.1f} m (sim {score:.2f})"
    turns = []
    for k, (turn, base_turn) in enumerate(pairs):
        s0 = float(np.interp(turn["t_start"], run.elapsed, route_s))
        s1 = float(np.interp(turn["t_end"], run.elapsed, route_s))
        turns.append({**turn, "id": base.turns.index(base_turn) if base else k, "s_start": s0, "s_end": max(s1, s0)})
    return PreparedRun(run, quality, track, route_s, frame_yaw, turns, aligned_by)


def vision_residual(p: PreparedRun, base: PreparedRun, descs: dict, base_idx: list[int]) -> float | None:
    """Median route offset between a drive and the base drive found by matching textured views.

    Returns None when the evidence is too spread out to trust (p90 - p10 over 3 m).
    """
    idx = [i for i in keyframes(p) if not p.quality.low_info[i]]
    if len(idx) < 30:
        return None
    sims = descs[p.run.name][idx] @ descs[base.run.name][base_idx].T
    window = np.abs(p.route_s[idx][:, None] - base.route_s[base_idx][None, :]) <= 25
    sims[~window] = -1
    offsets = base.route_s[base_idx][np.argmax(sims, 1)] - p.route_s[idx]
    if np.percentile(offsets, 90) - np.percentile(offsets, 10) > 3.0:
        return None
    return float(np.median(offsets))


def keyframes(p: PreparedRun, spacing: float = 0.25, yaw_step: float = 8.0) -> list[int]:
    keep, last_s, last_yaw = [], -1e9, 1e9
    for i in np.flatnonzero(p.quality.usable):
        if abs(p.route_s[i] - last_s) >= spacing or abs(p.frame_yaw[i] - last_yaw) >= yaw_step:
            keep.append(int(i))
            last_s, last_yaw = p.route_s[i], p.frame_yaw[i]
    return keep


def turn_labels(p: PreparedRun, idx: list[int]) -> tuple[np.ndarray, np.ndarray]:
    turn_id = np.full(len(idx), -1, np.int16)
    progress = np.full(len(idx), np.nan, np.float32)
    t_shown = p.run.elapsed[idx] - FRAME_LAG_S
    for turn in p.turns:
        y0 = float(p.track.at(np.array([turn["t_start"]]), "yaw")[0])
        y1 = float(p.track.at(np.array([turn["t_end"] + 1.0]), "yaw")[0])
        inside = (t_shown >= turn["t_start"] - 0.5) & (t_shown <= turn["t_end"] + 1.5)
        turn_id[inside] = turn["id"]
        if abs(y1 - y0) > 1:
            progress[inside] = np.clip((p.frame_yaw[idx][inside] - y0) / (y1 - y0), 0, 1)
    return turn_id, progress


def build(paths: list[Path], base_path: Path, out: Path, model: OdometryModel | None = None,
          rear: bool = True, device: str | None = None) -> RouteMap:
    model = model or OdometryModel()
    started = time.time()
    megaloc = None
    paths = [Path(p) for p in paths]
    if Path(base_path) not in paths:
        paths = [Path(base_path)] + paths
    order = [Path(base_path)] + [p for p in paths if p != Path(base_path)]

    base_run = Run(order[0])
    base_desc = front_descriptors(base_run)
    base = prepare(order[0], model, desc=base_desc)
    prepared = [base]
    descs = {base.run.name: base_desc}
    for path in order[1:]:
        run = Run(path)
        desc = front_descriptors(run)
        descs[run.name] = desc
        prepared.append(prepare(path, model, base, base_desc, desc))

    # Check every drive against the base drive by vision; a drive whose corner anchor was detected
    # late or early shows up as a constant offset (short/run_10: 3.0 m) and is shifted back.
    base_idx = keyframes(base)
    for p in prepared[1:]:
        correction = vision_residual(p, base, descs, base_idx)
        if correction is not None and abs(correction) > 1.0:
            p.route_s = p.route_s + correction
            for turn in p.turns:
                turn["s_start"] += correction
                turn["s_end"] += correction
            p.aligned_by += f", vision {correction:+.1f} m"

    rows, fronts, rears_needed, jpegs = [], [], [], []
    for r_idx, p in enumerate(prepared):
        idx = keyframes(p)
        turn_id, progress = turn_labels(p, idx)
        for k, i in enumerate(idx):
            rows.append((p.route_s[i], p.frame_yaw[i], r_idx, i, p.run.elapsed[i], turn_id[k], progress[k],
                         bool(p.quality.low_info[i]), p.quality.detail[i]))
            jpegs.append(p.run.front_jpeg(i))
            rears_needed.append((p.run, p.run.rear_index(i)))
        fronts.append(descs[p.run.name][idx])
        print(f"  {p.run.name:20s} aligned by {p.aligned_by:28s} {len(idx):5d} keyframes, "
              f"{p.quality.duplicate.sum():4d} repeated frames dropped, corners at "
              f"{[round(t['s_start'], 1) for t in p.turns]}")
    nodes = np.array(rows, dtype=NODE_DTYPE)

    rear_desc = None
    if rear:
        from ..vision.megaloc import MegaLoc

        megaloc = megaloc or MegaLoc(device)
        rear_desc = np.zeros((len(nodes), 8448), np.float16)
        have = [k for k, (run, ri) in enumerate(rears_needed) if ri is not None]
        for start in range(0, len(have), 32):
            ks = have[start : start + 32]
            images = [rears_needed[k][0].rear(rears_needed[k][1]) for k in ks]
            ok = [k for k, im in zip(ks, images) if im is not None]
            if ok:
                rear_desc[ok] = megaloc([im for im in images if im is not None])

    # Corners of the map: median over drives of the base drive's corners
    turns = []
    for k, base_turn in enumerate(base.turns):
        same = [t for p in prepared for t in p.turns if t["id"] == k]
        turns.append({
            "id": k,
            "direction": base_turn["direction"],
            "angle_deg": float(np.median([t["angle_deg"] for t in same])),
            "s_start": float(np.median([t["s_start"] for t in same])),
            "s_end": float(np.median([t["s_end"] for t in same])),
            "drives": len(same),
        })
    length = float(base.route_s[-1])
    route_map = RouteMap(length, [p.run.name for p in prepared], nodes, np.concatenate(fronts).astype(np.float16),
                         rear_desc, jpegs, turns,
                         {"base": base.run.name, "frame_lag_s": FRAME_LAG_S, "odometry": model.__dict__,
                          "built_s": round(time.time() - started, 1)})
    route_map.save(out)
    print(f"Map: {len(nodes)} nodes from {len(prepared)} drives, route {length:.1f} m, corners "
          f"{[(t['direction'][0], round(t['angle_deg']), round(t['s_start'], 1)) for t in turns]} -> {out}")
    return route_map


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="drives (files, folders or glob patterns)")
    parser.add_argument("--exclude", nargs="*", default=["FAILED", "stationary"],
                        help="skip drives whose path contains any of these")
    parser.add_argument("--base", type=Path, required=True, help="drive that defines s = 0 and the corners")
    parser.add_argument("--out", type=Path, default=OUTPUTS_DIR / "maps" / "route_map.h5")
    parser.add_argument("--calibration", type=Path, help="calibration.json from rovernav.tools.calibrate")
    parser.add_argument("--no-rear", action="store_true")
    parser.add_argument("--device")
    args = parser.parse_args()
    runs = []
    for spec in args.runs:
        path = Path(spec)
        found = find_runs(path) if path.is_dir() else (
            find_runs(Path(glob_root(spec)), spec[len(glob_root(spec)):].lstrip("/\\")) if any(c in spec for c in "*?[") else [path])
        runs += [r for r in found if not any(x in str(r) for x in args.exclude)]
    if Path(args.base) not in runs:
        runs.insert(0, Path(args.base))
    print(f"{len(runs)} drives: {', '.join(f'{r.parent.name}/{r.stem}' for r in runs)}")
    build(runs, Path(args.base), args.out, OdometryModel.load(args.calibration), not args.no_rear, args.device)


def glob_root(pattern: str) -> str:
    """The fixed folder part of a glob pattern ('logs/full/*.h5' -> 'logs/full')."""
    parts = Path(pattern).parts
    fixed = [p for p in parts[: next(i for i, p in enumerate(parts) if any(c in p for c in "*?["))]]
    return str(Path(*fixed)) if fixed else "."


if __name__ == "__main__":
    main()
