"""Replay held-out drives through the route filter as if they were live.

    python -m rovernav.experiments.replay_eval --map outputs/maps/route_map.h5 --hz 4

For each drive: the map keeps every other drive's keyframes; frames are fed at `hz` (repeated,
frozen frames are skipped just as live), odometry comes from the drive's own wheels/commands, and the
error is the distance to the drive's corner-anchored route position. Two starts are tested:
  known start      prior centred on the true start (+-3 m)
  unknown start    uniform prior, replay begun at several points along the drive
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..config import OUTPUTS_DIR
from ..data.odometry import track_run
from ..data.quality import assess_run
from ..data.runs import Run
from ..localize.route_filter import FilterConfig, RouteFilter
from ..mapping.build import FRAME_LAG_S, front_descriptors
from ..mapping.route_map import RouteMap


_CACHE: dict = {}


def drive_data(route_map: RouteMap, run_index: int, logs: Path) -> dict:
    """Per-drive inputs computed once: frames, descriptors, truth, odometry, low-detail flags."""
    if run_index not in _CACHE:
        name = route_map.runs[run_index]
        run = Run(logs / f"{name}.h5")
        own = route_map.nodes[route_map.nodes["run"] == run_index]
        order = np.argsort(own["frame"])
        # Route position of every frame, interpolated between this drive's (aligned) keyframes
        truth = np.interp(np.arange(len(run)), own["frame"][order], own["s"][order])
        quality = assess_run(run)
        _CACHE[run_index] = {"run": run, "desc": front_descriptors(run), "truth": truth,
                             "track": track_run(run, _model(route_map)), "low": quality.low_info}
    return _CACHE[run_index]


def replay(route_map: RouteMap, run_index: int, logs: Path, hz: float, start_frac: float = 0.0,
           known_start: bool = True, cfg: FilterConfig | None = None) -> dict:
    d = drive_data(route_map, run_index, logs)
    run, desc, truth, track, low = d["run"], d["desc"], d["truth"], d["track"], d["low"]
    mask = route_map.nodes["run"] != run_index
    times = run.elapsed
    i0 = int(np.searchsorted(times, times[0] + start_frac * (times[-1] - times[0])))
    f = RouteFilter(route_map, cfg, start_s=float(truth[i0]) if known_start else None, node_mask=mask)
    last_shown = times[i0] - FRAME_LAG_S
    errors, conf, ts, converged_at = [], [], [], None
    previous_bytes = None
    for t in np.arange(times[i0], times[-1], 1.0 / hz):
        i = int(np.searchsorted(times, t, side="right") - 1)
        data = run.front_jpeg(i)
        if data == previous_bytes:
            continue  # frozen stream: no new view, no update
        previous_bytes = data
        shown = times[i] - FRAME_LAG_S
        ds = float(track.at(np.array([shown]))[0] - track.at(np.array([last_shown]))[0])
        last_shown = shown
        f.predict(max(ds, 0.0))
        f.update(desc[i], low_info=bool(low[i]))
        est = f.estimate()
        err = abs(est["s"] - truth[i])
        errors.append(err)
        conf.append(est["confidence"])
        ts.append(t - times[i0])
        if converged_at is None and est["localized"] and err < 2.0:
            converged_at = t - times[i0]
    errors, conf, ts = np.array(errors), np.array(conf), np.array(ts)
    localized = conf >= f.cfg.confident_mass
    after = ts >= (converged_at if converged_at is not None else np.inf)
    return {
        "run": route_map.runs[run_index], "start_s": round(float(truth[i0]), 1), "known_start": known_start,
        "ticks": len(errors), "converged_after_s": converged_at,
        "within_1m": round(float(np.mean(errors[after] <= 1.0)), 3) if after.any() else 0.0,
        "within_3m": round(float(np.mean(errors[after] <= 3.0)), 3) if after.any() else 0.0,
        "median_err_m": round(float(np.median(errors[after])), 2) if after.any() else None,
        "max_err_after_converged_m": round(float(errors[after].max()), 2) if after.any() else None,
        # The dangerous case: the filter says "localized" but is more than 3 m off
        "confident_wrong_ticks": round(float(np.mean(localized & (errors > 3.0))), 4),
    }


def _model(route_map):
    from ..data.odometry import OdometryModel

    known = {k: v for k, v in route_map.meta.get("odometry", {}).items() if k in OdometryModel.__dataclass_fields__}
    return OdometryModel(**known)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--map", type=Path, default=OUTPUTS_DIR / "maps" / "route_map.h5")
    parser.add_argument("--logs", type=Path, default=Path("logs"))
    parser.add_argument("--hz", type=float, default=4.0)
    parser.add_argument("--out", type=Path, default=OUTPUTS_DIR / "eval" / "replay_eval.json")
    args = parser.parse_args()
    route_map = RouteMap.load(args.map)
    results = []
    for r in range(len(route_map.runs)):
        results.append(replay(route_map, r, args.logs, args.hz, 0.0, True))
        for frac in (0.0, 0.25, 0.5, 0.75):
            results.append(replay(route_map, r, args.logs, args.hz, frac, False))
        for row in results[-5:]:
            print(json.dumps(row), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1))
    known = [r for r in results if r["known_start"]]
    unknown = [r for r in results if not r["known_start"]]
    conv = [r["converged_after_s"] for r in unknown if r["converged_after_s"] is not None]
    print("\nKnown start:   within 3 m", round(np.mean([r["within_3m"] for r in known]), 3),
          " within 1 m", round(np.mean([r["within_1m"] for r in known]), 3),
          " confident-wrong ticks", round(np.mean([r["confident_wrong_ticks"] for r in known]), 4))
    print("Unknown start: converged", f"{len(conv)}/{len(unknown)}", " median time", round(float(np.median(conv)), 1) if conv else None,
          "s  within 3 m after", round(np.mean([r["within_3m"] for r in unknown]), 3),
          " confident-wrong ticks", round(np.mean([r["confident_wrong_ticks"] for r in unknown]), 4))


if __name__ == "__main__":
    main()
