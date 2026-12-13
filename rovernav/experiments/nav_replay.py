"""Run the whole navigator on recorded drives, offline, and check where it would have stopped.

    python -m rovernav.experiments.nav_replay --drives full/run_1 full/run_3 --goals 15 50 80 110

For each held-out drive and goal position: the goal photo is that drive's own frame nearest the goal
position (or, with --cross, another drive's), both drives are removed from the map, and the drive is
replayed from its start through the navigator in shadow mode. Reported per case: goal lookup result,
whether the start was localized, tracking error, and the true route position at the moment the
navigator would have stopped (the arrival error). The rover cannot be stopped in a recording, so
turning and the final facing check are not exercised here: the simulator (turn_strategies) covers
turning, and the rover itself covers the rest.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..config import LOGS_DIR, OUTPUTS_DIR
from ..data.odometry import OdometryModel
from ..data.runs import Run
from ..mapping.route_map import RouteMap
from ..nav.navigator import NavConfig, Navigator
from ..nav.replay_robot import ReplayRobot
from ..vision.megaloc import MegaLoc
from ..vision.verify import Verifier


def truth_of(route_map: RouteMap, name: str):
    nodes = route_map.nodes[route_map.nodes["run"] == route_map.runs.index(name)]
    order = np.argsort(nodes["frame"])
    return lambda i: float(np.interp(i, nodes["frame"][order], nodes["s"][order])), nodes


def case(full_map: RouteMap, drive: str, goal_drive: str, goal_s: float, megaloc, verifier, logs: Path,
         out: Path) -> dict:
    truth, _ = truth_of(full_map, drive)
    _, goal_nodes = truth_of(full_map, goal_drive)
    k = int(np.argmin(np.abs(goal_nodes["s"] - goal_s)))
    goal_frame, goal_true_s = int(goal_nodes["frame"][k]), float(goal_nodes["s"][k])
    excluded = sorted({drive, goal_drive})
    route_map = full_map.without_run(*excluded)
    robot = ReplayRobot(logs / f"{drive}.h5")
    with Run(logs / f"{goal_drive}.h5") as run:
        goal_image = run.front(goal_frame)
    log_dir = out / f"{drive.replace('/', '_')}__{goal_drive.replace('/', '_')}_{goal_frame}"
    nav = Navigator(robot, route_map, megaloc, verifier, OdometryModel(), NavConfig(), shadow=True, log_dir=log_dir)
    result = nav.run(goal_image)
    robot.close()
    rows = [json.loads(line) for line in open(log_dir / "log.jsonl", encoding="utf-8")]
    ticks = [r for r in rows if r["event"] == "tick" and r.get("truth") and r["frame_s"] is not None]
    err = np.array([r["frame_s"] - truth(r["truth"]["index"]) for r in ticks if r["localized"]])
    # Where the rover would come to rest: the stop is decided at time t, reaches the wheels
    # command_delay later; the recording shows where the rover was then frame_lag after that
    stop_s = float("nan")
    decided = [r for r in rows if r["event"] == "leg_done" and r.get("status") == "reached"]
    if decided:
        with Run(logs / f"{drive}.h5") as run:
            at = decided[-1]["t"] + OdometryModel().command_delay_s + NavConfig().frame_lag_s
            stop_s = truth(int(np.clip(np.searchsorted(run.front_times, at), 0, len(run) - 1)))
    row = {
        "drive": drive, "goal_drive": goal_drive, "goal_frame": goal_frame, "goal_true_s": round(goal_true_s, 2),
        "goal_status": result.goal.get("status"), "goal_found_s": round(result.goal.get("s", float("nan")), 2),
        "status": result.status, "stop_true_s": round(stop_s, 2),
        "arrival_error_m": round(stop_s - goal_true_s, 2) if np.isfinite(stop_s) else None,
        "within_3m": bool(np.isfinite(stop_s) and abs(stop_s - goal_true_s) <= 3.0),
        "tracking_median_m": round(float(np.median(np.abs(err))), 2) if len(err) else None,
        "tracking_p95_m": round(float(np.percentile(np.abs(err), 95)), 2) if len(err) else None,
        "localized_ticks": round(len(err) / max(len(ticks), 1), 3), "inliers": result.inliers,
    }
    print(json.dumps(row), flush=True)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--map", type=Path, default=OUTPUTS_DIR / "maps" / "route_map.h5")
    parser.add_argument("--logs", type=Path, default=LOGS_DIR)
    parser.add_argument("--drives", nargs="+", default=["full/run_1", "full/run_2", "full/run_3", "full/run_4"])
    parser.add_argument("--goals", nargs="+", type=float, default=[15.0, 50.0, 80.0, 110.0])
    parser.add_argument("--cross", action="store_true", help="goal photos from the next drive in the list")
    parser.add_argument("--out", type=Path, default=OUTPUTS_DIR / "eval" / "nav_replay")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    full_map = RouteMap.load(args.map)
    megaloc, verifier = MegaLoc(args.device), Verifier(device=args.device)
    rows = []
    for k, drive in enumerate(args.drives):
        goal_drive = args.drives[(k + 1) % len(args.drives)] if args.cross else drive
        for goal_s in args.goals:
            rows.append(case(full_map, drive, goal_drive, goal_s, megaloc, verifier, args.logs, args.out))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(rows, indent=1))
    ok = [r for r in rows if r["within_3m"]]
    errors = [abs(r["arrival_error_m"]) for r in rows if r["arrival_error_m"] is not None]
    print(f"\nStopped within 3 m of the goal: {len(ok)}/{len(rows)}; median arrival error "
          f"{np.median(errors) if errors else float('nan'):.2f} m")


if __name__ == "__main__":
    main()
