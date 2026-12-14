"""Drive the rover to the place in a goal photo.

    python -m sdk_server                       # in another terminal: the bridge to the rover
    python -m rovernav.nav.run --goal goal.jpg

    # Follow along without moving the rover (drive it by hand, watch the log):
    python -m rovernav.nav.run --goal goal.jpg --dry-run
    # Replay a recorded drive offline, as if it were live:
    python -m rovernav.nav.run --goal logs/full/run_3.h5:2400 --replay logs/full/run_1.h5

The goal is an image file or a recorded frame ('run.h5:index'). Logs go to outputs/nav/<time>/:
log.jsonl (one line per tick and event) and goal.jpg.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ..config import OUTPUTS_DIR, SDK_URL
from ..data.odometry import OdometryModel
from ..data.runs import load_image
from ..mapping.route_map import RouteMap
from ..vision.megaloc import MegaLoc
from ..vision.verify import Verifier
from .navigator import NavConfig, Navigator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--goal", required=True, help="goal image, or 'run.h5:frame'")
    parser.add_argument("--map", type=Path, default=OUTPUTS_DIR / "maps" / "route_map.h5")
    parser.add_argument("--url", default=SDK_URL, help="SDK bridge (python -m sdk_server)")
    parser.add_argument("--calibration", type=Path, default=OUTPUTS_DIR / "calibration.json",
                        help="from rovernav.tools.calibrate; defaults are used if missing")
    parser.add_argument("--dry-run", action="store_true", help="never send drive commands (shadow mode)")
    parser.add_argument("--replay", type=Path, help="play back a recorded drive instead of the rover")
    parser.add_argument("--replay-start", type=float, default=0.0, help="seconds into the recording")
    parser.add_argument("--exclude-replayed", action="store_true",
                        help="drop the replayed drive's own keyframes from the map (a fair test)")
    parser.add_argument("--cruise", type=float, default=NavConfig.cruise)
    parser.add_argument("--no-rear", action="store_true", help="ignore the rear camera")
    parser.add_argument("--no-depth-obstacles", action="store_true",
                        help="skip the depth-based obstacle check (cones are still found by colour)")
    parser.add_argument("--no-cone-handling", action="store_true", help="ignore cones entirely")
    parser.add_argument("--no-save-frames", action="store_true", help="do not save camera frames with the log")
    parser.add_argument("--device", default=None)
    parser.add_argument("--log-dir", type=Path, default=None)
    args = parser.parse_args()

    route_map = RouteMap.load(args.map)
    if args.replay is not None and args.exclude_replayed:
        route_map = route_map.without_run(f"{args.replay.parent.name}/{args.replay.stem}")
    odometry = OdometryModel.load(args.calibration)
    megaloc = MegaLoc(args.device)
    verifier = Verifier(device=args.device)
    goal = load_image(args.goal)
    log_dir = args.log_dir or OUTPUTS_DIR / "nav" / time.strftime("%Y%m%d-%H%M%S")
    obstacle_check = None
    if not args.no_depth_obstacles:
        from ..vision.obstacles import FLOOR_REFERENCE, FreeSpace

        if FLOOR_REFERENCE.exists():
            obstacle_check = FreeSpace(device=args.device)
        else:
            print("No floor reference for the depth obstacle check (python -m rovernav.vision.obstacles --fit);"
                  " continuing with cones found by colour only.")
    known = None
    if not args.no_cone_handling:
        from ..vision.cones import KnownBlobs

        # Coloured things already in the recorded drives (cached next to the map). A replay that leaves
        # its own drive out of the map must not use the cache, which includes that drive.
        cache = None if args.replay is not None and args.exclude_replayed else args.map.with_suffix(".cones.json")
        known = KnownBlobs(route_map, cache)

    shadow = args.dry_run or args.replay is not None
    if args.replay is not None:
        from .replay_robot import ReplayRobot

        robot = ReplayRobot(args.replay, args.replay_start)
    else:
        from .robot import SdkRobot

        robot = SdkRobot(args.url, dry_run=args.dry_run)
    cfg = NavConfig(cruise=args.cruise)
    if args.calibration.exists():  # the measured video delay, if calibrate latency was run
        measured = json.loads(args.calibration.read_text()).get("frame_lag_s")
        if measured is not None and 0.3 <= measured <= 2.0:
            cfg.frame_lag_s = float(measured)
    navigator = Navigator(robot, route_map, megaloc, verifier, odometry, cfg, shadow=shadow,
                          log_dir=log_dir, use_rear=not args.no_rear, obstacle_check=obstacle_check,
                          handle_cones=not args.no_cone_handling, known_blobs=known,
                          save_frames=not args.no_save_frames)
    try:
        result = navigator.run(goal)
    except KeyboardInterrupt:
        print("Interrupted: stopping the rover.")
        raise
    finally:
        robot.close()
    print(json.dumps(result.__dict__, indent=1, default=str))


if __name__ == "__main__":
    main()
