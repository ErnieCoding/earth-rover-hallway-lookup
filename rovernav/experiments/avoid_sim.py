"""Step around a cone in a corridor, on the simulated rover with the measured delays.

    python -m rovernav.experiments.avoid_sim --trials 200

Each trial: a corridor 1.8-2.6 m wide, a cone 0.2-0.36 m across near the middle (+-0.25 m), the
rover starting up to 0.15 m off-centre, driving at approach speed. The camera is simulated from each
frame's (late) pose: the cone's distance and sides with 5% / 3 cm noise, and walls in the lane when
the rover faces them (what the depth check reports). Delays, turn-rate and speed errors are drawn
as in turn_strategies. The rover runs the same code as on the real one: obstacle votes, stop at
1.4 m, measure, nav.avoid.Avoider.

Reported: success (passed the cone, never touched it or a wall, back on its line within 0.25 m and
8 degrees), smallest gap to the cone and to the walls, time per avoidance.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from ..config import OUTPUTS_DIR
from ..data.odometry import OdometryModel
from ..nav.avoid import AvoidConfig, Avoider, Obstacle, ObstacleVotes
from ..nav.odometer import Odometer
from ..nav.sim import SimConfig, SimRobot
from ..nav.turning import TurnConfig, TurnController, TurnModel

ROVER_HALF_WIDTH = 0.15  # the real one; the avoider plans with 0.17 + 0.15 margin


def make_perceive(cone: tuple, half_width: float, rng, lane: float = 0.3):
    cx, cy, radius = cone  # cone centre (x along, y left) and radius

    def perceive(frame):
        t = frame.truth
        x, y, yaw = t["x"], t["y"], np.radians(t["yaw"])
        found = []
        dx, dy = cx - x, cy - y
        forward = dx * np.cos(yaw) + dy * np.sin(yaw)
        left = -dx * np.sin(yaw) + dy * np.cos(yaw)
        if forward > 0.1 and abs(np.degrees(np.arctan2(left, forward))) < 55:
            d = (forward - radius) * (1 + rng.normal(0, 0.05))
            lat = -left + rng.normal(0, 0.03)
            if lat - radius <= lane and lat + radius >= -lane:
                found.append(Obstacle(d, lat - radius, lat + radius, "cone"))
        # Walls, as the depth check sees them: where each lane line (+-lane, centre) meets a wall ahead,
        # reported with that line's side (a wall beside the rover only shows at the lane edge)
        s = np.sin(yaw)
        for o in (-lane, 0.0, lane):  # o: metres to the right of the rover
            y_line = y - o * np.cos(yaw)
            if abs(y_line) >= half_width:
                d = 0.3  # the lane edge is already at the wall: seen at the nearest visible floor
            elif abs(s) > 0.02:
                d = (half_width - y_line) / s if s > 0 else (half_width + y_line) / -s
            else:
                continue
            if 0 < d <= 2.5:
                found.append(Obstacle(d, o - 0.05, o + 0.05, "depth"))
        return min(found, key=lambda o: o.distance) if found else None

    return perceive


def trial(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    cfg = SimConfig(command_delay=rng.uniform(0.4, 1.0), rate_error=rng.uniform(-0.25, 0.25),
                    speed_error=rng.uniform(-0.1, 0.1), frame_age=tuple(sorted(rng.uniform(0.6, 1.3, 2))))
    robot = SimRobot(cfg, seed=seed)
    half_width = rng.uniform(0.9, 1.3)
    y0 = rng.uniform(-0.15, 0.15)
    robot.y = y0
    cone = (4.0, rng.uniform(-0.25, 0.25), rng.uniform(0.1, 0.18))
    perceive = make_perceive(cone, half_width, rng)
    model = OdometryModel()
    odo = Odometer(model)
    turner = TurnController(robot, TurnModel(), TurnConfig(tolerance_deg=5.0, first_fraction=0.9, wait_for_video=False))
    def route_heading(frame):  # LightGlue vs the map keyframe: heading error, ~2 deg noise, while overlapping
        yaw = frame.truth["yaw"]
        return float(-yaw + rng.normal(0, 2.0)) if abs(yaw) < 40 else None

    avoider = Avoider(robot, odo, turner, AvoidConfig(), perceive=perceive, route_heading=route_heading)
    robot.sleep(2.0)
    turner.settle(robot.now())
    robot.trace = []
    votes, report, t_avoid, steer = ObstacleVotes(), None, 0.0, 0.0
    end_offset = end_heading = float("nan")
    history = []

    def yaw_at(t):
        times = [h[0] for h in history]
        return float(np.interp(t, times, [h[1] for h in history])) if history else robot.gyro.yaw

    start = robot.now()
    while robot.now() - start < 120 and robot.x < cone[0] + 3.0:
        frame = avoider.sense()
        history.append((robot.now(), robot.gyro.yaw))
        if frame is not None and report is None:
            ob = votes.add(perceive(frame))
            if ob is not None:
                ahead = ob.distance - (odo.distance - odo.at(frame.truth["captured"]))
                if ahead <= 1.4:
                    avoider.command(0.0, 0.0)
                    t0 = robot.now()
                    turner.settle(robot.now())
                    seen = []
                    while len(seen) < 3 and robot.now() - t0 < 8:
                        f = avoider.sense()
                        if f is not None:
                            o = perceive(f)
                            if o is not None:
                                seen.append(o)
                        robot.sleep(0.05)
                    if seen:
                        measured = Obstacle(float(np.median([o.distance for o in seen])),
                                            float(np.median([o.left for o in seen])),
                                            float(np.median([o.right for o in seen])))
                        report = avoider.run(measured)
                        t_avoid = robot.now() - t0
                        robot.sleep(1.5)
                        end_offset, end_heading = robot.y - y0, robot.yaw
                    continue
        if frame is not None:
            # Heading hold as the navigator does it: the frame vs the map keyframe gives the heading
            # error when the frame was taken (~2 deg noise), minus the gyro rotation since then
            seen_yaw = frame.truth["yaw"] + rng.normal(0, 2.0)
            since = robot.gyro.yaw - yaw_at(frame.truth["captured"])
            steer = float(np.clip(0.004 * (-seen_yaw - since), -0.15, 0.15))
        avoider.command(0.25, steer)
        robot.sleep(0.1)
    avoider.command(0.0, 0.0)
    robot.sleep(1.5)
    tr = np.array(robot.trace)
    gap_cone = float(np.min(np.hypot(tr[:, 1] - cone[0], tr[:, 2] - cone[1])) - cone[2] - ROVER_HALF_WIDTH)
    gap_wall = float(np.min(half_width - np.abs(tr[:, 2])) - ROVER_HALF_WIDTH)
    final_offset = float(end_offset)  # right after the manoeuvre
    final_heading = float(end_heading)
    passed = robot.x > cone[0] + 1.0
    ok = bool(passed and gap_cone > 0 and gap_wall > 0 and abs(final_offset) <= 0.25 and abs(final_heading) <= 8.0
              and report is not None and report.success)
    return {"seed": seed, "success": bool(ok), "passed": bool(passed), "gap_cone_m": round(gap_cone, 3),
            "gap_wall_m": round(gap_wall, 3), "final_offset_m": round(final_offset, 3),
            "final_heading_deg": round(final_heading, 1), "after_offset_m": round(float(robot.y - y0), 3),
            "avoid_seconds": round(t_avoid, 1),
            "corridor_m": round(2 * half_width, 2), "cone_y": round(cone[1], 2), "start_y": round(y0, 2),
            "report": None if report is None else {"side": report.side, "shift": report.shift_m,
                                                    "reason": report.reason, "legs": report.legs}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--out", default=str(OUTPUTS_DIR / "eval" / "avoid_sim.json"))
    args = parser.parse_args()
    rows = [trial(k) for k in range(args.trials)]
    ok = np.array([r["success"] for r in rows])
    gaps = np.array([r["gap_cone_m"] for r in rows])
    walls = np.array([r["gap_wall_m"] for r in rows])
    summary = {"trials": len(rows), "success": float(ok.mean()), "touched_cone": float(np.mean(gaps <= 0)),
               "touched_wall": float(np.mean(walls <= 0)), "gap_cone_p5_m": float(np.percentile(gaps, 5)),
               "final_offset_p95_m": float(np.percentile(np.abs([r["final_offset_m"] for r in rows]), 95)),
               "final_heading_p95_deg": float(np.percentile(np.abs([r["final_heading_deg"] for r in rows]), 95)),
               "avoid_seconds_median": float(np.median([r["avoid_seconds"] for r in rows]))}
    print(json.dumps(summary, indent=1))
    from pathlib import Path

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"summary": summary, "trials": rows}, indent=1))


if __name__ == "__main__":
    main()
