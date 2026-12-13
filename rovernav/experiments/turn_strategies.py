"""Compare ways of turning a corner when frames and commands are late, on the simulated rover.

    python -m rovernav.experiments.turn_strategies --trials 200

Each trial draws a rover from the measured ranges: command delay 0.4-1.0 s, frame age 0.6-1.3 s
(jittered per frame), true turn rate 25% off the model in either direction, gyro bias and noise.
The turns are the route's corners (83, 69, 80 and -95 degrees) and a 180-degree U-turn.

Vision is simulated as a heading measurement against the reference view after the corner: correct
to ~2 degrees, but only from the frame that has *arrived* (so it is as late as the frame), and only
when the views overlap (within 40 degrees).

Strategies:
  pulse          stop, settle, turn in measured pulses; gyro + vision after each settle (used)
  pulse-gyro     same, gyro only (vision unavailable, e.g. a featureless corner)
  open-loop      settle, one timed turn from the rate model, settle
  vision-stop    turn continuously, stop when the newest frame says aligned
  vision-slow    the same at 40% turn speed
  gyro-predict   turn continuously, stop when the delay-compensated gyro predicts arrival
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from ..config import OUTPUTS_DIR
from ..nav.sim import SimConfig, SimRobot
from ..nav.turning import (TurnConfig, TurnController, TurnModel, turn_gyro_predictive, turn_open_loop,
                           turn_until_vision)

TURNS = (83.0, 69.0, 80.0, -95.0, 180.0)
STRATEGIES = ("pulse", "pulse-gyro", "open-loop", "vision-stop", "vision-slow", "gyro-predict")


def vision(robot: SimRobot, target_yaw: float, rng, sigma: float = 2.0, overlap: float = 40.0):
    def measure(frame):
        if frame is None:
            return None
        remaining = target_yaw - frame.truth["yaw"]
        return float(remaining + rng.normal(0, sigma)) if abs(remaining) < overlap else None
    return measure


def trial(strategy: str, target: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    cfg = SimConfig(command_delay=rng.uniform(0.4, 1.0), rate_error=rng.uniform(-0.25, 0.25),
                    frame_age=tuple(sorted(rng.uniform(0.6, 1.3, 2))))
    robot = SimRobot(cfg, seed=seed)
    robot.sleep(2.0)  # telemetry and frames flowing
    start_yaw = robot.yaw
    goal = start_yaw + target
    measure = vision(robot, goal, rng)
    model = TurnModel()
    t0 = robot.now()
    if strategy in ("pulse", "pulse-gyro"):
        report = TurnController(robot, model, TurnConfig()).turn(target, measure if strategy == "pulse" else None)
        extra = {"pulses": report.pulses}
    elif strategy == "open-loop":
        turn_open_loop(robot, model, target)
        extra = {}
    elif strategy == "vision-stop":
        turn_until_vision(robot, target, measure, angular=0.5)
        extra = {}
    elif strategy == "vision-slow":
        turn_until_vision(robot, target, measure, angular=0.2)
        extra = {}
    elif strategy == "gyro-predict":
        turn_gyro_predictive(robot, target, model, command_delay=0.7)
        extra = {}
    else:
        raise ValueError(strategy)
    robot.sleep(2.0)  # let any remaining motion finish before scoring
    error = (robot.yaw - goal + 180) % 360 - 180
    return {"strategy": strategy, "target": target, "error_deg": float(error), "seconds": robot.now() - t0 - 2.0,
            "command_delay": cfg.command_delay, "rate_error": cfg.rate_error, **extra}


def summarize(rows: list[dict]) -> dict:
    out = {}
    for name in STRATEGIES:
        r = [x for x in rows if x["strategy"] == name]
        if not r:
            continue
        err = np.abs([x["error_deg"] for x in r])
        sec = np.array([x["seconds"] for x in r])
        out[name] = {"within_6": float(np.mean(err <= 6)), "within_10": float(np.mean(err <= 10)),
                     "median_err": float(np.median(err)), "p95_err": float(np.percentile(err, 95)),
                     "max_err": float(err.max()), "median_s": float(np.median(sec)), "p95_s": float(np.percentile(sec, 95))}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=100, help="trials per strategy and corner")
    parser.add_argument("--out", default=str(OUTPUTS_DIR / "eval" / "turn_strategies.json"))
    args = parser.parse_args()
    rows = []
    for strategy in STRATEGIES:
        for target in TURNS:
            for k in range(args.trials):
                rows.append(trial(strategy, target, seed=1000 * k + int(abs(target))))
    table = summarize(rows)
    print(f"{'strategy':14s} {'<=6deg':>7s} {'<=10deg':>8s} {'median':>7s} {'p95':>6s} {'max':>6s} {'time':>6s} {'p95 t':>6s}")
    for name, m in table.items():
        print(f"{name:14s} {m['within_6']:7.1%} {m['within_10']:8.1%} {m['median_err']:6.1f}° {m['p95_err']:5.1f}° "
              f"{m['max_err']:5.1f}° {m['median_s']:5.1f}s {m['p95_s']:5.1f}s")
    from pathlib import Path
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": table, "trials": rows}, indent=1))


if __name__ == "__main__":
    main()
