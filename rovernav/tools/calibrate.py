"""Measure the rover's own behaviour: no map or route needed, any open floor works.

    python -m sdk_server                                   # in another terminal
    python -m rovernav.tools.calibrate check               # no motion: streams, rates, delays
    python -m rovernav.tools.calibrate rpm-signs           # short in-place turns both ways + forward
    python -m rovernav.tools.calibrate latency             # command -> wheels, gyro, video
    python -m rovernav.tools.calibrate turn-rate           # in-place pulses of several lengths
    python -m rovernav.tools.calibrate straight --seconds 4  # then type the distance you measured
    python -m rovernav.tools.calibrate spin360             # pulse-controlled full turn (gyro check)
    python -m rovernav.tools.calibrate all                 # everything except straight

Space needed: ~1 m around the rover for turns, a few metres ahead for `straight`.
Every test asks before moving (skip with --yes); Ctrl+C stops the rover.

Results are merged into outputs/calibration.json, which the navigator loads (OdometryModel fields:
deg_per_s_per_angular, turn_dead_time_s, command_delay_s, m_per_rev, plus frame_lag_s), and the raw
samples go to outputs/calibration/<test>-<time>.jsonl for later analysis.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..config import OUTPUTS_DIR, SDK_URL
from ..data.odometry import OdometryModel
from ..data.quality import LiveFrameCheck
from ..nav.robot import SdkRobot
from ..nav.turning import MOVING_MOTION, TurnConfig, TurnController, TurnModel

CALIBRATION = OUTPUTS_DIR / "calibration.json"


class Recorder:
    """Polls frames and telemetry, keeping every new sample with this computer's receive time."""

    def __init__(self, robot: SdkRobot, log_path: Path) -> None:
        self.robot = robot
        self.check = LiveFrameCheck()
        self.frames: list[dict] = []  # received, motion, repeat
        self.rows: dict[str, list] = {"gyros": [], "rpms": [], "accels": []}
        self.newest = {k: -np.inf for k in self.rows}
        self.commands: list = []
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = open(log_path, "w", encoding="utf-8")

    def poll(self) -> None:
        now = self.robot.now()
        data = self.robot.telemetry()
        for name in self.rows:
            for row in data.get(name) or []:
                if isinstance(row, (list, tuple)) and row and row[-1] > self.newest[name]:
                    self.newest[name] = row[-1]
                    self.rows[name].append((now, *row))
                    self.log.write(json.dumps({"kind": name, "received": now, "row": row}) + "\n")
        frame = self.robot.frame()
        if frame is not None:
            info = self.check(frame.jpeg, frame.image)
            if not info["repeat"]:
                entry = {"received": frame.received, "motion": info["motion"], "detail": info["detail"]}
                self.frames.append(entry)
                self.log.write(json.dumps({"kind": "frame", **entry}) + "\n")

    def command(self, linear: float, angular: float) -> float:
        t = self.robot.now()
        self.robot.command(linear, angular)
        self.commands.append((t, linear, angular))
        self.log.write(json.dumps({"kind": "command", "sent": t, "linear": linear, "angular": angular}) + "\n")
        return t

    def wait(self, seconds: float) -> None:
        end = self.robot.now() + seconds
        while self.robot.now() < end:
            self.poll()
            self.robot.sleep(0.03)

    def gyro_z(self) -> np.ndarray:
        """(sample t, z, received) for gyro rows."""
        g = self.rows["gyros"]
        return np.array([(r[4], r[3], r[0]) for r in g]) if g else np.zeros((0, 3))

    def close(self) -> None:
        self.log.close()


def confirm(message: str, yes: bool) -> None:
    print(f"\n{message}")
    if not yes:
        input("Press Enter to start (Ctrl+C to cancel)... ")


def bias_of(rec: Recorder, t0: float, t1: float) -> float:
    g = rec.gyro_z()
    sel = (g[:, 0] >= t0) & (g[:, 0] <= t1) if len(g) else np.zeros(0, bool)
    return float(np.median(g[sel, 1])) if sel.sum() >= 3 else 0.0


def gyro_rotation(rec: Recorder, t0: float, t1: float, bias: float) -> float:
    g = rec.gyro_z()
    sel = (g[:, 0] >= t0) & (g[:, 0] <= t1)
    if sel.sum() < 2:
        return float("nan")
    t, z = g[sel, 0], g[sel, 1] - bias
    return float(np.trapezoid(z, t)) if hasattr(np, "trapezoid") else float(np.trapz(z, t))


# --- tests ------------------------------------------------------------------------------------

def test_check(rec: Recorder, args) -> dict:
    print("Recording 10 s with the rover still...")
    rec.wait(10.0)
    frames = rec.frames
    rate = len(frames) / 10.0
    still = [f["motion"] for f in frames[1:]]
    out = {"new_frames_per_s": round(rate, 1), "still_motion_p50": _p(still, 50), "still_motion_p99": _p(still, 99)}
    for name, rows in rec.rows.items():
        if rows:
            r = np.array([(row[0], row[-1]) for row in rows])
            out[f"{name}_per_s"] = round(len(rows) / 10.0, 1)
            out[f"{name}_delay_s_median"] = round(float(np.median(r[:, 0] - r[:, 1])), 3)
        else:
            out[f"{name}_per_s"] = 0
    g = rec.gyro_z()
    if len(g):
        out["gyro_bias_deg_s"] = round(float(np.median(g[:, 1])), 3)
    print(json.dumps(out, indent=1))
    if rate < 3:
        print("WARNING: fewer than 3 new frames per second. Is the SDK sending JPEG (IMAGE_FORMAT=jpeg)?")
    return {"check": out}


def test_rpm_signs(rec: Recorder, args) -> dict:
    confirm("rpm-signs: the rover will turn left in place, then right, then drive forward ~0.5 m.", args.yes)
    results = {}
    for name, (lin, ang, dur) in {"left_in_place": (0.0, 0.5, 1.5), "right_in_place": (0.0, -0.5, 1.5),
                                  "forward": (0.3, 0.0, 1.5)}.items():
        rec.wait(1.5)
        t0 = rec.command(lin, ang)
        rec.wait(dur)
        rec.command(0.0, 0.0)
        rec.wait(2.0)
        rows = [r for r in rec.rows["rpms"] if t0 + 0.6 <= r[0] <= t0 + dur + 0.4]
        if not rows:
            results[name] = "no rpm samples"
            continue
        a = np.array([r[1:5] for r in rows], float)
        moving = np.abs(a).max(axis=1) > 3
        a = a[moving] if moving.any() else a
        results[name] = {w: round(float(np.median(a[:, k])), 1)
                         for k, w in enumerate(("front_left", "front_right", "rear_left", "rear_right"))}
    print(json.dumps(results, indent=1))
    right = results.get("right_in_place")
    if isinstance(right, dict):
        left_neg = right["front_left"] < 0 or right["rear_left"] < 0
        right_neg = right["front_right"] < 0 or right["rear_right"] < 0
        print("Right turn: right wheels", "negative" if right_neg else "NOT negative (reported unsigned?)",
              "| left wheels", "negative" if left_neg else "positive")
    return {"rpm_signs": results}


def _first_after(times: np.ndarray, values: np.ndarray, t0: float, threshold: float) -> float:
    """When the signal first exceeded the threshold after t0. Telemetry comes in bursts (0.1 s of
    samples every 0.5 s), so the onset is taken midway between the last quiet sample and the first
    loud one rather than at the first loud one (which would be up to 0.4 s late)."""
    order = np.argsort(times)
    times, values = times[order], values[order]
    sel = np.flatnonzero((times >= t0) & (np.abs(values) > threshold))
    if not len(sel):
        return float("nan")
    k = sel[0]
    if k > 0 and times[k - 1] >= t0 - 1.0 and abs(values[k - 1]) <= threshold:
        return float(0.5 * (times[k - 1] + times[k]))
    return float(times[k])


def test_latency(rec: Recorder, args) -> dict:
    confirm("latency: five short left turns in place (1 s each) with pauses.", args.yes)
    trials = []
    for _ in range(5):
        rec.wait(3.0)
        bias = bias_of(rec, rec.robot.now() - 2.5, rec.robot.now())
        t0 = rec.command(0.0, 0.5)
        rec.wait(1.0)
        t_stop = rec.command(0.0, 0.0)
        rec.wait(3.5)
        g = rec.gyro_z()
        rpm = np.array([(r[0], r[5], np.abs(r[1:5]).mean()) for r in rec.rows["rpms"]]) if rec.rows["rpms"] else np.zeros((0, 3))
        f = np.array([(x["received"], x["motion"]) for x in rec.frames])
        gyro_moving = _first_after(g[:, 0], g[:, 1] - bias, t0, 8.0) if len(g) else float("nan")
        gyro_seen = _first_after(g[:, 2], g[:, 1] - bias, t0, 8.0) if len(g) else float("nan")
        wheel_moving = _first_after(rpm[:, 1], rpm[:, 2], t0, 5.0) if len(rpm) else float("nan")
        video_moving = _first_after(f[:, 0], f[:, 1], t0, MOVING_MOTION) if len(f) else float("nan")
        # When did the video go still again after the stop?
        after = f[f[:, 0] > t_stop] if len(f) else f
        still_again = float("nan")
        for k in range(1, len(after)):
            if after[k - 1, 1] < 1.0 and after[k, 1] < 1.0 and after[k - 1, 0] > video_moving:
                still_again = float(after[k - 1, 0])
                break
        trials.append({"gyro_sample": gyro_moving - t0, "gyro_received": gyro_seen - t0,
                       "wheels_sample": wheel_moving - t0, "video_received": video_moving - t0,
                       "video_still_after_stop": still_again - t_stop})
    med = {k: round(float(np.nanmedian([t[k] for t in trials])), 3) for k in trials[0]}
    print(json.dumps({"trials": trials, "median": med}, indent=1, default=lambda x: round(x, 3)))
    out = {"latency": med}
    # Robot sample clocks may be offset from this computer's (check: the gyro delay should be ~0.4 s);
    # the video and "received" delays are on this computer's clock only
    onset = med["wheels_sample"] if np.isfinite(med["wheels_sample"]) else med["gyro_sample"]
    if np.isfinite(onset) and 0 < onset < 1.5:
        out["command_delay_s"] = onset  # odometry: when the wheels respond to a command
    if np.isfinite(med["video_received"]) and np.isfinite(med["gyro_sample"]) and 0 < med["gyro_sample"] < 1.5:
        out["frame_lag_s"] = round(med["video_received"] - med["gyro_sample"], 3)
    return out


def test_turn_rate(rec: Recorder, args) -> dict:
    confirm("turn-rate: in-place pulses of 0.5-2.5 s at angular 0.5, alternating left and right.", args.yes)
    rows = []
    for duration in (0.5, 1.0, 1.5, 2.0, 2.5):
        for sign in (1, -1):
            rec.wait(2.5)
            bias = bias_of(rec, rec.robot.now() - 2.0, rec.robot.now())
            t0 = rec.command(0.0, 0.5 * sign)
            rec.wait(duration)
            rec.command(0.0, 0.0)
            rec.wait(3.0)  # rotation finished and the gyro samples delivered
            turned = gyro_rotation(rec, t0 - 0.5, rec.robot.now() - 0.5, bias)
            g = rec.gyro_z()
            steady = (g[:, 0] >= t0 + 1.2) & (g[:, 0] <= t0 + duration) if len(g) else np.zeros(0, bool)
            plateau = float(np.median(g[steady, 1] - bias)) if steady.sum() >= 3 else float("nan")
            rows.append({"duration": duration, "sign": sign, "turned_deg": round(turned, 1),
                         "plateau_deg_s": round(plateau, 2)})
            print(rows[-1])
    out = {"turn_pulses": rows}
    # Turn rate from the steady part of the long pulses (bursty telemetry still samples it well);
    # dead time from the total rotation of those pulses given that rate. Short pulses can fall
    # between telemetry bursts, so their totals are not used.
    long = [r for r in rows if r["duration"] >= 1.5 and np.isfinite(r["plateau_deg_s"])]
    if len(long) >= 2:
        rate = float(np.median([abs(r["plateau_deg_s"]) for r in long])) / 0.5
        dead = float(np.median([r["duration"] - abs(r["turned_deg"]) / (rate * 0.5) for r in long
                                if np.isfinite(r["turned_deg"])]))
        print(f"Turn rate {rate:.1f} deg/s per unit angular, dead time {dead:.2f} s")
        out.update(deg_per_s_per_angular=round(rate, 2), turn_dead_time_s=round(float(np.clip(dead, 0, 1)), 3))
        for sign, label in ((1, "left"), (-1, "right")):
            side = [abs(r["plateau_deg_s"]) for r in long if r["sign"] == sign]
            if side:
                out[f"{label}_deg_per_s_per_angular"] = round(float(np.median(side)) / 0.5, 2)
    return out


def test_straight(rec: Recorder, args) -> dict:
    confirm(f"straight: the rover drives forward at linear {args.linear} for {args.seconds} s. Mark its start "
            "position (e.g. the front wheel axle) on the floor.", args.yes)
    rec.wait(1.5)
    t0 = rec.command(args.linear, 0.0)
    rec.wait(args.seconds)
    t1 = rec.command(0.0, 0.0)
    rec.wait(2.5)
    rpm = np.array([(r[5], np.mean(r[1:5])) for r in rec.rows["rpms"] if t0 <= r[0] <= t1 + 2.0]) if rec.rows["rpms"] else np.zeros((0, 2))
    out = {"straight": {"seconds": args.seconds, "linear": args.linear}}
    if len(rpm) >= 3:
        moving = np.abs(rpm[:, 1]) > 5
        mean_rpm = float(np.median(rpm[moving, 1])) if moving.any() else 0.0
        revs = mean_rpm / 60.0 * args.seconds
        out["straight"]["median_rpm"] = round(mean_rpm, 1)
        print(f"Median wheel speed {mean_rpm:.1f} rpm while moving")
    measured = args.distance
    if measured is None and not args.yes:
        text = input("Measured distance travelled in metres (empty to skip): ").strip()
        measured = float(text) if text else None
    if measured:
        out["straight"]["measured_m"] = measured
        out["straight"]["m_per_s"] = round(measured / args.seconds, 3)
        out["m_per_s_per_command"] = round(measured / args.seconds / args.linear, 3)
        if len(rpm) >= 3 and abs(mean_rpm) > 5:
            out["m_per_rev"] = round(measured / revs, 4)
            print(f"m_per_rev = {out['m_per_rev']} (current default {OdometryModel().m_per_rev})")
    return out


def test_spin360(rec: Recorder, args) -> dict:
    confirm("spin360: a full left turn in measured pulses (gyro only). Note where the rover faces now; "
            "it should face the same way at the end.", args.yes)
    model = OdometryModel.load(args.results)
    controller = TurnController(rec.robot, TurnModel(model.deg_per_s_per_angular, model.turn_dead_time_s),
                                TurnConfig(max_pulse_deg=90.0, tolerance_deg=5.0, max_pulses=6))
    report = controller.turn(360.0)
    print(json.dumps({"pulses": report.pulses, "gyro_turned": round(report.turned_deg, 1),
                      "seconds": round(report.seconds, 1), "log": report.log}, indent=1))
    print("If the rover does not face its starting direction, the gyro scale is off by "
          "(visible error / 360).")
    return {"spin360": {"gyro_turned": report.turned_deg, "pulses": report.pulses,
                        "learned_deg_per_s_per_angular": round(controller.model.deg_per_s_per_angular, 2)}}


def _p(values, q):
    return round(float(np.percentile(values, q)), 3) if len(values) else None


TESTS = {"check": test_check, "rpm-signs": test_rpm_signs, "latency": test_latency, "turn-rate": test_turn_rate,
         "straight": test_straight, "spin360": test_spin360}


def run_tests(robot, names: list[str], args, out: Path) -> dict:
    """Run calibration tests on any Robot (the rover, or the simulator for a dry run)."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    results = json.loads(out.read_text()) if out.exists() else {}
    for name in names:
        rec = Recorder(robot, OUTPUTS_DIR / "calibration" / f"{name}-{stamp}.jsonl")
        try:
            found = TESTS[name](rec, args)
        finally:
            robot.command(0.0, 0.0)
            rec.close()
        results.update(found)
        results.setdefault("history", []).append({"test": name, "time": stamp})
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=1, default=str))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("test", choices=[*TESTS, "all"])
    parser.add_argument("--url", default=SDK_URL)
    parser.add_argument("--yes", action="store_true", help="do not ask before moving")
    parser.add_argument("--seconds", type=float, default=4.0, help="straight: driving time")
    parser.add_argument("--linear", type=float, default=0.4, help="straight: linear command")
    parser.add_argument("--distance", type=float, default=None, help="straight: measured metres")
    parser.add_argument("--out", type=Path, default=CALIBRATION)
    parser.add_argument("--simulate", action="store_true", help="dry run on the simulated rover (no hardware)")
    args = parser.parse_args()

    names = ["check", "rpm-signs", "latency", "turn-rate", "spin360"] if args.test == "all" else [args.test]
    if args.simulate:
        from ..nav.sim import SimConfig, SimRobot

        robot = SimRobot(SimConfig(rate_error=0.15, command_delay=0.6), seed=0)
        args.yes = True
        args.distance = args.distance or 0.4 * 1.28 * args.seconds
        out = OUTPUTS_DIR / "calibration_simulated.json"
    else:
        robot = SdkRobot(args.url)
        out = args.out
    args.results = out
    try:
        run_tests(robot, names, args, out)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        robot.close()
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
