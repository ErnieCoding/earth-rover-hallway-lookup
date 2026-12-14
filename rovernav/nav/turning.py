"""Corner turns with late frames: stop, wait until the camera shows the rover at rest, turn in a
measured pulse, and repeat.

Why: frames arrive 0.6-1.3 s after capture and commands take effect ~0.5-1.1 s after sending. A rover
that turns continuously until the image looks right keeps turning for 1.5-2.5 s after the decision,
i.e. 60-100 degrees of overshoot at full turn rate.

Stop-settle-pulse (the strategy used):
1. Stop and settle: wait until the video has shown the motion end, i.e. moving frames followed by two
   consecutive *new* frames that barely differ (mean grey difference < 1.0; standing still measures
   <= 0.95, driving >= 1.3, turning >= 1.8). That proves the frames now show the rover at rest,
   whatever the current frame age. The gyro bias is re-measured during this still period.
2. Pulse: command an in-place turn for a duration computed from the turn-rate model (dead time + angle
   / rate). The first pulse covers 80% of the corner so it cannot overshoot even if the model is 20% off.
3. Settle again, then measure what actually happened: gyro (integrated after its 0.42 s delay has
   passed) and, when available, vision (keypoint shift against the map keyframe taken after the corner,
   valid once the views overlap). The turn-rate model is updated from each pulse, so later pulses are
   accurate on this floor and battery level.
4. Repeat with the remaining angle until within tolerance.

Alternatives compared in experiments/turn_strategies.py on the delay-matched simulator: one open-loop
timed turn, continuous turning until vision says aligned, slow continuous turning, and gyro-predicted
stopping (a Smith predictor).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..data.quality import LiveFrameCheck
from .robot import Frame, Robot

STILL_MOTION = 1.0  # mean grey difference between consecutive frames (256x144): standing still <= 0.95
MOVING_MOTION = 1.3  # driving measures >= 1.26 (10th percentile), turning in place >= 1.8
GYRO_DELAY_S = 0.42  # gyro samples reach the computer this late


@dataclass
class TurnConfig:
    angular_command: float = 0.5
    first_fraction: float = 0.8
    later_fraction: float = 0.95
    max_pulse_deg: float = 70.0
    min_pulse_deg: float = 3.0
    tolerance_deg: float = 6.0
    settle_min_s: float = 0.8  # earliest "settled" after the stop, if the video showed the motion end
    settle_quiet_s: float = 2.2  # if no motion was seen: command delay + spin-down + oldest frame age
    settle_max_s: float = 6.0  # give up waiting (frozen video); the gyro reading is still used
    stopped_after_s: float = 1.6  # a stop has surely taken effect (command delay <= 1.0 s + spin-down)
    bias_window_s: float = 0.3  # and the gyro must have delivered this much still time after that
    wait_for_video: bool = True  # False: settle on the gyro alone (gyro-only turns, ~1 s faster)
    still_frames: int = 2
    max_pulses: int = 8
    vision_trust_deg: float = 25.0  # ignore a vision reading this far from the gyro's
    learn_rate: float = 0.5


@dataclass
class TurnModel:
    """Expected rotation for an in-place turn command; refined after every pulse."""

    deg_per_s_per_angular: float = 80.0
    dead_time_s: float = 0.35

    def duration(self, deg: float, angular: float) -> float:
        return self.dead_time_s + abs(deg) / (self.deg_per_s_per_angular * abs(angular))

    def learn(self, commanded_s: float, angular: float, turned_deg: float, rate: float) -> None:
        # Only pulses well past the dead time (which varies by +-0.2 s) say anything about the rate;
        # short ones taught it 128 deg/s on 2026-12-13
        moving_s = commanded_s - self.dead_time_s
        if moving_s > 0.4 and abs(turned_deg) > 5:
            observed = abs(turned_deg) / (moving_s * abs(angular))
            self.deg_per_s_per_angular += rate * (observed - self.deg_per_s_per_angular)


@dataclass
class TurnReport:
    target_deg: float
    turned_deg: float = 0.0
    residual_deg: float = float("nan")  # vision's remaining angle at the end, if measured
    pulses: int = 0
    seconds: float = 0.0
    success: bool = False
    log: list = field(default_factory=list)


class TurnController:
    def __init__(self, robot: Robot, model: TurnModel | None = None, cfg: TurnConfig | None = None) -> None:
        self.robot = robot
        self.model = model or TurnModel()
        self.cfg = cfg or TurnConfig()
        self.last_settle: dict = {}

    def settle(self, since: float) -> Frame | None:
        """Wait until new frames show the rover standing still (see module docstring).

        `since` is when the last command change (the stop) was sent. Still frames only count once
        the video has shown the motion ending (moving frames, then still ones), or, if no motion was
        seen, once enough time has passed for any motion to have reached the video (settle_quiet_s).
        """
        robot, cfg = self.robot, self.cfg
        check = LiveFrameCheck()
        still, saw_motion, last = 0, False, None
        while True:
            now = robot.now()
            robot.telemetry()
            frame = robot.frame()
            if frame is not None and frame is not last:
                info = check(frame.jpeg, frame.image)
                if not info["repeat"] and np.isfinite(info["motion"]):
                    if info["motion"] >= MOVING_MOTION:
                        saw_motion, still = True, 0
                    elif info["motion"] < STILL_MOTION:
                        still += 1
                    else:
                        still = 0
                last = frame
            waited = now - since
            video_still = still >= cfg.still_frames and (
                (saw_motion and waited >= cfg.settle_min_s) or waited >= cfg.settle_quiet_s)
            # The gyro must also have delivered samples from after the rotation ended, or its
            # heading misses the end of the turn (samples come in bursts, 0.4-0.9 s late)
            gyro = getattr(robot, "gyro", None)
            gyro_done = gyro is None or (gyro.latest_sample_t or -np.inf) >= since + cfg.stopped_after_s + cfg.bias_window_s
            done = (video_still or not cfg.wait_for_video) and gyro_done
            if done or waited > cfg.settle_max_s:
                if gyro is not None:
                    # Samples surely taken at rest: after the stop reached the wheels and spun down
                    gyro.estimate_bias(since + cfg.stopped_after_s, now)
                self.last_settle = {"seconds": round(waited, 2), "saw_motion": saw_motion,
                                    "video_still": video_still, "gyro_done": gyro_done, "timed_out": not done}
                return last
            robot.sleep(0.05)

    def pulse(self, deg: float) -> float:
        """In-place turn of roughly `deg` degrees (positive = left). Returns the commanded duration."""
        robot, cfg = self.robot, self.cfg
        angular = cfg.angular_command * np.sign(deg)
        # A pulse shorter than the dead time + 0.2 s may not move the rover at all (0.5 s pulses turned
        # 0-13 degrees on 2026-12-13, making corners wobble for 7 pulses)
        duration = max(self.model.duration(deg, angular), self.model.dead_time_s + 0.2)
        start = robot.now()
        robot.command(0.0, angular)
        while robot.now() - start < duration:
            robot.telemetry()
            robot.sleep(0.05)
        robot.command(0.0, 0.0)
        return duration

    def turn(self, target_deg: float, measure=None) -> TurnReport:
        """Turn in place by target_deg (positive = left/counter-clockwise).

        measure(frame) -> remaining degrees to the target view (positive = still need to turn left),
        or None when vision cannot tell (no overlap with the reference view yet).
        """
        robot, cfg = self.robot, self.cfg
        report = TurnReport(target_deg)
        start_time = robot.now()
        robot.command(0.0, 0.0)
        self.settle(robot.now())
        gyro = robot.gyro
        yaw0 = gyro.yaw
        remaining = target_deg
        while report.pulses < cfg.max_pulses and abs(remaining) > cfg.tolerance_deg:
            fraction = cfg.first_fraction if report.pulses == 0 else cfg.later_fraction
            deg = float(np.clip(remaining * fraction, -cfg.max_pulse_deg, cfg.max_pulse_deg))
            if abs(deg) < cfg.min_pulse_deg:
                deg = cfg.min_pulse_deg * np.sign(deg)
            before = gyro.yaw
            commanded = self.pulse(deg)
            frame = self.settle(robot.now())
            turned_now = gyro.yaw - before
            self.model.learn(commanded, cfg.angular_command, turned_now, cfg.learn_rate)
            report.pulses += 1
            report.turned_deg = gyro.yaw - yaw0
            remaining = target_deg - report.turned_deg
            vision = measure(frame) if (measure is not None and frame is not None) else None
            if vision is not None and abs(vision - remaining) <= cfg.vision_trust_deg:
                remaining = float(vision)
                report.residual_deg = remaining
            report.log.append({"pulse_deg": round(deg, 1), "commanded_s": round(commanded, 2),
                               "gyro_turned": round(turned_now, 1), "remaining": round(remaining, 1),
                               "vision": None if vision is None else round(float(vision), 1),
                               "rate_model": round(self.model.deg_per_s_per_angular, 1)})
        report.success = abs(remaining) <= cfg.tolerance_deg
        report.seconds = robot.now() - start_time
        return report


# --- Alternatives, for comparison only (experiments/turn_strategies.py) ---------------------------

def turn_open_loop(robot: Robot, model: TurnModel, target_deg: float, angular: float = 0.5) -> float:
    """One timed turn from the rate model; no feedback. Returns seconds taken."""
    start = robot.now()
    controller = TurnController(robot, model)
    controller.settle(robot.now())
    controller.cfg.angular_command = angular
    controller.pulse(target_deg)
    controller.settle(robot.now())
    return robot.now() - start


def turn_until_vision(robot: Robot, target_deg: float, measure, angular: float = 0.5, tol: float = 6.0,
                      timeout: float = 30.0) -> float:
    """Turn continuously and stop when the newest frame says aligned (ignores the frame delay)."""
    start = robot.now()
    robot.command(0.0, angular * np.sign(target_deg))
    while robot.now() - start < timeout:
        robot.telemetry()
        frame = robot.frame()
        remaining = measure(frame) if frame is not None else None
        if remaining is not None and remaining * np.sign(target_deg) <= tol:
            break
        robot.sleep(0.05)
    robot.command(0.0, 0.0)
    TurnController(robot).settle(robot.now())
    return robot.now() - start


def turn_gyro_predictive(robot: Robot, target_deg: float, model: TurnModel, angular: float = 0.5,
                         gyro_delay: float = 0.42, command_delay: float = 0.6, timeout: float = 30.0) -> float:
    """Turn continuously; predict the current heading from the (delayed) gyro and stop early enough
    that the rotation still to come during the command delay lands on the target (Smith predictor)."""
    start = robot.now()
    controller = TurnController(robot, model)
    controller.settle(robot.now())
    yaw0 = robot.gyro.yaw
    rate = model.deg_per_s_per_angular * angular
    robot.command(0.0, angular * np.sign(target_deg))
    while robot.now() - start < timeout:
        robot.telemetry()
        predicted = robot.gyro.yaw - yaw0 + np.sign(target_deg) * rate * gyro_delay
        if abs(predicted) + rate * command_delay >= abs(target_deg):
            break
        robot.sleep(0.05)
    robot.command(0.0, 0.0)
    controller.settle(robot.now())
    return robot.now() - start
