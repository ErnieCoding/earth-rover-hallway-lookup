"""Distance travelled and heading from wheel RPM, drive commands and the gyro.

What the recordings show (all 15 runs with telemetry):
- Forward at linear 0.5: all four wheels ~+114 rpm. Arcs: both sides positive, inner side slower.
- In-place left turn: left wheels -10 to -31 rpm, right wheels +16 to +34 rpm.
- Right-side RPM is never negative in any recording, and no run contains an in-place right turn,
  so whether the right sensor reports direction is unknown (`python -m rovernav.tools.calibrate
  rpm-signs` answers it). Distance therefore ignores wheel speed whenever the command is a turn
  in place, which makes the sign irrelevant.
- Telemetry arrives in bursts (~5 samples at 50 Hz, then ~0.42 s gap, ~23% coverage) and can stop
  entirely; distance falls back to a command-based speed model over gaps longer than max_gap_s.
- Gyro z is yaw in deg/s (gravity is on accel z), bias about -0.9 deg/s.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .quality import flatline_mask


@dataclass
class OdometryModel:
    # Metres travelled per wheel revolution. Calibrated so the four full recorded laps measure the
    # surveyed 131.8 m (see calibrate_wheel_scale); an EarthRover Mini wheel is ~0.105 m across.
    m_per_rev: float = 0.338
    # Ground speed per unit linear command when telemetry is missing (114 rpm at 0.5 command)
    m_per_s_per_command: float = 0.338 * 114 / 60 / 0.5
    # Command to wheel response delay (cross-correlation of commands and rpm, median over runs)
    command_delay_s: float = 0.5
    # Longest telemetry gap bridged by interpolation before the command model takes over
    max_gap_s: float = 1.0
    # Yaw rate per unit angular command during in-place turns (deg/s), and the dead time before a
    # turn pulse starts rotating. Defaults are rough; rovernav.tools.calibrate turn-rate measures them.
    deg_per_s_per_angular: float = 80.0
    turn_dead_time_s: float = 0.35

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path | None) -> "OdometryModel":
        if path is None or not Path(path).exists():
            return cls()
        known = {k: v for k, v in json.loads(Path(path).read_text()).items() if k in cls.__dataclass_fields__}
        return cls(**known)


def _command_at(controls: np.ndarray, times: np.ndarray, delay: float) -> tuple[np.ndarray, np.ndarray]:
    """Linear and angular command in effect at each time (commands land `delay` s late)."""
    if len(controls) == 0:
        return np.zeros(len(times)), np.zeros(len(times))
    idx = np.clip(np.searchsorted(controls["timestamp"], times - delay, side="right") - 1, 0, len(controls) - 1)
    before = times - delay < controls["timestamp"][0]
    lin = np.where(before, 0.0, controls["linear"][idx])
    ang = np.where(before, 0.0, controls["angular"][idx])
    return lin.astype(float), ang.astype(float)


@dataclass
class Track:
    """Odometry of one run sampled on a time grid (seconds since the run's first frame)."""

    t: np.ndarray
    s: np.ndarray  # distance along the path (m), never decreasing while driving forward
    yaw: np.ndarray  # integrated gyro heading (deg, counter-clockwise positive)
    speed: np.ndarray  # m/s
    source: np.ndarray  # 0 = wheels, 1 = command model
    turns: list = field(default_factory=list)

    def at(self, times: np.ndarray, which: str = "s") -> np.ndarray:
        return np.interp(times, self.t, getattr(self, which))


def wheel_speed(run, model: OdometryModel, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Forward speed (m/s) on a time grid and which source produced it."""
    t_abs = grid + run.t0
    controls = run.sensor("controls")
    lin, ang = _command_at(controls, t_abs, model.command_delay_s)
    command_speed = lin * model.m_per_s_per_command

    rpms = run.sensor("rpms")
    speed = command_speed.copy()
    source = np.ones(len(grid), np.int8)
    if len(rpms) > 10:
        t = rpms["t"].astype(float)
        mean_rpm = (rpms["front_left"] + rpms["rear_left"] + rpms["front_right"] + rpms["rear_right"]) / 4.0
        bad = flatline_mask(t, np.c_[rpms["front_left"], rpms["front_right"]], min_s=2.0)
        all_zero_while_driving = np.mean(np.abs(mean_rpm) < 1) > 0.9 and np.mean(np.abs(lin) > 0.1) > 0.3
        # A zero reading while the command says drive is a dropped sample, not a stop: full/run_1
        # reads 0 in 45% of its samples while the video shows it moving. (Real stalls are caught
        # live by rovernav.nav.safety, which also checks that the camera view stopped changing.)
        lin_at_sample, _ = _command_at(controls, t, model.command_delay_s)
        dropped = (np.abs(mean_rpm) < 5) & (np.abs(lin_at_sample) > 0.1)
        bad |= dropped
        if not all_zero_while_driving and (~bad).sum() > 10:
            t, mean_rpm = t[~bad], mean_rpm[~bad]
            interp = np.interp(t_abs, t, mean_rpm)
            # Distance to the nearest real sample decides whether interpolation is trusted
            nearest = np.minimum(np.abs(t_abs - t[np.clip(np.searchsorted(t, t_abs), 0, len(t) - 1)]),
                                 np.abs(t_abs - t[np.clip(np.searchsorted(t, t_abs) - 1, 0, len(t) - 1)]))
            covered = nearest <= model.max_gap_s / 2
            rpm_speed = np.abs(interp) / 60.0 * model.m_per_rev * np.sign(np.where(lin != 0, lin, 1.0))
            speed = np.where(covered, rpm_speed, command_speed)
            source = np.where(covered, 0, 1).astype(np.int8)
    # A turn in place moves the rover nowhere, whatever the (possibly unsigned) wheel readings say
    in_place = (np.abs(lin) < 0.05) & (np.abs(ang) > 0.05)
    stopped = (np.abs(lin) < 0.01) & (np.abs(ang) < 0.01)
    speed = np.where(in_place, 0.0, speed)
    speed = np.where(stopped & (source == 1), 0.0, speed)
    return speed, source


def integrate_yaw(run, grid: np.ndarray, delay: float = 0.5) -> tuple[np.ndarray, float]:
    """Heading (deg) on the grid from gyro z, bias taken from samples recorded while stationary or straight."""
    gyros = run.sensor("gyros")
    if len(gyros) < 10:
        return np.zeros(len(grid)), 0.0
    t = gyros["t"].astype(float) - run.t0
    z = gyros["z"].astype(float)
    lin, ang = _command_at(run.sensor("controls"), t + run.t0, delay)
    quiet = np.abs(ang) < 0.01
    bias = float(np.median(z[quiet])) if quiet.sum() > 20 else float(np.median(z))
    rate = np.interp(grid, t, z - bias)
    dt = np.diff(grid, prepend=grid[0])
    return np.cumsum(rate * dt), bias


def detect_turns(run, track_t: np.ndarray, yaw: np.ndarray, min_angle: float = 30.0, merge_s: float = 6.0) -> list[dict]:
    """Corners: stretches of angular command, merged when close, kept if the heading changed by > min_angle."""
    controls = run.sensor("controls")
    if len(controls) == 0:
        return []
    tc = controls["timestamp"] - run.t0
    on = np.abs(controls["angular"]) > 0.1
    edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    segments = []
    for a, b in zip(edges[::2], edges[1::2]):
        direction = int(np.sign(controls["angular"][a]))
        start, end = float(tc[a]), float(tc[b - 1])
        if segments and start - segments[-1][1] < merge_s and direction == segments[-1][2]:
            segments[-1] = (segments[-1][0], end, direction)
        else:
            segments.append((start, end, direction))
    turns = []
    for start, end, direction in segments:
        i0 = np.searchsorted(track_t, start)
        i1 = min(np.searchsorted(track_t, end + 2.0), len(yaw) - 1)
        angle = float(yaw[i1] - yaw[i0])
        if abs(angle) >= min_angle and np.sign(angle) == direction:
            turn = {"t_start": start, "t_end": end + 1.0, "angle_deg": angle, "direction": "left" if direction > 0 else "right"}
            # A corner taken in two goes (stop, look, turn again) is one corner
            if turns and turns[-1]["direction"] == turn["direction"] and start - turns[-1]["t_end"] < merge_s:
                turns[-1]["t_end"] = turn["t_end"]
                turns[-1]["angle_deg"] = float(yaw[min(np.searchsorted(track_t, turn["t_end"] + 1.0), len(yaw) - 1)]
                                               - yaw[np.searchsorted(track_t, turns[-1]["t_start"])])
            else:
                turns.append(turn)
    return turns


def track_run(run, model: OdometryModel | None = None, dt: float = 0.05) -> Track:
    model = model or OdometryModel()
    grid = np.arange(0.0, float(run.elapsed[-1]) + dt, dt)
    speed, source = wheel_speed(run, model, grid)
    s = np.cumsum(speed * dt)
    yaw, _ = integrate_yaw(run, grid, model.command_delay_s)
    track = Track(grid, s, yaw, speed, source)
    track.turns = detect_turns(run, grid, yaw)
    for turn in track.turns:
        turn["s"] = float(np.interp(turn["t_start"], grid, s))
    return track


def calibrate_wheel_scale(runs, lap_length_m: float, model: OdometryModel | None = None) -> float:
    """m_per_rev such that each full lap measures lap_length_m (median over laps)."""
    model = model or OdometryModel()
    scales = []
    for run in runs:
        track = track_run(run, model)
        if track.s[-1] > 0:
            scales.append(model.m_per_rev * lap_length_m / track.s[-1])
    return float(np.median(scales))
