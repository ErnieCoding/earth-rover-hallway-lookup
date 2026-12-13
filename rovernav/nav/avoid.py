"""Getting around an obstacle in the path (a cone in the middle of the corridor, a box, a person).

The rover cannot see itself sideways (no lateral position), and its frames are ~1 s late, so the
manoeuvre is a measured side-step built from the same pieces as corner turns, not a continuous
steer-by-image:

    stop, settle, measure the obstacle on fresh frames (distance to where it meets the floor, and
    its left/right extent)
    pick the side: away from the obstacle's offset from the rover's line (it is usually in the middle)
    turn out by theta  -> drive diagonally until shifted sideways enough to clear it
    turn back to the route heading -> drive past it
    turn in by theta  -> drive diagonally back to the original line
    turn back to the route heading

Headings are absolute (gyro, relative to the heading before the manoeuvre), so turn errors do not
add up, and the sideways offset is tracked from distance x sin(heading) of every leg, so the return
leg undoes what the outward leg actually did. Each new frame is checked during the legs: anything
within `stop_m` ahead (a wall while driving diagonally, a second obstacle) stops the manoeuvre.

Progress along the route is reported (`on_progress`) so the route filter can follow; visual updates
should be paused while the rover faces away from the route direction.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .odometer import Odometer
from .turning import TurnConfig, TurnController


@dataclass
class Obstacle:
    distance: float  # metres ahead to where it meets the floor (its near edge)
    left: float  # lateral extent, metres, right positive
    right: float
    source: str = "depth"  # "cone" (colour detector) or "depth" (free-space check)

    @property
    def centre(self) -> float:
        return 0.5 * (self.left + self.right)

    @property
    def width(self) -> float:
        return max(self.right - self.left, 0.0)


@dataclass
class AvoidConfig:
    rover_half_width_m: float = 0.17  # EarthRover Mini is ~0.3 m wide
    margin_m: float = 0.2  # clearance kept on each side (covers ~10 cm of side-step error)
    nudge_m: float = 0.15  # extra sideways step when the obstacle is still in the way while passing
    max_nudges: int = 2
    min_obstacle_depth_m: float = 0.25  # a cone seen from the front is as deep as it is wide
    pass_extra_m: float = 0.45  # keep going this far beyond its far edge before turning back
    min_angle_deg: float = 25.0
    max_angle_deg: float = 60.0
    speed: float = 0.3  # linear command during the manoeuvre
    stop_m: float = 0.35  # stop the manoeuvre if anything is this close ahead
    lane_m: float = 0.3


@dataclass
class AvoidReport:
    success: bool
    side: str = ""
    shift_m: float = 0.0
    angle_deg: float = 0.0
    progress_m: float = 0.0  # distance gained along the route
    final_offset_m: float = 0.0  # estimated sideways offset left at the end (should be ~0)
    reason: str = ""
    legs: list = field(default_factory=list)


def plan(ob: Obstacle, cfg: AvoidConfig, prefer: str | None = None) -> dict:
    """Side, sideways shift (m, + = right), turn-out angle and the leg lengths."""
    hw = cfg.rover_half_width_m + cfg.margin_m
    shift_left = min(ob.left - hw, 0.0)  # move this far right (negative = left) to pass on the left
    shift_right = max(ob.right + hw, 0.0)
    if prefer in ("left", "right"):
        side = prefer
    elif ob.centre > 0.05:
        side = "left"
    elif ob.centre < -0.05:
        side = "right"
    else:
        side = "left" if abs(shift_left) <= abs(shift_right) else "right"
    shift = shift_left if side == "left" else shift_right
    room = max(ob.distance - 0.25, 0.15)  # sideways shift must be done before reaching it
    angle = float(np.clip(np.degrees(np.arctan2(abs(shift), room)) + 5.0, cfg.min_angle_deg, cfg.max_angle_deg))
    depth = max(ob.width, cfg.min_obstacle_depth_m)
    return {"side": side, "shift": float(shift), "angle": angle, "depth": depth}


class Avoider:
    def __init__(self, robot, odometer: Odometer, turner: TurnController | None = None,
                 cfg: AvoidConfig | None = None, command=None, sense=None, perceive=None, on_progress=None,
                 on_heading=None, route_heading=None) -> None:
        """command(linear, angular) sends a command (default: robot + odometer); sense() returns a new
        frame or None (default: telemetry + odometer update + newest frame); perceive(frame) returns
        the nearest Obstacle in the lane or None; on_progress(ds) gets distance gained along the route;
        on_heading(deg) gets the heading relative to the route (0 = along it); route_heading(frame) gives
        the degrees to turn to face along the route, measured against the map (None if it cannot tell).
        With it, every turn back onto the route heading is checked by vision and re-anchors the gyro, so
        gyro error does not build up over the manoeuvre's four turns."""
        self.robot = robot
        self.odometer = odometer
        self.cfg = cfg or AvoidConfig()
        self.turner = turner or TurnController(robot, cfg=TurnConfig(tolerance_deg=5.0, first_fraction=0.9,
                                                                    wait_for_video=False))
        self.command = command or self._command
        self.sense = sense or self._sense
        self.perceive = perceive
        self.on_progress = on_progress or (lambda ds: None)
        self.on_heading = on_heading or (lambda deg: None)
        self.route_heading = route_heading
        self.vision_turner = TurnController(robot, self.turner.model, TurnConfig(tolerance_deg=4.0, first_fraction=0.9))
        self._last = None

    def _command(self, linear: float, angular: float = 0.0) -> None:
        self.odometer.command(self.robot.now(), linear)
        self.robot.command(linear, angular)

    def _sense(self):
        self.odometer.update(self.robot.now(), self.robot.telemetry() or {})
        frame = self.robot.frame()
        if frame is None or frame is self._last:
            return None
        self._last = frame
        return frame

    def heading(self) -> float:
        return self.robot.gyro.yaw - self.yaw0

    def turn_to(self, target: float) -> None:
        self.command(0.0, 0.0)
        self.on_heading(self.heading())
        if target == 0.0 and self.route_heading is not None:
            report = self.vision_turner.turn(-self.heading(), self.route_heading)
            if np.isfinite(report.residual_deg):
                # Vision says how far the route direction still is: make that the new zero
                self.yaw0 = self.robot.gyro.yaw + report.residual_deg
        else:
            self.turner.turn(target - self.heading())
        self.odometer.update(self.robot.now(), {})
        self.on_heading(self.heading())

    def drive(self, distance: float) -> tuple[float, bool]:
        """Drive `distance` metres along the current heading. Returns (driven, stopped early)."""
        cfg, model = self.cfg, self.odometer.model
        start = self.odometer.distance
        coast = cfg.speed * model.m_per_s_per_command * self.odometer.scale * model.command_delay_s
        blocked = False
        self.command(cfg.speed, 0.0)
        while True:
            frame = self.sense()
            if frame is not None and self.perceive is not None:
                ob = self.perceive(frame)
                # Only what is in the rover's own path counts: the obstacle being passed is beside it
                footprint = cfg.rover_half_width_m + 0.03
                if ob is not None and ob.distance <= cfg.stop_m and ob.left <= footprint and ob.right >= -footprint:
                    blocked = True
                    break
            if self.odometer.distance - start + coast >= distance:
                break
            self.robot.sleep(0.05)
        self.command(0.0, 0.0)
        # Let the stop reach the wheels so the odometer has counted the coasting too
        end = self.robot.now() + model.command_delay_s + 0.3
        while self.robot.now() < end:
            self.sense()
            self.robot.sleep(0.05)
        return self.odometer.distance - start, blocked

    def run(self, ob: Obstacle, prefer: str | None = None) -> AvoidReport:
        cfg = self.cfg
        p = plan(ob, cfg, prefer)
        report = AvoidReport(False, p["side"], p["shift"], p["angle"])
        if abs(p["shift"]) < 0.05:
            report.success, report.reason = True, "already clear"
            return report
        self.yaw0 = self.robot.gyro.yaw
        out = p["angle"] if p["side"] == "left" else -p["angle"]  # left turns are positive
        offset = 0.0  # sideways position, metres, + = right of the original line

        def leg(target_heading: float, length: float, name: str) -> bool:
            nonlocal offset
            self.turn_to(target_heading)
            h = np.radians(self.heading())
            driven, blocked = self.drive(length)
            offset += -driven * np.sin(h)  # heading left (+) moves the rover left (- right)
            along = driven * np.cos(h)
            report.progress_m += along
            self.on_progress(along)
            report.legs.append({"leg": name, "heading": round(float(np.degrees(h)), 1), "driven": round(driven, 2),
                                "offset": round(offset, 2), "blocked": blocked})
            return not blocked

        # Out: diagonal until shifted sideways by the planned amount (from the actual heading)
        self.turn_to(out)
        h = np.radians(self.heading())
        length = abs(p["shift"]) / max(abs(np.sin(h)), 0.2)
        report.legs.append({"leg": "turn_out", "heading": round(float(np.degrees(h)), 1)})
        driven, blocked = self.drive(length)
        offset += -driven * np.sin(h)
        report.progress_m += driven * np.cos(h)
        self.on_progress(driven * np.cos(h))
        report.legs.append({"leg": "out", "driven": round(driven, 2), "offset": round(offset, 2), "blocked": blocked})
        if blocked:
            report.reason = "blocked while stepping aside"
            return self._finish(report, offset)
        # Past: along the route heading until beyond the obstacle's far edge. If it is still in the
        # way (the side-step came up short), step a little further aside and carry on
        remaining = max(0.2, ob.distance + p["depth"] + cfg.pass_extra_m - report.progress_m)
        nudges = 0
        while remaining > 0.05:
            before = report.progress_m
            ok = leg(0.0, remaining, "past")
            remaining -= report.progress_m - before
            if ok:
                break
            if nudges >= cfg.max_nudges:
                report.reason = "blocked while passing"
                return self._finish(report, offset)
            nudges += 1
            side_sign = 1.0 if out > 0 else -1.0
            self.turn_to(out)
            h = np.radians(self.heading())
            driven, blocked = self.drive(cfg.nudge_m / max(abs(np.sin(h)), 0.2))
            offset += -driven * np.sin(h)
            report.progress_m += driven * np.cos(h)
            remaining -= driven * np.cos(h)
            self.on_progress(driven * np.cos(h))
            report.legs.append({"leg": "nudge", "driven": round(driven, 2), "offset": round(offset, 2),
                                "blocked": blocked, "side": side_sign})
            if blocked:
                report.reason = "blocked while stepping aside"
                return self._finish(report, offset)
        # Back: diagonal towards the original line, as far as the offset actually reached
        self.turn_to(-out)
        h = np.radians(self.heading())
        length = abs(offset) / max(abs(np.sin(h)), 0.2)
        driven, blocked = self.drive(length)
        offset += -driven * np.sin(h)
        report.progress_m += driven * np.cos(h)
        self.on_progress(driven * np.cos(h))
        report.legs.append({"leg": "back", "heading": round(float(np.degrees(h)), 1), "driven": round(driven, 2),
                            "offset": round(offset, 2), "blocked": blocked})
        self.turn_to(0.0)
        report.success = not blocked
        report.reason = "blocked while returning" if blocked else "passed"
        return self._finish(report, offset)

    def _finish(self, report: AvoidReport, offset: float) -> AvoidReport:
        self.command(0.0, 0.0)
        if not report.success:
            self.turn_to(0.0)  # never leave the rover facing a wall
        report.final_offset_m = round(float(offset), 3)
        report.progress_m = round(float(report.progress_m), 3)
        return report


def lane_obstacle(cones: list[dict], depth_result=None, lane_m: float = 0.3, focal_px: float = 535.0,
                  frame_width: int = 1024) -> Obstacle | None:
    """The nearest obstacle in the rover's lane from the cone detector and/or the depth check."""
    found = []
    for c in cones:
        width = max(c["box"][2] / (focal_px * frame_width / 1024) * c["distance"], 0.1)
        left, right = c["lateral"] - width / 2, c["lateral"] + width / 2
        if left <= lane_m and right >= -lane_m:
            found.append(Obstacle(c["distance"], left, right, "cone"))
    if depth_result is not None and np.isfinite(depth_result.nearest_m):
        left = depth_result.left_m if np.isfinite(depth_result.left_m) else -0.15
        right = depth_result.right_m if np.isfinite(depth_result.right_m) else 0.15
        found.append(Obstacle(depth_result.nearest_m, left, right, "depth"))
    return min(found, key=lambda o: o.distance) if found else None


class ObstacleVotes:
    """An obstacle counts once seen in 2 of the last 3 new frames (single frames are sometimes wrong,
    real obstacles persist). add() returns the newest sighting when confirmed, else None."""

    def __init__(self, needed: int = 2, window: int = 3) -> None:
        from collections import deque

        self.needed = needed
        self.recent = deque(maxlen=window)

    def add(self, ob: Obstacle | None) -> Obstacle | None:
        self.recent.append(ob)
        seen = [o for o in self.recent if o is not None]
        return ob if ob is not None and len(seen) >= self.needed else None

    def clear(self) -> None:
        self.recent.clear()
