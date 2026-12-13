"""Reasons to stop, checked every control tick.

frozen video   no new frame for `frozen_s` (repeated frames do not count as new). Driving on would be
               blind; the recordings have freezes of several seconds.
stalled        driving was commanded for a while, but the view has not changed and the wheels report
               (almost) no rotation: the rover is pushing against something. Wheel speed alone is not
               enough: one recording reported 0 rpm in 45% of samples while driving normally.
bump           a horizontal acceleration spike larger than anything in the recordings (max 1.0 g, most
               drives below 0.5 g). Telemetry covers only ~20% of the time, so a bump can be missed;
               this is a backup, not the main obstacle signal.
obstacle       the camera-based check (rovernav.vision.obstacles) flags the lane ahead on 2 of the last 3
               new frames (single frames are wrong ~3% of the time on clear floor, real obstacles persist).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .turning import STILL_MOTION


@dataclass
class SafetyConfig:
    frozen_s: float = 2.0
    stall_after_s: float = 2.0  # commanded forward for this long before a stall can be called
    stall_window_s: float = 1.5  # ... and the view static / wheels still for this long
    stall_rpm: float = 15.0  # forward driving is ~114 rpm
    bump_g: float = 1.2
    obstacle_votes: int = 2  # of the last 3 checked frames


class SafetyMonitor:
    def __init__(self, cfg: SafetyConfig | None = None, obstacle_check=None) -> None:
        self.cfg = cfg or SafetyConfig()
        self.obstacle_check = obstacle_check
        self.last_new_frame: float | None = None
        self.driving_since: float | None = None
        self.last_moving_view: float | None = None
        self.last_moving_wheels: float | None = None
        self.accel_reference: np.ndarray | None = None
        self.bump_at: float | None = None
        self.newest = {"rpms": -np.inf, "accels": -np.inf}  # /data repeats the last message; skip seen rows
        self.obstacle_hits: deque = deque(maxlen=3)
        self.obstacle_m = float("inf")

    def note_command(self, now: float, linear: float) -> None:
        if linear > 0.05:
            if self.driving_since is None:
                self.driving_since = now
                self.last_moving_view = self.last_moving_wheels = now
        else:
            self.driving_since = None

    def note_frame(self, now: float, info: dict) -> None:
        """info from LiveFrameCheck for the newest frame."""
        if info["repeat"]:
            return
        self.last_new_frame = now
        if info["motion"] >= STILL_MOTION:
            self.last_moving_view = now

    def _new_rows(self, data: dict, name: str, width: int) -> np.ndarray:
        rows = [r for r in (data.get(name) or []) if isinstance(r, (list, tuple)) and len(r) >= width]
        if not rows:
            return np.zeros((0, width))
        a = np.asarray([r[:width] for r in rows], float)
        a = a[a[:, -1] > self.newest[name]]
        if len(a):
            self.newest[name] = a[:, -1].max()
        return a

    def note_telemetry(self, now: float, data: dict) -> None:
        rpms = self._new_rows(data, "rpms", 5)
        if len(rpms) and np.abs(rpms[:, :4]).mean(axis=1).max() >= self.cfg.stall_rpm:
            self.last_moving_wheels = now
        accels = self._new_rows(data, "accels", 4)
        if len(accels):
            if self.accel_reference is None:
                self.accel_reference = np.median(accels[:, :3], axis=0)
            ref = self.accel_reference
            horizontal = np.hypot(accels[:, 0] - ref[0], accels[:, 1] - ref[1])
            if horizontal.max() > self.cfg.bump_g:
                self.bump_at = now

    def note_obstacle(self, blocked: bool, nearest_m: float = float("inf")) -> None:
        """Result of the camera obstacle check on a new frame."""
        self.obstacle_hits.append(bool(blocked))
        self.obstacle_m = nearest_m if blocked else self.obstacle_m

    def check_frame(self, frame) -> None:
        """Run the obstacle check (if any) on a new frame while driving."""
        if self.obstacle_check is not None and frame is not None and self.driving_since is not None:
            result = self.obstacle_check(frame.image)
            self.note_obstacle(result.blocked, result.nearest_m)

    def check(self, now: float) -> str:
        cfg = self.cfg
        if self.last_new_frame is not None and now - self.last_new_frame > cfg.frozen_s:
            return "frozen_video"
        if self.bump_at is not None and now - self.bump_at < 1.0:
            return "bump"
        if self.driving_since is not None and now - self.driving_since > cfg.stall_after_s:
            view_static = self.last_moving_view is not None and now - self.last_moving_view > cfg.stall_window_s
            wheels_still = self.last_moving_wheels is not None and now - self.last_moving_wheels > cfg.stall_window_s
            if view_static and wheels_still:
                return "stalled"
        if sum(self.obstacle_hits) >= self.cfg.obstacle_votes:
            return "obstacle"
        return "ok"
