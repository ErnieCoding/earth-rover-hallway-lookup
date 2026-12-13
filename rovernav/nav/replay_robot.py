"""A recorded drive played back as a Robot, for running the navigator offline in shadow mode.

Frames appear when they were received during the recording, telemetry rows when the host received
them, and the recorded commands drive the odometer (replay_linear). Commands from the navigator
are ignored: the rover does what it did in the recording. Each frame carries its index, so a log can
be compared with the drive's own route positions afterwards.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..data.runs import Run
from .robot import Frame, GyroIntegrator, Robot

SENSORS = ("gyros", "accels", "rpms")


class ReplayRobot(Robot):
    def __init__(self, path, start_s: float = 0.0, frame_lag_s: float = 0.0, frame_hook=None) -> None:
        """frame_hook(image, index) -> image lets a test alter the recorded frames (e.g. draw cones)."""
        self.run = Run(path)
        self.frame_hook = frame_hook
        self.times = self.run.front_times
        self.t = float(self.times[0] + start_s)
        self.end = float(self.times[-1])
        self.sensors = {name: self.run.sensor(name) for name in SENSORS}
        self.controls = self.run.sensor("controls")
        self.sent = {name: -np.inf for name in SENSORS}
        self.gyro = GyroIntegrator()
        self.index = -1
        self.current: Frame | None = None
        self.commands: list = []

    def frame(self) -> Frame | None:
        i = int(np.searchsorted(self.times, self.t, side="right") - 1)
        if i < 0:
            return None
        if i != self.index:
            self.index = i
            jpeg, image = self.run.front_jpeg(i), self.run.front(i)
            if self.frame_hook is not None:
                image = self.frame_hook(image, i)
                jpeg = cv2.imencode(".jpg", image)[1].tobytes()
            self.current = Frame(jpeg, image, float(self.times[i]), {"index": i})
        return self.current

    def rear_frame(self) -> Frame | None:
        if not self.run.has_rear or self.index < 0:
            return None
        image = self.run.rear(self.run.rear_index(self.index))
        return None if image is None else Frame(b"", image, float(self.times[self.index]))

    def telemetry(self) -> dict:
        out = {}
        for name, rows in self.sensors.items():
            if len(rows) == 0 or "host_received" not in rows.dtype.names:
                continue
            new = rows[(rows["host_received"] > self.sent[name]) & (rows["host_received"] <= self.t)]
            self.sent[name] = self.t
            if name == "rpms":
                out[name] = [[r["front_left"], r["front_right"], r["rear_left"], r["rear_right"], r["t"]] for r in new]
            else:
                out[name] = [[r["x"], r["y"], r["z"], r["t"]] for r in new]
        self.gyro.add(out.get("gyros"))
        return out

    def replay_linear(self) -> float:
        """The linear command the recording sent most recently."""
        c = self.controls
        if len(c) == 0:
            return 0.0
        i = int(np.searchsorted(c["timestamp"], self.t, side="right") - 1)
        return float(c["linear"][i]) if i >= 0 else 0.0

    def command(self, linear: float, angular: float) -> None:
        self.commands.append((self.t, linear, angular))

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += max(seconds, 0.0)

    @property
    def finished(self) -> bool:
        return self.t >= self.end

    def close(self) -> None:
        self.run.close()
