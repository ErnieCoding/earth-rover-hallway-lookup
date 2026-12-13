"""Distance travelled, live: the command model corrected by the wheels.

Each tick adds speed x dt, where speed is the linear command that reached the wheels (sent
`command_delay_s` earlier) times the metres-per-second-per-command of the odometry model. Wheel rpm,
when fresh, rescales that model (floor, battery, load), so a missing or zero rpm sample never stops
the count: one recording read 0 rpm in 45% of its samples while driving. In-place turns add nothing.

History is kept so the distance at any recent time can be read back: a camera frame shows the rover
where it was ~0.8 s ago, and the route filter must move by the distance between two frames' capture
times, not between their arrival times.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from ..data.odometry import OdometryModel


class Odometer:
    def __init__(self, model: OdometryModel | None = None, history_s: float = 30.0) -> None:
        self.model = model or OdometryModel()
        self.distance = 0.0
        self.scale = 1.0  # wheel-measured speed / command-model speed, smoothed
        self.commands: deque = deque()  # (time sent, linear)
        self.history: deque = deque()  # (time, distance)
        self.history_s = history_s
        self.last_t: float | None = None
        self.newest_rpm_t = -np.inf

    def command(self, now: float, linear: float) -> None:
        if not self.commands or self.commands[-1][1] != linear:
            self.commands.append((now, float(linear)))

    def _linear_at(self, t: float) -> float:
        value = 0.0
        for sent, linear in self.commands:
            if sent <= t:
                value = linear
            else:
                break
        return value

    def update(self, now: float, telemetry: dict | None = None) -> float:
        model = self.model
        if telemetry:
            self._learn_scale(telemetry.get("rpms") or [])
        if self.last_t is not None:
            dt = now - self.last_t
            linear = self._linear_at(now - dt / 2 - model.command_delay_s)  # command at mid-interval
            if abs(linear) > 0.05:
                self.distance += linear * model.m_per_s_per_command * self.scale * dt
        self.last_t = now
        self.history.append((now, self.distance))
        while self.history and self.history[0][0] < now - self.history_s:
            self.history.popleft()
        while len(self.commands) > 1 and self.commands[1][0] < now - self.history_s:
            self.commands.popleft()
        return self.distance

    def _learn_scale(self, rows) -> None:
        model = self.model
        for row in rows:
            if not isinstance(row, (list, tuple)) or len(row) < 5 or row[4] <= self.newest_rpm_t:
                continue
            self.newest_rpm_t = float(row[4])
            linear = self._linear_at(row[4] - model.command_delay_s)
            mean_rpm = float(np.mean(row[:4]))
            # Only straight driving with a plausible reading (zeros while driving are dropouts)
            if abs(linear) > 0.15 and abs(mean_rpm) > 5 and np.sign(mean_rpm) == np.sign(linear):
                ratio = (abs(mean_rpm) / 60 * model.m_per_rev) / (abs(linear) * model.m_per_s_per_command)
                if 0.5 < ratio < 1.5:
                    self.scale += 0.1 * (ratio - self.scale)

    def at(self, t: float) -> float:
        """Distance travelled at time t (interpolated from the history)."""
        if not self.history:
            return self.distance
        times = np.fromiter((h[0] for h in self.history), float)
        values = np.fromiter((h[1] for h in self.history), float)
        return float(np.interp(t, times, values))
