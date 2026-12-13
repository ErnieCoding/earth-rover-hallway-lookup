"""A simulated rover with the delays measured on the real one, for testing driving code offline.

What it reproduces:
- commands take effect `command_delay` s after they are sent (measured 0.4-0.6 s to the wheels,
  ~1.1 s end to end);
- frames are captured at 10 Hz but arrive `frame_age` s later (measured 0.6-1.3 s), with jitter;
- in-place turns rotate at a rate that differs from the controller's model by up to +-25%, with a
  dead time and an exponential spin-up;
- gyro and wheel-rpm samples (50 Hz; gyro bias and noise) arrive in bursts every 0.5 s, 0.42 s after
  they were taken;
- optionally the video freezes for a while (repeated frames), as in the recordings.
Frames are synthetic images whose content shifts with heading, so frame-difference checks work.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .robot import Frame, GyroIntegrator, Robot


@dataclass
class SimConfig:
    command_delay: float = 0.6
    frame_age: tuple = (0.6, 1.3)
    true_deg_per_s_per_angular: float = 80.0
    rate_error: float = 0.0  # +-fraction applied to the true turn rate
    dead_time: float = 0.3
    spin_up_tau: float = 0.15
    speed_per_linear: float = 1.28  # m/s per unit linear command (measured 0.64 m/s at 0.5)
    speed_error: float = 0.0  # +-fraction applied to the true speed
    gyro_bias: float = -0.9
    gyro_noise: float = 0.5
    telemetry_period: float = 0.5
    telemetry_delay: float = 0.42
    freeze: tuple | None = None  # (start, end) seconds with a frozen video stream
    track_m: float = 0.45  # effective wheel track for skid steering (matches the recorded turn rpm)
    m_per_rev: float = 0.338
    dt: float = 0.01


class SimRobot(Robot):
    def __init__(self, cfg: SimConfig | None = None, seed: int = 0) -> None:
        self.cfg = cfg or SimConfig()
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.x = self.y = self.yaw = 0.0
        self.yaw_rate = 0.0
        self.pending: deque = deque()  # (effective time, linear, angular)
        self.active = (0.0, 0.0)
        self.active_since = 0.0
        self.captured: deque = deque()  # (capture time, arrival time, yaw, x)
        self.next_capture = 0.0
        self.gyro_buffer: list = []
        self.rpm_buffer: list = []
        self.speed = 0.0
        self.next_telemetry = 0.0
        self.delivered: list = []
        self.gyro = GyroIntegrator()
        self.rate_scale = 1.0 + self.cfg.rate_error
        self.last_frame: Frame | None = None
        self.trace: list | None = None  # set to [] to record the true pose every step

    # --- simulation -------------------------------------------------------------------------
    def _step(self, until: float) -> None:
        cfg = self.cfg
        while self.t < until:
            while self.pending and self.pending[0][0] <= self.t:
                _, lin, ang = self.pending.popleft()
                if (lin, ang) != self.active:
                    # The motors' dead time applies when starting from standstill, not to every
                    # small change of a running command (steering corrections)
                    if self.active == (0.0, 0.0) or np.sign(ang) != np.sign(self.active[1]) and lin == 0.0:
                        self.active_since = self.t
                    self.active = (lin, ang)
            lin, ang = self.active
            running = self.t - self.active_since >= cfg.dead_time
            target_rate = ang * cfg.true_deg_per_s_per_angular * self.rate_scale if running else 0.0
            self.yaw_rate += (target_rate - self.yaw_rate) * min(1.0, cfg.dt / cfg.spin_up_tau)
            self.yaw += self.yaw_rate * cfg.dt
            target_speed = lin * cfg.speed_per_linear * (1 + cfg.speed_error) if running else 0.0
            self.speed += (target_speed - self.speed) * min(1.0, cfg.dt / cfg.spin_up_tau)
            speed = self.speed
            self.x += speed * np.cos(np.radians(self.yaw)) * cfg.dt
            self.y += speed * np.sin(np.radians(self.yaw)) * cfg.dt
            side = np.radians(self.yaw_rate) * cfg.track_m / 2
            left, right = (speed - side) / cfg.m_per_rev * 60, (speed + side) / cfg.m_per_rev * 60
            self.rpm_buffer.append([left, right, left, right, self.t])
            if self.t >= self.next_capture:
                age = self.rng.uniform(*cfg.frame_age)
                self.captured.append((self.t, self.t + age, self.yaw, self.x, self.y))
                self.next_capture += 0.1
            if self.trace is not None:
                self.trace.append((self.t, self.x, self.y, self.yaw))
            self.gyro_buffer.append([0.0, 0.0, self.yaw_rate + cfg.gyro_bias + self.rng.normal(0, cfg.gyro_noise), self.t])
            if self.t >= self.next_telemetry:
                # One message: the last 0.1 s of samples, delivered after the telemetry delay
                burst = [s for s in self.gyro_buffer if s[3] >= self.t - 0.1][::2]
                rpms = [r for r in self.rpm_buffer if r[4] >= self.t - 0.1][::2]
                self.delivered.append((self.t + cfg.telemetry_delay, burst, rpms))
                self.gyro_buffer = self.gyro_buffer[-20:]
                self.rpm_buffer = self.rpm_buffer[-20:]
                self.next_telemetry += cfg.telemetry_period
            self.t += cfg.dt

    def render(self, yaw: float, x: float) -> np.ndarray:
        """Synthetic 256x144 view: a pattern that slides with heading and changes with distance, plus
        sensor noise (two frames of a still rover differ by ~0.6 grey levels, as measured)."""
        cols = np.arange(256)
        phase = (cols / 256 * 110 - yaw) * 2 * np.pi / 37.0
        row = 127 + 60 * np.sin(phase) + 30 * np.sin(phase * 2.3 + x)
        image = np.tile(row, (144, 1)) + self.rng.normal(0, 0.5, (144, 256))
        return cv2.cvtColor(np.clip(image, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    # --- Robot interface --------------------------------------------------------------------
    def frame(self) -> Frame | None:
        arrived = [c for c in self.captured if c[1] <= self.t]
        if not arrived:
            return self.last_frame
        capture_t, _, yaw, x, y = arrived[-1]
        while self.captured and self.captured[0][1] <= self.t:
            self.captured.popleft()
        frozen = self.cfg.freeze is not None and self.cfg.freeze[0] <= self.t <= self.cfg.freeze[1]
        if frozen and self.last_frame is not None:
            return self.last_frame
        image = self.render(yaw, x)
        ok, jpeg = cv2.imencode(".jpg", image)
        self.last_frame = Frame(jpeg.tobytes(), image, self.t, {"yaw": yaw, "x": x, "y": y, "captured": capture_t})
        return self.last_frame

    def rear_frame(self) -> Frame | None:
        return None

    def telemetry(self) -> dict:
        ready = [d for d in self.delivered if d[0] <= self.t]
        self.delivered = [d for d in self.delivered if d[0] > self.t]
        samples = [s for _, burst, _ in ready for s in burst]
        rpms = [r for _, _, burst in ready for r in burst]
        self.gyro.add(samples)
        return {"gyros": samples, "rpms": rpms}

    def command(self, linear: float, angular: float) -> None:
        self.pending.append((self.t + self.cfg.command_delay, float(linear), float(angular)))

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self._step(self.t + max(seconds, 0.0))

    def close(self) -> None:
        self.stop()
