"""The rover as the navigator sees it: frames, telemetry, commands and a clock.

SdkRobot talks to the local bridge (python -m sdk_server). The simulator in sim.py implements the
same methods with the delays measured on the real rover, so the same driving code runs on both.

Commands are streamed at 10 Hz from a background thread (the keyboard controller does the same),
so a slow HTTP reply never delays a stop, and the rover never runs on a stale command.
"""

from __future__ import annotations

import base64
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Frame:
    jpeg: bytes
    image: np.ndarray
    received: float  # robot clock (s) when this computer received it
    truth: dict = field(default_factory=dict)  # simulator only: true pose when the frame was captured


class GyroIntegrator:
    """Heading from bursty gyro samples: each sample is integrated once, gaps are bridged linearly.

    The recorded gyro has a bias near -0.9 deg/s; over a 4 s pulse-and-settle that is ~4 degrees, so
    the bias is re-measured whenever the rover is known to be standing still (estimate_bias).
    """

    def __init__(self) -> None:
        self.yaw = 0.0
        self.last_t: float | None = None
        self.last_rate = 0.0
        self.bias = 0.0
        self.latest_sample_t: float | None = None
        self.raw: list[tuple[float, float]] = []  # recent (t, z) samples

    def add(self, samples) -> None:
        """samples: rows of [x, y, z, t] (deg/s, seconds), as /data reports them."""
        for row in sorted(samples or [], key=lambda r: r[-1]):
            t, z = float(row[-1]), float(row[2])
            if self.last_t is not None and t <= self.last_t:
                continue
            rate = z - self.bias
            if self.last_t is not None:
                dt = min(t - self.last_t, 1.0)
                self.yaw += 0.5 * (rate + self.last_rate) * dt
            self.last_t, self.last_rate = t, rate
            self.latest_sample_t = t
            self.raw.append((t, z))
        if len(self.raw) > 2000:
            self.raw = self.raw[-1000:]

    def estimate_bias(self, t0: float, t1: float, min_samples: int = 5, max_spread: float = 2.0) -> bool:
        """Set the bias from samples taken between t0 and t1 while the rover stood still. Refused if
        too few samples arrived or they spread too much (the rover was probably still moving)."""
        z = np.array([v for t, v in self.raw if t0 <= t <= t1])
        if len(z) < min_samples:
            return False
        median = float(np.median(z))
        if np.median(np.abs(z - median)) > max_spread:
            return False
        self.bias = median
        return True


class Robot:
    """Interface. Times are on one clock (seconds); sleep() lets the simulator run faster than real time."""

    def frame(self) -> Frame | None: ...
    def rear_frame(self) -> Frame | None: ...
    def telemetry(self) -> dict: ...
    def command(self, linear: float, angular: float) -> None: ...
    def now(self) -> float: ...
    def sleep(self, seconds: float) -> None: ...
    def close(self) -> None: ...

    def stop(self) -> None:
        self.command(0.0, 0.0)


class SdkRobot(Robot):
    def __init__(self, url: str = "http://127.0.0.1:8000", rate_hz: float = 10.0, dry_run: bool = False,
                 timeout: float = 3.0) -> None:
        import requests

        self.url = url.rstrip("/")
        self.session = requests.Session()
        self.timeout = timeout
        self.dry_run = dry_run
        self._command = (0.0, 0.0)
        self._lock = threading.Lock()
        self._running = True
        self.last_send_ok = True
        self.gyro = GyroIntegrator()
        self._thread = threading.Thread(target=self._stream, args=(1.0 / rate_hz,), daemon=True)
        self._thread.start()

    def _post(self, linear: float, angular: float) -> bool:
        if self.dry_run:
            return True
        try:
            r = self.session.post(f"{self.url}/control", json={"command": {"linear": linear, "angular": angular}},
                                  timeout=self.timeout)
            return r.ok
        except Exception:
            return False

    def _stream(self, period: float) -> None:
        while self._running:
            started = time.monotonic()
            with self._lock:
                command = self._command
            self.last_send_ok = self._post(*command)
            time.sleep(max(0.0, period - (time.monotonic() - started)))

    def command(self, linear: float, angular: float) -> None:
        command = (float(np.clip(linear, -1, 1)), float(np.clip(angular, -1, 1)))
        with self._lock:
            changed = command != self._command
            self._command = command
        if changed:  # do not wait for the next streaming tick, especially for a stop
            self._post(*command)

    def _get_frame(self, path: str, key: str) -> Frame | None:
        try:
            r = self.session.get(f"{self.url}{path}", timeout=self.timeout)
            if not r.ok:
                return None
            data = base64.b64decode(r.json()[key])
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            return Frame(data, image, time.time()) if image is not None else None
        except Exception:
            return None

    def frame(self) -> Frame | None:
        return self._get_frame("/v2/front", "front_frame")

    def rear_frame(self) -> Frame | None:
        return self._get_frame("/v2/rear", "rear_frame")

    def telemetry(self) -> dict:
        try:
            r = self.session.get(f"{self.url}/data", timeout=self.timeout)
            data = r.json() if r.ok else {}
        except Exception:
            data = {}
        self.gyro.add(data.get("gyros"))
        return data or {}

    def now(self) -> float:
        return time.time()

    def sleep(self, seconds: float) -> None:
        time.sleep(max(0.0, seconds))

    def close(self) -> None:
        self.command(0.0, 0.0)
        for _ in range(3):
            self._post(0.0, 0.0)
        self._running = False
        self._thread.join(timeout=2)
