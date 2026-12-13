"""Which frames and telemetry samples can be trusted.

Measured on the 18 recorded runs:
- 6.9% of all front frames are byte-identical repeats of the previous frame (stream stalls; 83% of
  short/run_7-FAILED, 14% of full/run_1). A repeat carries no new information: drop it.
- The lowest-detail frames are long white corridors, not broken images. They are the look-alike
  places, so they stay in the map but are flagged "low_info" and weigh less in localization.
- Brightness never clips (indoor lighting), so exposure is not checked.
- Telemetry sometimes flat-lines while the rover is driving (full/run_1, 190-225 s) or reports zero
  wheel speed for a whole run (short/run_2, short/run_3). flatline_mask finds those stretches.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Mean gradient magnitude of the upper image (floor excluded) on a 256x144 grey frame.
# Recorded runs: median ~29, 5th percentile ~19-23; plain white corridors score below ~21.
LOW_DETAIL = 21.0
SMALL = (256, 144)


def grey_small(image: np.ndarray) -> np.ndarray:
    grey = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(grey, SMALL, interpolation=cv2.INTER_AREA).astype(np.float32)


def detail_score(small_grey: np.ndarray) -> float:
    """How much texture the scene has above the floor (higher = more distinctive)."""
    upper = small_grey[: int(small_grey.shape[0] * 0.7)]
    gx = cv2.Sobel(upper, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(upper, cv2.CV_32F, 0, 1)
    return float(np.mean(np.hypot(gx, gy)))


@dataclass
class RunQuality:
    duplicate: np.ndarray  # frame identical to the previous one (stream stall)
    detail: np.ndarray  # texture score, see detail_score
    motion: np.ndarray  # mean absolute grey difference to the previous frame

    @property
    def usable(self) -> np.ndarray:
        return ~self.duplicate

    @property
    def low_info(self) -> np.ndarray:
        return self.detail < LOW_DETAIL


def assess_run(run) -> RunQuality:
    """Quality flags for every front frame of a Run (decodes every frame once, ~3 ms each)."""
    n = len(run)
    duplicate = np.zeros(n, bool)
    detail = np.zeros(n, np.float32)
    motion = np.zeros(n, np.float32)
    previous_bytes, previous = None, None
    for i in range(n):
        data = run.front_jpeg(i)
        duplicate[i] = data == previous_bytes
        small = grey_small(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE))
        detail[i] = detail_score(small)
        motion[i] = float(np.mean(np.abs(small - previous))) if previous is not None else 0.0
        previous_bytes, previous = data, small
    return RunQuality(duplicate, detail, motion)


def flatline_mask(times: np.ndarray, values: np.ndarray, min_s: float = 2.0) -> np.ndarray:
    """True for samples inside stretches where a sensor repeats exactly the same value for min_s or longer."""
    n = len(values)
    out = np.zeros(n, bool)
    if n < 2:
        return out
    same = np.r_[False, np.all(np.atleast_2d(values[1:] == values[:-1]).reshape(n - 1, -1), axis=1)]
    start = None
    for i in range(n + 1):
        if i < n and same[i]:
            if start is None:
                start = i - 1
        elif start is not None:
            if times[i - 1] - times[start] >= min_s:
                out[start:i] = True
            start = None
    return out


class LiveFrameCheck:
    """Per-frame checks while driving: is this frame new, and how much did the view change?"""

    def __init__(self) -> None:
        self.previous_bytes: bytes | None = None
        self.previous: np.ndarray | None = None
        self.repeats = 0

    def __call__(self, jpeg: bytes, image: np.ndarray | None = None) -> dict:
        repeat = jpeg == self.previous_bytes
        self.repeats = self.repeats + 1 if repeat else 0
        if image is None:
            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        small = grey_small(image)
        motion = float(np.mean(np.abs(small - self.previous))) if self.previous is not None else float("inf")
        self.previous_bytes, self.previous = jpeg, small
        return {"repeat": repeat, "repeats_in_a_row": self.repeats, "motion": motion, "detail": detail_score(small)}
