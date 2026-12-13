"""Read runs recorded by earthrover_record.py: camera frames, timestamps and telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import h5py
import numpy as np


@dataclass
class Run:
    """One recorded drive. Frames are decoded lazily; timestamps are host-received Unix seconds."""

    path: Path
    file: h5py.File = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        self.file = h5py.File(self.path, "r")
        self.front_times = self.file["front_frames/host_received_timestamps"][:]
        self.t0 = float(self.front_times[0])

    @property
    def name(self) -> str:
        """Unique run name, e.g. 'full/run_1', since full and short runs reuse file names."""
        return f"{self.path.parent.name}/{self.path.stem}"

    def __len__(self) -> int:
        return len(self.front_times)

    @property
    def elapsed(self) -> np.ndarray:
        """Seconds since the first front frame."""
        return self.front_times - self.t0

    def front(self, index: int) -> np.ndarray:
        """Front camera frame as BGR uint8 (576x1024 on the mini)."""
        return cv2.imdecode(np.asarray(self.file["front_frames/data"][index]), cv2.IMREAD_COLOR)

    def rear(self, index: int) -> np.ndarray | None:
        data = self.file["rear_frames/data"]
        if index >= len(data) or len(data[index]) == 0:
            return None
        return cv2.imdecode(np.asarray(data[index]), cv2.IMREAD_COLOR)

    def sensor(self, name: str) -> np.ndarray:
        """Structured telemetry array ('gyros', 'accels', 'mags', 'rpms', 'controls', 'key_events')."""
        return self.file[name][:]

    def close(self) -> None:
        self.file.close()


def parse_target(spec: str) -> tuple[Path, int]:
    """'logs/short/run_1.h5:289' -> (path, frame index)."""
    path, _, index = spec.rpartition(":")
    return Path(path), int(index)
