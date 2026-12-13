"""Read recorded runs: camera frames, timestamps and telemetry from one HDF5 file per drive.

Two file layouts exist and both are read here:
- rovernav.tools.record: front_frames/{data, sdk_timestamps, host_received_timestamps}, plus key_events
- the SDK's original example logger: front_frames/{data, timestamps}
"""

from __future__ import annotations

from pathlib import Path

import cv2
import h5py
import numpy as np


def frame_times(group: h5py.Group) -> np.ndarray:
    """Unix-second timestamps of a frame group, whichever recorder wrote it.

    host_received_timestamps (when this computer got the frame) is preferred: older SDK
    builds stamped sdk_timestamps with a UTC-offset error.
    """
    for name in ("host_received_timestamps", "timestamps", "sdk_timestamps"):
        if name in group:
            return group[name][:]
    raise KeyError(f"No timestamps in {group.name}")


class Run:
    """One recorded drive. Frames are decoded lazily; times are Unix seconds."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.file = h5py.File(self.path, "r")
        self.front_times = frame_times(self.file["front_frames"])
        self.t0 = float(self.front_times[0]) if len(self.front_times) else 0.0

    @property
    def name(self) -> str:
        """'<folder>/<file stem>', unique across the dataset (full/run_2 vs short/run_2)."""
        return f"{self.path.parent.name}/{self.path.stem}"

    def __len__(self) -> int:
        return len(self.front_times)

    def __enter__(self) -> "Run":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def elapsed(self) -> np.ndarray:
        """Seconds since the first front frame."""
        return self.front_times - self.t0

    def front_jpeg(self, index: int) -> bytes:
        return bytes(self.file["front_frames/data"][index])

    def front(self, index: int) -> np.ndarray:
        """Front camera frame as BGR uint8 (576x1024 on the EarthRover Mini)."""
        return cv2.imdecode(np.asarray(self.file["front_frames/data"][index]), cv2.IMREAD_COLOR)

    @property
    def has_rear(self) -> bool:
        return "rear_frames" in self.file and len(self.file["rear_frames/data"]) > 0

    def rear_index(self, front_index: int) -> int | None:
        """Rear frame recorded closest in time to a front frame."""
        if not self.has_rear:
            return None
        times = frame_times(self.file["rear_frames"])
        return int(np.argmin(np.abs(times - self.front_times[front_index])))

    def rear(self, index: int) -> np.ndarray | None:
        data = self.file["rear_frames/data"] if "rear_frames" in self.file else []
        if index is None or index >= len(data) or len(data[index]) == 0:
            return None
        return cv2.imdecode(np.asarray(data[index]), cv2.IMREAD_COLOR)

    def sensor(self, name: str) -> np.ndarray:
        """Structured telemetry ('gyros', 'accels', 'mags', 'rpms', 'controls', 'key_events'); empty if absent."""
        if name not in self.file:
            return np.zeros(0)
        return self.file[name][:]

    def close(self) -> None:
        self.file.close()


def find_runs(root: str | Path, pattern: str = "**/*.h5") -> list[Path]:
    """All recordings under a folder, sorted so run_2 comes before run_10."""

    def key(path: Path):
        digits = "".join(ch if ch.isdigit() else " " for ch in path.stem).split()
        return (str(path.parent), int(digits[-1]) if digits else 0, path.stem)

    return sorted(Path(root).glob(pattern), key=key)


def parse_frame_spec(spec: str) -> tuple[Path, int]:
    """'logs/short/run_1.h5:289' -> (path, frame index)."""
    path, _, index = spec.rpartition(":")
    return Path(path), int(index)


def load_image(spec: str) -> np.ndarray:
    """An image file, or a recorded frame given as 'run.h5:index'."""
    if ":" in spec and spec.rpartition(":")[0].endswith(".h5"):
        path, index = parse_frame_spec(spec)
        with Run(path) as run:
            return run.front(index)
    image = cv2.imread(str(spec), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Cannot read image {spec}")
    return image
