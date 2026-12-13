"""Capture one camera frame from the rover and save it.

    python -m sdk_server                                     # in another terminal
    python -m rovernav.tools.capture                          # front camera -> captures/front_<time>.jpg
    python -m rovernav.tools.capture --camera rear --out shots/rear.jpg

From Python:

    from rovernav.tools.capture import capture_frame
    path = capture_frame("front", "goals/office_door.jpg")

The JPEG is saved exactly as the rover sent it (no re-encoding). The video reaches this computer
0.6-1.3 s after it was captured, so let the rover stand still for ~1.5 s before capturing a photo
that should show where it stands now.
"""

from __future__ import annotations

import argparse
import base64
import time
from pathlib import Path

import cv2
import numpy as np
import requests

from ..config import REPO_ROOT, SDK_URL

CAMERAS = ("front", "rear")


def fetch_frame(camera: str = "front", url: str = SDK_URL, timeout: float = 60.0) -> bytes:
    """The current frame of one camera, as the image bytes the bridge returned (JPEG by default)."""
    if camera not in CAMERAS:
        raise ValueError(f"camera must be one of {CAMERAS}")
    # The first request after the bridge starts waits for it to join the rover's stream (~15 s)
    r = requests.get(f"{url.rstrip('/')}/v2/{camera}", timeout=timeout)
    r.raise_for_status()
    data = base64.b64decode(r.json()[f"{camera}_frame"])
    if cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) is None:
        raise RuntimeError(f"The bridge returned a {camera} frame that is not a readable image")
    return data


def capture_frame(camera: str = "front", path: str | Path | None = None, url: str = SDK_URL,
                  timeout: float = 60.0) -> Path:
    """Fetch one frame and save it. Returns the saved path.

    path defaults to captures/<camera>_<YYYYmmdd-HHMMSS>.jpg in the repository; the extension follows
    the image format the bridge sends (IMAGE_FORMAT in .env) if path has none.
    """
    data = fetch_frame(camera, url, timeout)
    ext = ".png" if data.startswith(b"\x89PNG") else ".webp" if data[8:12] == b"WEBP" else ".jpg"
    if path is None:
        path = REPO_ROOT / "captures" / f"{camera}_{time.strftime('%Y%m%d-%H%M%S')}{ext}"
    path = Path(path)
    if not path.suffix:
        path = path.with_suffix(ext)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", choices=CAMERAS, default="front")
    parser.add_argument("--out", type=Path, default=None, help="file to write (default: captures/<camera>_<time>.jpg)")
    parser.add_argument("--url", default=SDK_URL)
    args = parser.parse_args()
    path = capture_frame(args.camera, args.out, args.url)
    image = cv2.imread(str(path))
    print(f"Saved {path} ({image.shape[1]}x{image.shape[0]})")


if __name__ == "__main__":
    main()
