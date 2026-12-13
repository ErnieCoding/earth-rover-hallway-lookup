"""Save the rover's current front and rear camera frames (and print its telemetry).

    python -m sdk_server                       # in another terminal
    python examples/camera_snapshot.py --out snapshots --count 5

Works with headless OpenCV; pass --show to open a window instead where a display is available.
"""

from __future__ import annotations

import argparse
import base64
import json
import time
from pathlib import Path

import cv2
import numpy as np
import requests


def get_frame(session: requests.Session, url: str, camera: str) -> np.ndarray | None:
    r = session.get(f"{url}/v2/{camera}", timeout=10)
    if not r.ok:
        return None
    data = base64.b64decode(r.json()[f"{camera}_frame"])
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--out", type=Path, default=Path("snapshots"))
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        telemetry = session.get(f"{args.url}/data", timeout=60).json()
        print(json.dumps({k: v for k, v in telemetry.items() if not isinstance(v, list)}, indent=1))
        for k in range(args.count):
            for camera in ("front", "rear"):
                image = get_frame(session, args.url, camera)
                if image is None:
                    print(f"No {camera} frame")
                    continue
                path = args.out / f"{camera}_{k:03d}.jpg"
                cv2.imwrite(str(path), image)
                print(f"{path}  {image.shape[1]}x{image.shape[0]}")
                if args.show:
                    try:
                        cv2.imshow(camera, image)
                        cv2.waitKey(1)
                    except cv2.error:
                        print("No display support in this OpenCV build (opencv-python-headless).")
                        args.show = False
            time.sleep(0.5)


if __name__ == "__main__":
    main()
