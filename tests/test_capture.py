import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
import numpy as np
import pytest

from rovernav.tools.capture import capture_frame, fetch_frame

IMAGE = np.random.default_rng(0).integers(0, 255, (576, 1024, 3), dtype=np.uint8)
JPEG = cv2.imencode(".jpg", IMAGE)[1].tobytes()


class FakeBridge(BaseHTTPRequestHandler):
    def do_GET(self):
        camera = self.path.rsplit("/", 1)[-1]
        if self.path.startswith("/v2/") and camera in ("front", "rear"):
            body = json.dumps({f"{camera}_frame": base64.b64encode(JPEG).decode(), "timestamp": 0}).encode()
            self.send_response(200)
        else:
            body, _ = b"{}", self.send_response(404)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def bridge():
    server = HTTPServer(("127.0.0.1", 0), FakeBridge)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_capture_saves_the_exact_bytes(bridge, tmp_path):
    path = capture_frame("front", tmp_path / "goal", url=bridge)
    assert path.suffix == ".jpg" and path.read_bytes() == JPEG
    assert fetch_frame("rear", bridge) == JPEG


def test_unknown_camera_is_rejected(bridge):
    with pytest.raises(ValueError):
        fetch_frame("left", bridge)
