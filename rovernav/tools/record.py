"""Record EarthRover camera frames, IMU, wheel speeds and keyboard driving in one local HDF5 file.

Run after starting the SDK bridge (python -m sdk_server):

    python -m rovernav.tools.record --url http://127.0.0.1:8000 --rate 10

Records the front camera, the rear camera when the robot streams one, the IMU (accels, gyros,
mags) and wheel speeds (rpms) from /data, every key event and every command sent.

Driving runs rovernav.tools.keyboard, so it behaves exactly like the keyboard
controller (same speed ramp, immediate stop, minimum tap and command sending). On Linux
under Wayland it opens a small "Earth Rover keyboard control" window: keep it focused.
Hold W/A/S/D to drive; Space stops; +/- changes speed; Q or Esc ends recording.
Only W/A/S/D/Space are logged as key events. No other keyboard input is captured.
"""

from __future__ import annotations

import argparse
import base64
import curses
import os
import queue
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import requests

LOGGED_KEYS = ("w", "a", "s", "d", "space")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# The robot sends ~2 telemetry messages/s, each holding the last ~0.1 s of 50 Hz samples;
# polling 10 times a second sees every message
TELEMETRY_RATE = 10.0
# /data field -> values per sample (the last value is the robot's own timestamp)
SENSOR_WIDTHS = {"accels": 4, "gyros": 4, "mags": 4, "rpms": 5}


def append_row(dataset: h5py.Dataset, row: tuple[Any, ...]) -> None:
    length = len(dataset)
    dataset.resize((length + 1,))
    dataset[length] = row


def make_image_group(file: h5py.File, name: str) -> tuple[h5py.Dataset, h5py.Dataset, h5py.Dataset]:
    group = file.create_group(name)
    timestamps = group.create_dataset("sdk_timestamps", shape=(0,), maxshape=(None,), dtype="f8", chunks=True)
    received = group.create_dataset("host_received_timestamps", shape=(0,), maxshape=(None,), dtype="f8", chunks=True)
    data = group.create_dataset(
        "data", shape=(0,), maxshape=(None,), dtype=h5py.vlen_dtype(np.dtype("uint8")), chunks=True
    )
    return timestamps, received, data


def writer_loop(path: Path, items: queue.Queue, ready: threading.Event, errors: queue.Queue) -> None:
    try:
        with h5py.File(path, "x") as file:
            file.attrs["format"] = "earthrover camera, sensor and keyboard log"
            file.attrs["created_utc"] = datetime.now(timezone.utc).isoformat()
            file.attrs["timestamp_unit"] = "Unix seconds"
            file.attrs["synchronization_clock"] = (
                "host_received_timestamps for camera; timestamp for keys/controls; host_received for sensors"
            )
            file.attrs["key_events_timing"] = "when the controller registered the key (within ~50 ms of the key event)"
            file.attrs["controls_timing"] = (
                "when each command was sent: every 50 ms while moving, at once on any change "
                "(including the stop), otherwise once a second"
            )
            file.attrs["sensor_timing"] = (
                "accels/gyros/mags/rpms: t is the robot's own sample time; host_received is when this "
                "computer read the telemetry message. The robot sends ~2 messages/s with ~0.1 s of 50 Hz "
                "samples each, so samples come in bursts with ~0.4 s gaps"
            )
            cameras = {
                "front": make_image_group(file, "front_frames"),
                "rear": make_image_group(file, "rear_frames"),
            }
            # Same fields as examples/utils/data_logger.py, plus host_received
            xyz = np.dtype([("x", "f4"), ("y", "f4"), ("z", "f4"), ("t", "f8"), ("host_received", "f8")])
            wheels = np.dtype(
                [
                    ("front_left", "f4"),
                    ("front_right", "f4"),
                    ("rear_left", "f4"),
                    ("rear_right", "f4"),
                    ("t", "f8"),
                    ("host_received", "f8"),
                ]
            )
            sensors = {
                name: file.create_dataset(
                    name, shape=(0,), maxshape=(None,), dtype=wheels if name == "rpms" else xyz, chunks=True
                )
                for name in SENSOR_WIDTHS
            }
            key_events = file.create_dataset(
                "key_events",
                shape=(0,),
                maxshape=(None,),
                dtype=np.dtype([("timestamp", "f8"), ("key", "S8"), ("pressed", "i1")]),
                chunks=True,
            )
            controls = file.create_dataset(
                "controls",
                shape=(0,),
                maxshape=(None,),
                dtype=np.dtype(
                    [("timestamp", "f8"), ("linear", "f4"), ("angular", "f4"), ("http_ok", "i1")]
                ),
                chunks=True,
            )
            ready.set()
            last_flush = time.monotonic()
            while True:
                item = items.get()
                if item is None:
                    break
                kind = item[0]
                if kind == "key":
                    _, timestamp, key, pressed = item
                    append_row(key_events, (timestamp, key.encode("ascii"), int(pressed)))
                elif kind == "control":
                    _, timestamp, linear, angular, ok = item
                    append_row(controls, (timestamp, linear, angular, int(ok)))
                elif kind == "image":
                    _, camera, sdk_timestamp, received_timestamp, image = item
                    ts_ds, received_ds, data_ds = cameras[camera]
                    append_row(ts_ds, (sdk_timestamp,))
                    append_row(received_ds, (received_timestamp,))
                    append_row(data_ds, (np.frombuffer(image, dtype=np.uint8),))
                elif kind == "sensor":
                    _, name, rows = item
                    for row in rows:
                        append_row(sensors[name], row)
                if time.monotonic() - last_flush >= 1.0:
                    file.flush()
                    last_flush = time.monotonic()
            file.flush()
    except Exception as exc:
        errors.put(exc)
        ready.set()


def get_rear_frame(session: requests.Session, url: str) -> tuple[str, float, float, bytes] | None:
    response = session.get(f"{url}/v2/rear", timeout=5)
    if not response.ok:
        return None
    received = time.time()
    payload = response.json()
    encoded = payload.get("rear_frame")
    if not encoded:
        return None
    return "rear", float(payload.get("timestamp", received)), received, base64.b64decode(encoded)


def get_camera_frames(
    session: requests.Session, url: str, rear: bool
) -> list[tuple[str, float, float, bytes]]:
    response = session.get(f"{url}/v2/screenshot", timeout=5)
    if not response.ok:
        response = session.get(f"{url}/v2/front", timeout=5)
    response.raise_for_status()
    received = time.time()
    payload = response.json()
    sdk_timestamp = float(payload.get("timestamp", received))
    frames = []
    for camera in ("front", "rear"):
        encoded = payload.get(f"{camera}_frame")
        if encoded:
            frames.append((camera, sdk_timestamp, received, base64.b64decode(encoded)))
    if not any(camera == "front" for camera, *_ in frames):
        raise RuntimeError("SDK returned no front camera frame; check the Join step and camera connection")
    # /v2/screenshot only includes the rear camera for "zero" robots; /v2/rear serves any robot that streams one
    if rear and not any(camera == "rear" for camera, *_ in frames):
        rear_frame = get_rear_frame(session, url)
        if rear_frame:
            frames.append(rear_frame)
    return frames


def camera_loop(
    url: str, rate: float, rear: bool, items: queue.Queue, stop: threading.Event, errors: queue.Queue
) -> None:
    with requests.Session() as session:
        while not stop.is_set():
            started = time.monotonic()
            try:
                for frame in get_camera_frames(session, url, rear):
                    items.put(("image", *frame))
            except Exception as exc:
                errors.put(exc)
                stop.set()
                break
            stop.wait(max(0.0, 1.0 / rate - (time.monotonic() - started)))


def new_sensor_rows(samples: Any, width: int, after: float, received: float) -> list[tuple[float, ...]]:
    rows = []
    for sample in samples or []:
        try:
            values = tuple(float(value) for value in sample[:width])
        except (TypeError, ValueError):
            continue
        if len(values) == width and values[-1] > after:
            rows.append(values + (received,))
    return sorted(rows, key=lambda row: row[-2])


def telemetry_loop(url: str, items: queue.Queue, stop: threading.Event, errors: queue.Queue) -> None:
    last_sample = dict.fromkeys(SENSOR_WIDTHS, 0.0)
    with requests.Session() as session:
        while not stop.is_set():
            started = time.monotonic()
            try:
                response = session.get(f"{url}/data", timeout=5)
                response.raise_for_status()
                payload = response.json() or {}
                # The SDK page stamps each telemetry message with this computer's clock on arrival
                received = float(payload.get("timestamp", time.time()))
                for name, width in SENSOR_WIDTHS.items():
                    # Several polls see the same message; keep only samples newer than the last one written
                    rows = new_sensor_rows(payload.get(name), width, last_sample[name], received)
                    if rows:
                        last_sample[name] = rows[-1][-2]
                        items.put(("sensor", name, rows))
            except Exception as exc:
                errors.put(exc)
                stop.set()
                break
            stop.wait(max(0.0, 1.0 / TELEMETRY_RATE - (time.monotonic() - started)))


def record(url: str, rate: float, out: Path, duration: float | None) -> None:
    url = url.rstrip("/")
    out.parent.mkdir(parents=True, exist_ok=True)
    items: queue.Queue = queue.Queue()
    errors: queue.Queue = queue.Queue()
    stop = threading.Event()
    ready = threading.Event()

    # Verify both SDK and front camera before starting to drive. The first request makes the
    # server start its browser and join the robot (~15 s), so allow time for that.
    print("Connecting to the SDK (the first connection can take ~15 s)...")
    with requests.Session() as session:
        session.get(f"{url}/data", timeout=60).raise_for_status()
        first_frames = get_camera_frames(session, url, rear=True)
    rear = any(camera == "rear" for camera, *_ in first_frames)
    if not rear:
        print("The SDK returned no rear camera frame; recording the front camera only.")
    if any(image.startswith(PNG_SIGNATURE) for *_, image in first_frames):
        print(
            "The SDK is sending PNG frames, which its browser encodes ~13x slower than JPEG; that delays "
            "drive commands while recording. Set IMAGE_FORMAT=jpeg and IMAGE_QUALITY=0.8 in .env and "
            "restart the server."
        )
    clock_offset = first_frames[0][1] - first_frames[0][2]
    if abs(clock_offset) > 2:
        print(
            f"SDK camera timestamps differ from this computer's clock by {clock_offset:+.1f}s "
            "(a server without the time.time() fix in main.py is off by its UTC offset); "
            "use host_received_timestamps to align frames with keys."
        )

    writer = threading.Thread(target=writer_loop, args=(out, items, ready, errors), daemon=True)
    writer.start()
    ready.wait()
    if not errors.empty():
        raise RuntimeError("Could not create log file") from errors.get()
    for frame in first_frames:
        items.put(("image", *frame))

    # Imported after SDK_URL is set so the keyboard controller sends to --url
    os.environ["SDK_URL"] = url
    from . import keyboard as keyboard_control

    send_command = keyboard_control.send_command
    create_key_input = keyboard_control.create_key_input
    failed_sends = 0

    def logged_send(linear: float, angular: float) -> tuple[bool, str]:
        nonlocal failed_sends
        timestamp = time.time()
        ok, msg = send_command(linear, angular)
        items.put(("control", timestamp, linear, angular, ok))
        failed_sends = 0 if ok else failed_sends + 1
        if failed_sends >= 3 and not stop.is_set():
            errors.put(RuntimeError(f"Three consecutive control requests failed ({msg}); stopping"))
            stop.set()
        return ok, msg

    def logged_key_input() -> Any:
        key_input = create_key_input()
        poll = key_input.poll
        previous: set[str] = set()

        def logged_poll() -> set[str]:
            nonlocal previous
            held = poll()
            timestamp = time.time()
            for name in LOGGED_KEYS:
                if (name in held) != (name in previous):
                    items.put(("key", timestamp, name, name in held))
            previous = held
            # Ending the controller also makes it send a final stop
            if stop.is_set() or not errors.empty():
                key_input.quit_requested = True
            return held

        key_input.poll = logged_poll
        return key_input

    keyboard_control.send_command = logged_send
    keyboard_control.create_key_input = logged_key_input

    camera = threading.Thread(target=camera_loop, args=(url, rate, rear, items, stop, errors), daemon=True)
    telemetry = threading.Thread(target=telemetry_loop, args=(url, items, stop, errors), daemon=True)
    camera.start()
    telemetry.start()
    if duration is not None:
        timer = threading.Timer(duration, stop.set)
        timer.daemon = True
        timer.start()
    print(f"Recording to {out}. Drive with W/A/S/D; Space stops; Q or Esc finishes.")

    try:
        curses.wrapper(keyboard_control.main)
    finally:
        stop.set()
        send_command(0.0, 0.0)
        camera.join(timeout=7)
        telemetry.join(timeout=7)
        items.put(None)
        writer.join(timeout=15)
        if writer.is_alive():
            raise RuntimeError("Log writer did not finish; check the output file")
        if not errors.empty():
            raise RuntimeError("Recording ended with an error") from errors.get()
        print(f"Saved: {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="EarthRover SDK URL")
    parser.add_argument("--rate", type=float, default=10.0, help="Camera frames per second")
    parser.add_argument("--duration", type=float, help="Optional duration in seconds")
    default_out = Path("logs") / f"rover_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}.h5"
    parser.add_argument("--out", type=Path, default=default_out, help="HDF5 output path")
    args = parser.parse_args()
    if args.rate <= 0 or (args.duration is not None and args.duration <= 0):
        parser.error("Rate and duration must be positive")
    try:
        record(args.url, args.rate, args.out, args.duration)
    except KeyboardInterrupt:
        print("Stopped with Ctrl-C; closing log and sending stop command.")


if __name__ == "__main__":
    main()
