# Earth Rover Hallway Lookup

Show the rover a photo of a place along a hallway route; it works out where that place is, drives there
along the route, and stops within 3 m of it, facing the same way.

This is visual teach-and-repeat for the FrodoBots EarthRover Mini (camera ~0.15 m above the floor;
the geometry below assumes it):

1. **Teach.** Drive the route a few times by keyboard while recording camera, IMU and wheel data.
2. **Map.** The drives are aligned into one route map: keyframes every 0.25 m, each with a route
   position (metres from the start), a global place descriptor and the image.
3. **Look up.** A goal photo is matched to the map: place retrieval, keypoint verification, and checks
   against look-alike corridors.
4. **Repeat.** The rover localizes itself on the route, drives forward along it, stops and turns at the
   corners, and stops at the goal once the live view verifies against the goal photo.

Everything runs on one laptop with a GPU (tested on an RTX 3080 Laptop and an RTX 4090), on Windows,
macOS and Linux. Recorded drives: [Ernie-Coding/earthrover-data](https://huggingface.co/datasets/Ernie-Coding/earthrover-data).

## Results

Measured offline on 15 recorded drives of a 130.5 m hallway loop with four corners. Every test
leaves out the drive it is tested on (and, for cross-drive tests, the goal photo's drive as well).

| What | Test | Result |
| --- | --- | --- |
| Goal lookup | 429 goal photos, one every 2 m of every drive | **99.3%** placed within 3 m (median 0.40 m); 0.23% ambiguous; 0.47% wrong* |
| Localization, known start | each drive replayed through the route filter at 4 Hz | **99.7%** of ticks within 3 m, 87.2% within 1 m |
| Localization, unknown start | 60 replays starting at 0/25/50/75% of a drive | **60/60** localized, median 0.2 s; 99.4% within 3 m afterwards |
| Navigation (shadow) | whole navigator on held-out drives, goal photos from another drive | **10/10** stops within 3 m (mean error −0.37 m, worst −2.18 m) |
| Corner turns | 500 simulated turns per strategy with measured delays, ±25% turn-rate error | **94%** within 6°, 100% within 10° (best alternative: 25% / 42%) |
| Traffic cones | goal photos with synthetic cones (the map has none) | **100%** correct with cone masking (98.3% without) |

\* Both wrong answers are in one drive whose wheel telemetry dropped out, which shifts that drive's own
ground truth by 2.3 m near the end; the answers agree with the other drives.

Details, alternatives that were tried, and what each number means: [docs/how-it-works.md](docs/how-it-works.md).

## Install

Python 3.10–3.12. A CUDA GPU (Windows/Linux) or Apple silicon (macOS) is recommended; the CPU works
for everything except driving in real time.

```bash
git clone https://github.com/ErnieCoding/earth-rover-hallway-lookup.git
cd earth-rover-hallway-lookup
python -m venv .venv
```

Activate it (`source .venv/bin/activate` on macOS/Linux, `.venv\Scripts\activate` on Windows), then
install PyTorch for your platform from [pytorch.org](https://pytorch.org/get-started/locally/) and the
rest:

```bash
pip install -e ".[all]"
```

```bash
playwright install webkit
```

On Linux, `playwright install-deps webkit` installs the browser's system libraries. Extras can be
installed separately: `vision` (MegaLoc, LightGlue), `sdk` (rover bridge), `keyboard`, `obstacles`
(depth model), `dev` (pytest).

For the rover connection, copy `.env.example` to `.env` and fill in `SDK_API_TOKEN` and `BOT_SLUG`.

## Quick start (offline)

Download the recorded drives (~0.8 GB) into `logs/`:

```bash
python -m rovernav.data.download
```

Build the route map (MegaLoc descriptors for every keyframe; ~5 min on a laptop GPU, cached after):

```bash
python -m rovernav.mapping.build --runs "logs/full/*.h5" "logs/short/*.h5" --base logs/full/run_2.h5
```

Find where a photo was taken (an image file, or a recorded frame as `file.h5:index`):

```bash
python -m rovernav.localize.find_goal --goal logs/short/run_1.h5:289
```

It prints the route position and the evidence, and saves the photo beside the matched keyframe with
the verified matches drawn (`outputs/goal/`).

Replay a recorded drive through the whole navigator, as if it were live:

```bash
python -m rovernav.nav.run --goal logs/full/run_1.h5:1386 --replay logs/full/run_3.h5 --exclude-replayed
```

## Driving the rover

Start the bridge to the rover in one terminal (it opens a browser window that joins the rover's video
stream; the first request takes ~15 s):

```bash
python -m sdk_server
```

**1. Calibrate (once per rover and floor, ~5 min, needs ~1 m of space around the rover).** Each test
asks before moving; Ctrl+C stops the rover.

```bash
python -m rovernav.tools.calibrate check
python -m rovernav.tools.calibrate all
python -m rovernav.tools.calibrate straight --seconds 4
```

`check` measures frame rate and telemetry delays without moving. `all` runs: `rpm-signs` (wheel speed
signs in left and right in-place turns), `latency` (command to wheels, gyro and video), `turn-rate`
(degrees per second per unit command, and the dead time), and `spin360` (a full turn in measured
pulses, to check the gyro). `straight` drives forward and asks for the distance you measured with a
tape. Results go to `outputs/calibration.json`, which the navigator loads. `--simulate` runs the same
tests on the simulated rover, to see what they do without hardware.

**2. Teach the route.** Record 3–5 drives of the whole route (more for start variety), driving
counter-clockwise at a steady pace, turning corners in place where possible:

```bash
python -m rovernav.tools.record --rate 10
```

W/A/S/D drive, Space stops, +/− change speed, Q ends. Put new drives in `logs/<folder>/` and rebuild
the map with one of them as `--base`.

**3. Navigate.** Watch first without moving (push or drive the rover by hand; the log shows what it
would do), then for real:

```bash
python -m rovernav.nav.run --goal goal.jpg --dry-run
python -m rovernav.nav.run --goal goal.jpg
```

Add `--obstacles` to stop for anything standing in the rover's lane (needs the `obstacles` extra).
Each run logs every tick and decision to `outputs/nav/<time>/log.jsonl`.

## Evaluations

All write JSON to `outputs/eval/`. The GPU-heavy ones take minutes on an RTX 4090.

| Command | What it measures |
| --- | --- |
| `python -m rovernav.experiments.goal_eval` | goal lookup on every drive's frames, leave-one-drive-out |
| `python -m rovernav.experiments.replay_eval` | route filter tracking, known and unknown starts |
| `python -m rovernav.experiments.nav_replay --cross` | the whole navigator on recorded drives (shadow mode) |
| `python -m rovernav.experiments.turn_strategies` | corner-turn strategies on the delay-matched simulator |
| `python -m rovernav.experiments.cone_test` | goal lookup and retrieval with synthetic cones |
| `python -m rovernav.experiments.obstacle_test` | the depth-based free-space check |
| `python -m pytest` | unit tests (CPU only, no data or models needed) |

## Project layout

```
rovernav/
  data/         recordings (HDF5), dataset download, frame quality, odometry from wheels + gyro
  vision/       MegaLoc descriptors, ALIKED/LightGlue verification, cones, obstacle depth check
  mapping/      route map format, multi-drive alignment, map building
  localize/     goal lookup (+ look-alike checks), route filter (histogram over route position)
  nav/          robot interface (rover / simulator / replay), turning, safety, odometer, navigator
  tools/        keyboard driving + recording, rover calibration
  experiments/  the evaluations above
  lookup/       frame-to-frame lookup across recordings and its figures (earlier version)
sdk_server/     local HTTP bridge to the rover (frames, telemetry, /control)
examples/       camera_snapshot.py: save frames and print telemetry
tests/          unit tests
```

## Recording format

One HDF5 file per drive (`rovernav.tools.record`): `front_frames` and `rear_frames` (JPEG bytes,
`host_received_timestamps`, `sdk_timestamps`), `accels`, `gyros`, `mags` (x, y, z, t, host_received),
`rpms` (four wheels, t, host_received), `controls` (every command sent) and `key_events`.
`rovernav.data.runs.Run` reads it and the older SDK logger layout.

## Known limits

- The route is driven one way (counter-clockwise). A goal behind the rover is reached by finishing the
  route, turning around at its end and starting again.
- Odometry comes from commands and wheel speed; there is no lateral position, only heading control.
  The corridor keeps the rover on the route, the map keyframes keep its heading.
- The obstacle check stops the rover; it does not plan around obstacles.
- The video arrives 0.6–1.3 s late, so the rover stops at corners and at the goal to look before it
  turns or confirms. A corner takes ~10 s.
- Right-turn wheel speed signs were never recorded; `calibrate rpm-signs` answers that.
