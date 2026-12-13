# How it works, and how well

This document explains every part of the system, the measurements behind each design choice, the
alternatives that were tried, and how each part was tested. Numbers come from the recorded drives in
[Ernie-Coding/earthrover-data](https://huggingface.co/datasets/Ernie-Coding/earthrover-data) unless
marked as simulated or synthetic.

## 1. The rover, as measured from its own recordings

The design depends on a few properties of the EarthRover Mini and its SDK, all measured from the
recordings (`rovernav.data`) before any navigation code was written:

| Property | Measured | Consequence |
| --- | --- | --- |
| Video delay | frames arrive 0.6–1.3 s after capture (0.8 s typical) | the rover must not steer by the newest frame alone |
| Command delay | 0.4–0.6 s from command to wheel response | stops overshoot unless planned for |
| Telemetry | ~2 messages/s, each with ~0.1 s of 50 Hz samples (~20% coverage), arriving 0.42 s late | gyro and wheel data have gaps that must be bridged |
| Gyro | z axis = yaw rate in deg/s, bias ≈ −0.9 deg/s | 4° of drift in a 4 s pulse unless the bias is re-measured |
| Wheel speed | forward at linear 0.5: all wheels ≈ +114 rpm; 0.338 m per wheel revolution (calibrated so four full laps measure the surveyed 131.8 m) | distance from wheels, with the command model as backup |
| Camera | 1024×576, equidistant fisheye, focal 535 px (≈110° across; measured from 19 recorded turns), ~0.15 m above the floor | heading from keypoint shift; floor geometry for obstacles |
| Repeated frames | 6.9% of frames are byte-identical repeats (frozen stream) | never count a repeat as new evidence |

### Wheel speed signs (the RPM question)

- Driving forward or along an arc: all four wheels report positive rpm; the inner side is slower.
- Turning left in place: the left wheels report −10 to −31 rpm and the right wheels +16 to +34 rpm. So
  yes, in place one side is negative and the other positive.
- Turning right in place: **never recorded** (every right corner was driven as an arc), so the sign
  of the right wheels in a right in-place turn is unconfirmed. `python -m rovernav.tools.calibrate
  rpm-signs` measures it in 15 seconds.
- Distance never depends on this: odometry counts no distance while the command is an in-place turn,
  and uses only straight-driving samples to rescale the speed model.

### Data gaps and which frames are useful

| Gap | Where | How it is handled |
| --- | --- | --- |
| No wheel data at all | short/run_2, short/run_3 | distance from the command model (speed per unit command, 0.5 s delay) |
| 0 rpm while driving | full/run_1 reads 0 in 45% of samples while the command says drive | zeros while driving are dropped as missing samples, not read as "stopped" |
| Stuck values | telemetry repeating the same value for > 2 s | flat-line detection removes them |
| Bursty telemetry | everywhere (~20% coverage) | gyro gaps bridged linearly (each sample integrated once); the turn controller waits for samples from after a turn has ended |
| Frozen video | 6.9% repeated frames; freezes of several seconds | repeats skipped everywhere; > 2 s without a new frame stops the rover |
| Constant offset after alignment | short/run_10 (3 m) | after aligning drives by their corners, a vision check against the base drive corrects any consistent offset |
| Telemetry dropout late in a drive | full/run_1 at 112–127 m | its own positions there are ~2.3 m off; this is the only source of "wrong" answers in the goal evaluation |

Not every frame is equally useful, and each kind is treated differently:

- **Repeated frames** carry no new information: skipped by the route filter, the turn controller,
  the safety monitor and map building.
- **Low-detail frames** (white walls, mean gradient score < 21) are weak evidence: kept, but the route
  filter trusts them less (likelihood sharpness 5 instead of 14), so a featureless stretch cannot pull
  the position estimate around.
- **Frames during in-place turns** show the rover rotating on the spot: the map keeps keyframes every
  8° through each corner (labelled with the corner and how far through it they are), but the live
  route filter is not updated while turning: position along the route does not change, and the
  rotating view is compared with the map only after the turn, once the rover has settled.
- **Frames taken while moving** show where the rover was ~0.8 s earlier. Map positions are taken at
  capture time, and the live filter is advanced by the odometry between capture times, not arrival
  times.

## 2. Teach: the route map

`python -m rovernav.mapping.build` turns recorded drives into one map:

1. **Odometry per drive**: distance from wheels (with the fixes above) and heading from the gyro.
   Corners are found as gyro rotations of 30° or more (merging pieces split by short pauses).
2. **Alignment**: every drive's corners are matched to the base drive's corners, and its distance is
   stretched piecewise between corners (shift-only before the first and after the last). A vision
   residual (median offset of each frame's most similar base keyframe) corrects consistent errors.
   Agreement with vision: 0.3–0.7 m median, 90th percentile ≤ 1.8 m.
3. **Keyframes**: every 0.25 m of travel and every 8° of rotation, from all drives ("multi-experience":
   15 drives give several views of every place, which is what makes the map robust to lighting, start
   position and the line a drive took).
4. **Descriptors**: MegaLoc (DINOv2 ViT-B + SALAD aggregation, 8448-d) for front and rear camera.

The current map: 3283 keyframes from 15 drives (4 full laps, 11 partial), route 130.5 m with corners
L83° at 34.8 m, L69° at 64.4 m, L80° at 96.7 m and R95° at 126.2 m.

## 3. Look up: where was the goal photo taken? (and look-alike corridors)

`rovernav.localize.goal`:

1. **Retrieve**: MegaLoc similarity of the photo to all keyframes; the top 80 are grouped into places
   (keyframes within 3 m).
2. **Verify**: for the top 4 places, the photo is matched to the best keyframes of two different
   drives with ALIKED keypoints + LightGlue, and the matches are filtered by a fundamental matrix fitted
   with MAGSAC++ (the right model for a 3D scene seen from two positions; a homography assumes one
   plane and wrongly rejects correct matches in corridors).
3. **Decide**, with checks against look-alike corridors:
   - **minimum evidence**: similarity ≥ 0.30 and ≥ 34 geometric inliers (fewer, ≥ 15, only when at
     least 3 drives agree with similarity ≥ 0.5 — white walls yield few keypoints);
   - **distinctiveness**: if another place at least 6 m away also passes and has ≥ 60% of the winner's
     inliers, the photo could be either; the answer is **ambiguous** with both positions;
   - **same corridor**: a rival on the same straight (no corner in between, ≤ 15 m) widens the
     reported range instead (the photo is somewhere along that straight, which is still useful);
   - **multi-drive support** is reported with every answer.
4. **In navigation**, an ambiguous goal is handled by visiting the candidates in route order and
   verifying the live view against the goal photo at each; only a verified stop counts as arrival.
   While driving, look-alikes are also excluded by continuity: the route filter only moves forward by
   the measured distance, so a look-alike 20 m away cannot capture the estimate.

**Evaluation** (`rovernav.experiments.goal_eval`, leave-one-drive-out, a goal every 2 m of every
drive, 429 goals):

| Stage | Within 3 m | Median error |
| --- | --- | --- |
| MegaLoc retrieval alone | 99.5% | 0.41 m |
| + verification + checks | **99.3%** correct, 0.23% ambiguous, 0% not found, 0.47% wrong | 0.40 m |
| low-detail goals only (49) | 98.0% correct, 2.0% wrong | |

The two wrong answers are both in full/run_1 between 112 and 127 m, where that drive's own wheel
telemetry dropped out and its ground truth is ~2.3 m off; the answers agree with the other drives.

## 4. Repeat: localization on the route

`rovernav.localize.route_filter` is a histogram filter over route position (0.5 m bins):

- **predict**: shift by the odometry distance between the two frames' capture times, blur by
  0.15 m + 10% of the distance; probability never wraps around the route end (a U-turn there resets it);
- **update**: likelihood from MegaLoc similarity to the keyframes in each bin (front camera, and the
  rear camera at half weight), sharpness 14 (5 for low-detail frames), with a floor so one bad frame
  cannot zero the true position;
- **localized** when ≥ 60% of the probability is within 2 m of the peak and the spread is ≤ 1.5 m.

**Start position**: the filter starts uniform over the whole route, so the rover can start anywhere
along it. It also checks whether the rover faces backwards (its front view then matches the map's rear
camera better than its front camera) and turns around first.

**Evaluation** (`rovernav.experiments.replay_eval`): each of the 15 drives replayed at 4 Hz against a
map without that drive's keyframes.

| Start | Result |
| --- | --- |
| known (±3 m) | 99.7% of ticks within 3 m, 87.2% within 1 m; 0.29% of ticks confidently > 3 m off |
| unknown (uniform), started at 0/25/50/75% of each drive | 60/60 localized, median 0.2 s; 99.4% within 3 m afterwards |

All confident errors come from short/run_3, which has no wheel data: its ground truth beyond its last
corner comes from the command model and is itself uncertain by ~3 m.

## 5. Corners with late frames: stop, settle, pulse

The question: can the rover stop for a moment, let the frames catch up, and turn in a way that the
frames can follow? Yes, and that is what it does (`rovernav.nav.turning`):

1. **Stop and settle**: stop, then wait until the video *shows* the rover standing still: moving
   frames followed by two consecutive new frames whose mean grey difference is < 1.0 (measured: a
   still rover gives ≤ 0.95, driving ≥ 1.3, turning ≥ 1.8). If no motion was seen, wait at least
   2.2 s (command delay + spin-down + oldest frame). The gyro must also have delivered samples from
   after the rotation ended. The gyro bias is re-measured from that still period. A settle takes
   ~2–3 s.
2. **Pulse**: turn in place for a computed time (dead time + angle ÷ turn rate). The first pulse covers
   80% of the corner, so even a 25% error in the turn-rate model cannot overshoot.
3. **Measure**: after settling, the gyro gives the rotation; vision gives the remaining angle: LightGlue
   keypoint shift between the settled frame and the map keyframe 1.5 m into the next corridor
   (heading = shift ÷ 535 px focal). Vision wins when the two agree within 25°.
4. **Learn**: the turn rate is updated from each pulse, so later pulses are right for this floor and
   battery level.
5. **Repeat** with the remaining angle until within 6°.

**Alternatives compared** (`rovernav.experiments.turn_strategies`): 500 turns per strategy on a
simulated rover with the measured delays (command 0.4–1.0 s, frames 0.6–1.3 s with jitter, telemetry
bursts 0.42 s late, gyro bias and noise) and the true turn rate ±25% off the model. Turns: the route's
four corners and a 180° U-turn.

| Strategy | Within 6° | Within 10° | Median error | Worst | Time (median) |
| --- | --- | --- | --- | --- | --- |
| **stop–settle–pulse, gyro + vision (used)** | **94.2%** | **100%** | 2.3° | 8.2° | 9.9 s |
| stop–settle–pulse, gyro only (featureless corner) | 77.0% | 95.8% | 3.3° | 18.4° | 10.0 s |
| one timed turn from the rate model | 24.8% | 42.2% | 11.9° | 47.2° | 7.2 s |
| turn until the newest frame says aligned | 0% | 0% | 67.5° | 114.8° | 6.7 s |
| same, at 40% turn speed | 0% | 1.2% | 22.3° | 38.6° | 9.5 s |
| stop when the delay-compensated gyro predicts arrival | 18.8% | 31.8% | 16.9° | 54.9° | 7.6 s |

Turning until the image looks right overshoots by the rotation during the frame delay (~70° at full
turn rate); slowing down reduces but does not remove it; predictive stopping depends on knowing the
delays exactly, which vary from 0.4 to 1.0 s. Stop–settle–pulse needs no delay model at all: it waits
until the evidence is current.

## 6. Driving along the route and arriving

`rovernav.nav.navigator`, ~10 ticks per second:

- **Position now** = the filter's estimate for the newest frame + the distance driven since that
  frame was captured (`rovernav.nav.odometer`: commands delayed by 0.5 s × the speed model, rescaled
  by wheel rpm when straight-driving samples are fresh).
- **Heading**: every 0.5 s, LightGlue matches the frame to the map keyframe at its position; the
  heading difference minus the gyro rotation since the frame was captured (the frame is ~0.8 s old)
  steers with a ~3 s time constant.
- **Speed**: 0.4 cruising, 0.25 within 4 m of a corner or 6 m of the goal, 0.2 while not localized.
  If localization is lost for > 4 s and 10 m, the rover stops and reports "lost".
- **Corners**: stop 0.4 m before the corner start, turn with the controller above, re-centre the filter
  on the corner.
- **Goal behind**: drive to the route end, U-turn, restart at the route start (driving is one-way).
- **Arrival** (3 m, facing): stop 1 m before the goal's route position; verify the goal photo against
  the live view (LightGlue inliers); creep forward in 0.5 m steps while the match improves; turn in
  place by the measured heading difference until within 10° of the goal's direction; verify again.
  A goal photographed part-way through a corner gets that fraction of the corner's turn.

**Why 3 m rather than 1 m**: tracking error is 0.4–0.7 m median but its 95th percentile is
0.7–2.2 m, and the replay arrival errors reach 1.4 m; a 1 m tolerance would fail a noticeable share
of arrivals, so arrival stays at 3 m with the facing check.

**Evaluation** (`rovernav.experiments.nav_replay`): the full navigator in shadow mode on recorded
drives (it decides; the recording drives). The goal photo comes from another drive, and both drives
are removed from the map. The stop position is where the rover would come to rest: the recording's
position one command delay plus one frame delay after the stop decision.

| Drive | Goal photo | Goal at | Stops at | Error |
| --- | --- | --- | --- | --- |
| full/run_1 | full/run_4 | 49.9 m | 48.5 m | −1.41 m |
| full/run_1 | full/run_4 | 110.0 m | 109.9 m | −0.14 m |
| full/run_4 | full/run_1 | 50.1 m | 50.6 m | +0.53 m |
| full/run_4 | full/run_1 | 109.9 m | 109.3 m | −0.66 m |
| full/run_2 | full/run_3 | 29.9 m | 28.6 m | −1.26 m |
| full/run_2 | full/run_3 | 70.1 m | 67.9 m | −2.18 m |
| full/run_2 | full/run_3 | 120.0 m | 119.2 m | −0.86 m |
| full/run_3 | full/run_2 | 30.0 m | 29.7 m | −0.38 m |
| full/run_3 | full/run_2 | 70.0 m | 71.1 m | +1.18 m |
| full/run_3 | full/run_2 | 119.9 m | 121.4 m | +1.50 m |

10/10 within 3 m, mean −0.37 m, all with the planned stop 1 m before the goal (the last six with cone
handling on). Early stops are the safer side: live, the rover creeps forward while the match with the
goal photo improves; it cannot back up.

All localized from a uniform prior at the start, tracked with 0.1–0.7 m median error, and passed up
to four corners. Replays cannot test the turning itself or the final facing turn; the simulator
covers turning, and the rover covers the rest.

## 7. Traffic cones that were not there during teaching

Cones that appear only at test time change the view in two places: the goal photo (if it was taken with
cones present) and the live frames. The tests use synthetic cones (`rovernav.vision.cones`) drawn into
held-out frames with the camera's real geometry: a 0.45 or 0.70 m cone standing on the floor 0.6–4 m
ahead, projected with the fisheye model at the camera's 0.15 m height, with white bands, shading, a
base, blur and noise.

Handling: cones are found by colour (HSV orange) and shape (standing on the floor, narrowing upwards,
0.25–0.95 m tall for its distance, not cut off by the frame edge). The shape test matters: the route
has orange doors and an orange wall panel that a colour-only detector flagged in 16% of keyframes;
with the shape test that drops to 1.7%, while 99.9% of synthetic cone pixels are still found when the
cone is fully in view. Found cones are filled in from their surroundings before MegaLoc and masked
out of keypoint matching.

`rovernav.experiments.cone_test` (map has no cones):

| Test | No cone | Cone 1–4 m ahead | + handling | Cone 0.6–1.5 m ahead | + handling |
| --- | --- | --- | --- | --- | --- |
| live-frame retrieval within 3 m (400 frames) | 99.75% | 99.25% | 99.25% | 99.0% | 99.25% |
| goal lookup correct (118 goals) | 100% | 98.3% (1.7% wrong) | **100%** | 98.3% (1.7% not found, 0 wrong) | 98.3% (1.7% not found, 0 wrong) |

So: place recognition is robust to cones by itself (MegaLoc describes the whole scene, a cone is a
small part of it), but a cone in the goal photo occasionally misled the verification; with handling
those errors disappear. Handling is on by default (`--no-cone-handling` turns it off). A close cone
hiding much of the view makes the lookup say "not found" rather than answer wrongly.

Limits of the test: drawn cones have no real shadows, reflections or perspective lighting. Recording
a short drive with real cones in place and running `find_goal` on its frames confirms it.

## 8. Obstacles

What is implemented:

1. **Telemetry and video checks** (`rovernav.nav.safety`), always on: frozen video (> 2 s without a new
   frame), stall (driving commanded for 2 s but the view static and the wheels still for 1.5 s; wheel
   speed alone is not trusted because of the 0-rpm dropouts), and a bump (horizontal acceleration above
   1.2 g; the recordings peak at 1.0 g, most drives below 0.5 g; with ~20% telemetry coverage this is a
   backup only).
2. **Camera free-space check** (`rovernav.vision.obstacles`, `--obstacles`): Depth Anything V2
   (metric indoor, small, ~25M parameters, 55 ms per frame on a laptop RTX 3080) predicts depth. Its
   metric scale is wrong for a camera 0.15 m above the floor (it was trained on head-height cameras and
   puts the floor 2.5–6× too far), so the scale is never used:
   - a **floor reference** (median predicted depth over 200 clear corridor keyframes) says how the
     empty floor looks to the model;
   - pixels much nearer than that (< 0.6×), stacked at least as tall as a 12 cm object at their
     distance, stand up from the floor;
   - the **distance** comes from geometry: the lowest standing pixel in a column is where the object
     meets the floor, whose distance follows from the camera height and the fisheye model;
   - blocked if ≥ 15% of the rover's lane (±0.3 m) is occupied within 1 m, on 2 of the last 3 frames;
   - walls are expected in the last 2 m before a corner (the rover stops there anyway), so the check is
     paused there; when blocked, the rover stops and waits up to 30 s for the lane to clear.

`rovernav.experiments.obstacle_test` (per single frame, before the 2-of-3 vote):

| Frames | Flagged as blocked |
| --- | --- |
| clear corridor (150) | 2.7% (all in the open atrium, where the tiled floor differs from the corridors) |
| synthetic cone in the lane 0.5–0.9 m ahead (150) | **94.7%**, distance error median 0.09 m |
| synthetic cone 2–4 m ahead (150, should not stop yet) | 3.3% |
| facing the wall at a corner start (40) | 25% (paused there in navigation) |

Other options, and when they are worth it:

| Approach | Strengths | Weaknesses |
| --- | --- | --- |
| Larger or newer metric depth (Depth Anything 3, Depth Pro, UniDepthV2, Metric3D v2, MoGe-2) | sharper edges, some handle unusual camera heights and fisheye better | 5–20× slower; still monocular; worth benchmarking on the 4090 with the same test |
| Floor segmentation (SegFormer/Mask2Former "floor" class, or a small model trained on these hallways) | free space directly, fast | trained on other floors; reflections on shiny floors |
| Open-vocabulary detection (YOLO-World, Grounding DINO, OWLv2) + SAM 2 | finds named things ("cone", "person", "box") | misses unnamed obstacles; no distance by itself (use the floor-contact geometry above) |
| Map difference: compare the live view with the keyframe at the same place | flags anything new, class-agnostic, uses the map that already exists | needs good alignment; lighting changes cause false alarms |
| A small time-of-flight or ultrasonic sensor | measures distance directly, no learning | needs hardware on the rover |

Planning around obstacles (instead of stopping) is not implemented: the rover has no lateral position
estimate, only heading. A simple extension is to steer toward the clearer side of the lane while
holding the route heading.

## 9. Code map

| Module | Role |
| --- | --- |
| `rovernav.data.runs` | read recordings (two HDF5 layouts) |
| `rovernav.data.quality` | repeated frames, detail score, flat-line telemetry, live frame checks |
| `rovernav.data.odometry` | wheel/command distance, gyro heading, corners, wheel-scale calibration |
| `rovernav.mapping.align` / `build` / `route_map` | multi-drive alignment, keyframes, the map file |
| `rovernav.vision.megaloc` / `verify` | global descriptors; keypoints, matching, geometric verification, heading |
| `rovernav.vision.cones` / `obstacles` | cone drawing/detection/removal; depth-based free space |
| `rovernav.localize.goal` / `find_goal` | goal lookup and its CLI |
| `rovernav.localize.route_filter` | position along the route |
| `rovernav.nav.robot` / `sim` / `replay_robot` | the rover, a delay-matched simulator, a recorded drive played back |
| `rovernav.nav.turning` / `odometer` / `safety` / `navigator` / `run` | driving |
| `rovernav.tools.calibrate` / `record` / `keyboard` | rover calibration, recording, keyboard driving |
| `rovernav.lookup` | earlier frame-to-frame lookup across recordings, with its figures |
