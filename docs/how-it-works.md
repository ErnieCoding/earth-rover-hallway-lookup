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
   after the rotation ended (1.6 s after the stop, plus 0.3 s of still samples). The gyro bias is
   re-measured from that still period. A settle takes ~2–3 s.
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
- **Arrival** (3 m, facing): stop 1 m before the goal's route position, or earlier if the live
  view's match with the goal photo has clearly peaked and fallen (the goal was there); verify the goal photo against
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

## 7. Cones that were not there during teaching

The cones expected on the route are about as tall as the rover (~0.2–0.4 m), red, yellow, green or
blue, usually standing in the middle of the path, sometimes at a goal (and then also in the goal
photo). They change the view in two places: the goal photo and the live frames. The tests draw
synthetic cones (`rovernav.vision.cones`) into held-out frames with the camera's real geometry
(fisheye model, camera 0.15 m above the floor), with or without bands and base, shading, blur and
noise.

**Finding them.** Strongly coloured blobs, one colour range at a time, accepted only if shaped like
a cone standing on the floor: touching the floor below the horizon, narrowing upwards, as tall as a
0.12–0.8 m object at the distance where it meets the floor, not cut off by the frame edge. The
floor contact also gives each cone's distance and sideways position (synthetic: ~0.1 m error).
All synthetic cones 1–4.5 m away were found.

**Ignoring what was always there.** The route has an orange wall panel, orange doors, a blue bin and
red chairs; some pass the shape test (3.4% of keyframes). Anything coloured that the recorded drives
saw at the same spot (same colour, position and size, in ≥ 2 keyframes) belongs to the place and is
ignored (`KnownBlobs`, built once per map and cached next to it as `route_map.cones.json`). Tested
leaving each drive out: frames with a false cone drop from 113 to 14 of 3283, and frames that would
have triggered a needless avoidance from 42 to 5 (before the 2-of-3-frame vote).

**Handling them in recognition.** New cones are filled in from their surroundings before MegaLoc and
masked out of keypoint matching. With no cone found, the image goes through untouched: the pipeline
is exactly the one without cones.

`rovernav.experiments.cone_test` (118 goals, 400 retrieval frames; the map has no cones):

| Condition | Live-frame retrieval within 3 m | Goal lookup correct | Wrong |
| --- | --- | --- | --- |
| no cone | 99.75% | 100% | 0% |
| no cone, cone handling on | 99.75% | 100% | 0% |
| cone 1–4 m ahead | 99.5% | 99.2% | 0.8% |
| cone 1–4 m ahead, handled | 99.5% | **100%** | 0% |
| cone 0.6–1.5 m ahead | 99.75% | 98.3% | 1.7% |
| cone 0.6–1.5 m ahead, handled | 99.5% | 97.5% | 1.7% (+0.8% not found) |

A very close cone hides the near part of the view; the two wrong answers put the goal 3.1–3.6 m
too far along the right corridor (not a look-alike corridor). Arrival covers this: on the final
approach the live view is matched against the goal photo, and once that match has clearly peaked and
fallen, the rover stops there instead of driving on to the looked-up position.

## 8. Obstacles: seeing them and stepping around them

**Seeing them** (`rovernav.nav.navigator.Navigator.perceive`), on every new frame:

1. cones from the colour detector above, at any range (accurate, cheap: ~4 ms per frame);
2. anything else standing in the lane within 1 m from the depth check (`rovernav.vision.obstacles`;
   on by default once the floor reference is fitted): Depth Anything V2 (small, ~55–70 ms per frame on
   a laptop RTX 3080). Its metric scale is wrong for a camera 0.15 m above the floor, so it is never
   used directly: a floor reference (median depth over 200 clear corridor keyframes) says how the empty
   floor looks to the model; pixels much nearer than that, standing at least 12 cm tall, are obstacles,
   and their distance comes from where they meet the floor (camera geometry). It is a close-range
   backup only: at longer range it misjudges ~10% of clear frames (patterned floor), within 1 m with
   ≥ 15% of the lane occupied ~3%.

An obstacle counts once seen in 2 of the last 3 frames. Things beyond the next corner are ignored (the
rover turns before reaching them), as are walls in the last 2 m before a corner.

**What the rover does** (`rovernav.nav.avoid`):

- within 2.5 m: slow down;
- within 1.4 m: stop, settle, measure it again on 3 fresh frames, and step around it:
  turn out (25–60°, steeper when closer) to the side away from its offset, drive diagonally until
  shifted past its edge plus the rover's half-width plus 0.2 m, turn back to the route heading
  (checked against the map keyframe by vision, which also re-anchors the gyro), drive past it, turn in,
  drive back to the original line (the sideways offset is tracked from distance × sin(heading) of every
  leg), turn back to the route heading (vision-checked again). Each leg stops if anything comes within
  0.35 m of the rover's own path; if the obstacle is still in the way while passing, the rover steps
  15 cm further aside (up to twice);
- if it cannot get past: turn back to the route heading, wait up to 30 s for the way to clear (a
  person), try the other side, otherwise stop and report "blocked";
- **at the goal**: an obstacle standing between 1.5 m before the goal and beyond it (e.g. the cone in
  the goal photo) is not avoided; the rover stops 0.6 m in front of it and arrives as usual.

`rovernav.experiments.avoid_sim`: 200 side-steps on the simulated rover (measured delays, ±25%
turn-rate and ±10% speed errors), corridor 1.8–2.6 m wide, a cone 0.2–0.36 m across within 0.25 m of
the middle, the rover starting up to 0.15 m off-centre. The camera is simulated from each frame's late
pose (cone distance and sides with noise, walls where the lane meets them).

| Result | |
| --- | --- |
| passed, back on the line within 0.25 m and 8° | **99.5%** |
| touched the cone / a wall | 0% / 0% |
| closest approach to the cone (5th percentile) | 0.11 m |
| sideways offset afterwards (95th percentile) | 0.15 m |
| time per side-step (median) | 44 s |

**End to end** (`rovernav.experiments.nav_replay --cones`): recorded drives replayed through the whole
navigator with a blue cone drawn into the frames 12 m before the goal and a red one 1.5 m beyond the
goal (also drawn into the goal photo). Both runs: the goal was found (the photo's cone detected and
masked), the mid-route cone was flagged for avoidance when it came within reach and never mistaken
for the goal's, the goal's cone was recognised as standing at the goal, and the stop was within 3 m
(−1.31 m, +0.53 m). A replay cannot carry out the side-step itself (the recording drives); the
simulator covers that.

Other ways to see obstacles, and when they are worth it:

| Approach | Strengths | Weaknesses |
| --- | --- | --- |
| Larger or newer metric depth (Depth Anything 3, Depth Pro, UniDepthV2, Metric3D v2, MoGe-2) | sharper edges; some handle unusual camera heights | 5–20× slower; still monocular; worth benchmarking on the 4090 with obstacle_test |
| Floor segmentation (SegFormer/Mask2Former "floor", or a small model trained on these hallways) | free space directly, fast | trained on other floors; reflections on shiny floors |
| Open-vocabulary detection (YOLO-World, Grounding DINO, OWLv2) + SAM 2 | finds named things ("cone", "person", "box") | misses unnamed obstacles; distance from the floor-contact geometry above |
| Map difference: the live view vs the keyframe at the same place | anything new, class-agnostic, uses the existing map | needs good alignment; lighting changes cause false alarms |

## 9. Code map

| Module | Role |
| --- | --- |
| `rovernav.data.runs` | read recordings (two HDF5 layouts) |
| `rovernav.data.quality` | repeated frames, detail score, flat-line telemetry, live frame checks |
| `rovernav.data.odometry` | wheel/command distance, gyro heading, corners, wheel-scale calibration |
| `rovernav.mapping.align` / `build` / `route_map` | multi-drive alignment, keyframes, the map file |
| `rovernav.vision.megaloc` / `verify` | global descriptors; keypoints, matching, geometric verification, heading |
| `rovernav.vision.cones` / `obstacles` | cone drawing, detection, position, removal, known blobs; depth-based free space |
| `rovernav.localize.goal` / `find_goal` | goal lookup and its CLI |
| `rovernav.localize.route_filter` | position along the route |
| `rovernav.nav.robot` / `sim` / `replay_robot` | the rover, a delay-matched simulator, a recorded drive played back |
| `rovernav.nav.turning` / `avoid` / `odometer` / `safety` / `navigator` / `run` | driving |
| `rovernav.tools.calibrate` / `record` / `keyboard` / `capture` | rover calibration, recording, keyboard driving, saving one frame |
| `rovernav.lookup` | earlier frame-to-frame lookup across recordings, with its figures |
