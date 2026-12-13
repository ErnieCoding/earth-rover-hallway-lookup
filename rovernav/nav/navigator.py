"""Drive along the taught route to the place shown in a goal photo, and stop there facing it.

Steps:
1. Goal: find the goal photo's route position (localize.goal). Ambiguous goals give several
   candidate positions; they are visited in route order until one verifies.
2. Localize: with the rover still, a few frames (front and rear) narrow the route filter from a
   uniform prior. If the view is not distinctive, creep forward holding the gyro heading until it is.
   A rover placed facing backwards is detected (its front view matches the map's rear camera) and
   turned around first.
3. Drive: every new frame moves the filter by the odometry between capture times and weighs it by
   MegaLoc similarity. The current position is the filter's estimate for the newest frame plus the
   distance driven since that frame was captured. Heading is held by matching the frame to the map
   keyframe at that position (LightGlue shift), minus the gyro rotation since the frame was taken.
4. Corners: stop at the corner, settle, turn in measured pulses (nav.turning), re-centre the filter.
5. Goal behind the rover: drive to the route end, U-turn there and continue from the route start
   (the route is driven counter-clockwise only).
6. Arrive: slow down near the goal, stop just before it, verify the goal photo against the live
   frame (LightGlue inliers), turn in place to face it, verify again.

`shadow=True` runs every decision without moving the rover: commands are logged, not obeyed, and
corners are skipped. With ReplayRobot this replays a recorded drive offline; with SdkRobot(dry_run=True)
it follows a rover driven by hand.
"""

from __future__ import annotations

import json
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..data.odometry import OdometryModel
from ..data.quality import LOW_DETAIL, LiveFrameCheck
from ..localize.goal import GoalConfig, GoalResult, locate_goal
from ..localize.route_filter import FilterConfig, RouteFilter
from ..mapping.build import FRAME_LAG_S
from ..vision.cones import detect_cones, remove_cones
from .odometer import Odometer
from .robot import Frame, Robot
from .safety import SafetyConfig, SafetyMonitor
from .turning import TurnConfig, TurnController, TurnModel


@dataclass
class NavConfig:
    cruise: float = 0.4  # linear command (0.5 = 0.64 m/s on the recorded drives)
    approach: float = 0.25  # near corners and the goal
    creep: float = 0.2  # while not localized
    tick_s: float = 0.1
    frame_lag_s: float = FRAME_LAG_S
    # Localization
    start_frames: int = 3
    localized_spread_m: float = 1.5
    lost_after_s: float = 4.0
    lost_abort_m: float = 10.0
    backwards_margin: float = 0.08
    # Heading hold
    heading_every_s: float = 0.5
    heading_gain: float = 0.004  # angular command per degree (~3 s time constant at 80 deg/s)
    max_steer: float = 0.15
    heading_min_inliers: int = 25
    # Corners
    corner_slow_m: float = 4.0
    corner_stop_lead_m: float = 0.4  # stopping distance at approach speed
    # Arrival
    arrive_window_m: float = 6.0
    arrive_stop_before_m: float = 1.0  # stop short of the goal: creeping forward fixes an early stop, nothing fixes a late one
    arrive_min_inliers: int = 34
    facing_tol_deg: float = 10.0
    creep_step_m: float = 0.5
    creep_max_m: float = 2.5
    # Safety
    retry_wait_s: float = 3.0
    max_retries: int = 3
    obstacle_wait_s: float = 30.0
    max_runtime_s: float = 900.0


@dataclass
class NavResult:
    status: str  # arrived / not_verified / goal_not_found / lost / aborted / timeout
    goal: dict = field(default_factory=dict)
    final_s: float = float("nan")
    stop_truth: dict | None = None  # replay only: the recorded frame when the rover would have stopped
    inliers: int = 0
    heading_deg: float = float("nan")
    seconds: float = 0.0
    log_dir: str = ""


class Perception:
    """MegaLoc descriptors, LightGlue keypoints (with a cache for map keyframes), heading to the map.

    With handle_cones, traffic cones (absent when the route was recorded) are found by colour and
    shape, filled in before MegaLoc and masked out of keypoint matching (see experiments/cone_test).
    """

    def __init__(self, route_map, megaloc, verifier, cache: int = 96, handle_cones: bool = True) -> None:
        self.map = route_map
        self.megaloc = megaloc
        self.verifier = verifier
        self.handle_cones = handle_cones
        self.cache: OrderedDict = OrderedDict()
        self.cache_size = cache
        self.front = route_map.front_f32()
        nodes = route_map.nodes
        self.straight = nodes["turn"] < 0

    def clean(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """(image with cones filled in, keypoint mask with 0 on cones); unchanged if none found."""
        if not self.handle_cones:
            return image, None
        cones = detect_cones(image)
        if not cones.any():
            return image, None
        return remove_cones(image, cones), cv2.bitwise_not(cones)

    def describe(self, image: np.ndarray) -> np.ndarray:
        return self.megaloc([self.clean(image)[0]])[0]

    def features(self, image: np.ndarray):
        return self.verifier.features(image, self.clean(image)[1])

    def node_features(self, i: int):
        if i in self.cache:
            self.cache.move_to_end(i)
            return self.cache[i]
        feats = self.verifier.features(self.map.image(int(i)))
        self.cache[i] = feats
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return feats

    def best_node(self, s: float, desc: np.ndarray, radius: float = 1.5, straight_only: bool = True) -> int | None:
        near = self.map.nodes_near(s, radius)
        if straight_only:
            near = near[self.straight[near]]
        if len(near) == 0:
            return None
        return int(near[np.argmax(self.front[near] @ desc)])

    def heading_to(self, feats, node: int) -> tuple[float, int]:
        """Degrees to turn (positive = left) so the live view faces like map keyframe `node`."""
        m = self.verifier.match(feats, self.node_features(node))
        return m.heading_deg(), m.inliers


class Navigator:
    def __init__(self, robot: Robot, route_map, megaloc, verifier, odometry: OdometryModel | None = None,
                 cfg: NavConfig | None = None, filter_cfg: FilterConfig | None = None,
                 goal_cfg: GoalConfig | None = None, turn_cfg: TurnConfig | None = None,
                 safety_cfg: SafetyConfig | None = None, obstacle_check=None, shadow: bool = False,
                 log_dir: str | Path | None = None, use_rear: bool = True, handle_cones: bool = True) -> None:
        self.robot = robot
        self.map = route_map
        self.cfg = cfg or NavConfig()
        self.goal_cfg = goal_cfg
        self.perception = Perception(route_map, megaloc, verifier, handle_cones=handle_cones)
        self.verifier = verifier
        odometry = odometry or OdometryModel()
        self.odometer = Odometer(odometry)
        self.filter = RouteFilter(route_map, filter_cfg)
        self.turner = TurnController(robot, TurnModel(odometry.deg_per_s_per_angular, odometry.turn_dead_time_s),
                                     turn_cfg)
        self.safety = SafetyMonitor(safety_cfg, obstacle_check)
        self.shadow = shadow
        self.use_rear = use_rear and route_map.rear is not None
        self.check = LiveFrameCheck()
        self.last_frame: Frame | None = None
        self.last_capture: float | None = None
        self.estimate = {"s": float("nan"), "localized": False, "confidence": 0.0, "spread_m": float("inf")}
        self.yaw_history: list[tuple[float, float]] = []
        self.command_now = (0.0, 0.0)
        self.steer = 0.0
        self.last_heading_t = -np.inf
        self.log_dir = Path(log_dir) if log_dir else None
        self.log_file = None
        self.started = time.time()

    # --- plumbing ----------------------------------------------------------------------------
    def log(self, event: str, **data) -> None:
        if self.log_file is None:
            return
        row = {"t": round(self.robot.now(), 3), "event": event, **data}
        self.log_file.write(json.dumps(row, default=_jsonable) + "\n")
        self.log_file.flush()

    def command(self, linear: float, angular: float = 0.0) -> None:
        """Send a command (in shadow mode only record it: the odometer follows what the rover does)."""
        self.command_now = (float(linear), float(angular))
        if self.shadow:
            return
        now = self.robot.now()
        self.odometer.command(now, linear)
        self.safety.note_command(now, linear)
        self.robot.command(linear, angular)

    def stop(self) -> None:
        self.command(0.0, 0.0)

    def yaw_at(self, t: float) -> float:
        if not self.yaw_history:
            return self.robot.gyro.yaw
        times, yaws = zip(*self.yaw_history)
        return float(np.interp(t, times, yaws))

    def position_now(self) -> float:
        """Filter estimate for the newest frame plus what was driven since it was captured."""
        if self.last_capture is None or not np.isfinite(self.estimate["s"]):
            return float("nan")
        return self.estimate["s"] + self.odometer.distance - self.odometer.at(self.last_capture)

    def sense(self) -> Frame | None:
        """One tick of sensing. Returns the frame if it is new (and updates the filter with it)."""
        robot = self.robot
        now = robot.now()
        telemetry = robot.telemetry() or {}
        self.safety.note_telemetry(now, telemetry)
        if self.shadow and hasattr(robot, "replay_linear"):
            self.odometer.command(now, robot.replay_linear())
        self.odometer.update(now, telemetry)
        self.yaw_history.append((now, robot.gyro.yaw))
        self.yaw_history = self.yaw_history[-400:]
        frame = robot.frame()
        if frame is None or frame is self.last_frame:
            return None
        self.last_frame = frame
        info = self.check(frame.jpeg, frame.image)
        self.safety.note_frame(now, info)
        if info["repeat"]:
            return None
        capture = frame.received - self.cfg.frame_lag_s
        if self.last_capture is not None:
            self.filter.predict(max(self.odometer.at(capture) - self.odometer.at(self.last_capture), 0.0))
        self.last_capture = capture
        cleaned, frame.mask = self.perception.clean(frame.image)
        frame.desc = self.perception.megaloc([cleaned])[0]
        rear_desc = None
        if self.use_rear:
            rear = robot.rear_frame()
            if rear is not None:
                rear_desc = self.perception.describe(rear.image)
        frame.low_info = info["detail"] < LOW_DETAIL
        self.filter.update(frame.desc, rear_desc, frame.low_info)
        self.estimate = self.filter.estimate()
        self.estimate["localized"] = bool(self.estimate["localized"] and
                                          self.estimate["spread_m"] <= self.cfg.localized_spread_m)
        frame.info = info
        return frame

    # --- steps --------------------------------------------------------------------------------
    def find_goal(self, image: np.ndarray) -> GoalResult:
        cleaned, mask = self.perception.clean(image)
        result = locate_goal(cleaned, self.map, self.perception.megaloc, self.verifier, self.goal_cfg, mask=mask,
                             node_features=self.perception.node_features)
        self.log("goal", **result.to_dict())
        return result

    def facing_backwards(self, desc: np.ndarray) -> bool:
        rear = self.map.rear_f32()
        if rear is None:
            return False
        front_best = float(np.max(self.perception.front @ desc))
        rear_best = float(np.max(rear @ desc))
        self.log("orientation_check", front_best=front_best, rear_best=rear_best)
        return rear_best > front_best + self.cfg.backwards_margin

    def localize(self) -> bool:
        cfg, robot = self.cfg, self.robot
        self.stop()
        self.turner.settle(robot.now())
        seen = 0
        backwards_votes = 0
        deadline = robot.now() + 10.0
        while seen < cfg.start_frames and robot.now() < deadline:
            frame = self.sense()
            if frame is not None:
                seen += 1
                backwards_votes += self.facing_backwards(frame.desc)
            robot.sleep(cfg.tick_s)
        if seen and backwards_votes > seen / 2 and not self.shadow:
            self.log("facing_backwards")
            self.turner.turn(180.0)
            self.filter.reset()
            self.last_capture = None
        self.log("localize_still", **self.estimate)
        if self.estimate["localized"]:
            return True
        # Not distinctive here: creep forward holding the heading until the filter is sure
        yaw0 = robot.gyro.yaw
        start = self.odometer.distance
        while self.odometer.distance - start < cfg.lost_abort_m and not self.out_of_time():
            frame = self.sense()
            error = yaw0 - robot.gyro.yaw
            self.command(cfg.creep, float(np.clip(cfg.heading_gain * error, -cfg.max_steer, cfg.max_steer)))
            if frame is not None:
                self.log("localize_creep", **self.estimate)
                if self.estimate["localized"]:
                    return True
            if self.shadow and robot.now() > deadline + 60:
                break
            robot.sleep(cfg.tick_s)
        self.stop()
        return False

    def hold_heading(self, frame: Frame) -> None:
        """Steering from the newest frame vs the map keyframe at its position (every heading_every_s)."""
        cfg, now = self.cfg, self.robot.now()
        if now - self.last_heading_t < cfg.heading_every_s or not self.estimate["localized"]:
            return
        self.last_heading_t = now
        node = self.perception.best_node(self.estimate["s"], frame.desc)
        if node is None:
            self.steer = 0.0
            return
        feats = self.verifier.features(frame.image, frame.mask)
        heading, inliers = self.perception.heading_to(feats, node)
        if inliers < cfg.heading_min_inliers or not np.isfinite(heading):
            self.steer *= 0.5
            return
        # The frame is ~0.8 s old: remove the rotation that already happened since it was captured
        turned_since = self.robot.gyro.yaw - self.yaw_at(frame.received - cfg.frame_lag_s)
        error = heading - turned_since
        self.steer = float(np.clip(cfg.heading_gain * error, -cfg.max_steer, cfg.max_steer))
        self.log("heading", node=node, heading=round(heading, 1), inliers=inliers, steer=round(self.steer, 3))

    def corner(self, turn: dict, fraction: float = 1.0) -> None:
        """Stop and turn a corner (or `fraction` of it, for a goal photographed mid-corner)."""
        robot = self.robot
        target = turn["angle_deg"] * fraction
        self.log("corner_start", turn=turn["id"], target=target, s=self.position_now())
        if self.shadow:
            return
        self.stop()
        after = self._after_turn_node(turn) if fraction >= 1.0 else None

        def measure(frame):
            if after is None or frame is None:
                return None
            heading, inliers = self.perception.heading_to(self.perception.features(frame.image), after)
            return heading if inliers >= self.cfg.heading_min_inliers and np.isfinite(heading) else None

        report = self.turner.turn(target, measure)
        self.log("corner_done", turn=turn["id"], **{k: v for k, v in asdict(report).items() if k != "log"},
                 pulses_log=report.log)
        # Frames during the turn were not used; the rover is now at the corner, facing the next leg
        self.filter.update_position(0.5 * (turn["s_start"] + turn["s_end"]), 2.0)
        self.last_capture = None
        self.last_frame = robot.frame()

    def _after_turn_node(self, turn: dict) -> int | None:
        s_after = turn["s_end"] + 1.5
        near = self.map.nodes_near(s_after, 1.0)
        near = near[self.perception.straight[near]]
        if len(near) == 0:
            return None
        return int(near[np.argmax(self.map.nodes["detail"][near])])

    def uturn(self) -> None:
        self.log("uturn", s=self.position_now())
        if not self.shadow:
            self.stop()
            self.turner.turn(180.0)
        self.filter.reset(start_s=0.0, sigma=3.0)
        self.last_capture = None
        self.last_frame = self.robot.frame()

    def out_of_time(self) -> bool:
        # A replayed drive also ends when the recording does
        return self.robot.now() - self.t_start > self.cfg.max_runtime_s or getattr(self.robot, "finished", False)

    def drive_to(self, target_s: float, goal_feats=None, final: bool = True, done_turns: set | None = None) -> str:
        """Drive until the position reaches target_s - stop lead. Returns 'reached' or a failure."""
        cfg, robot = self.cfg, self.robot
        done_turns = done_turns if done_turns is not None else set()
        not_localized_since = None
        lost_from = None
        retries = 0
        stop_at = target_s - (cfg.arrive_stop_before_m if final else cfg.corner_stop_lead_m)
        self.approach_log: list = []
        while not self.out_of_time():
            frame = self.sense()
            now = robot.now()
            s = self.position_now()
            if frame is not None:
                # Walls ahead are expected in the last metres before a corner, where the rover stops anyway
                upcoming = self.map.next_turn(s - 1.0) if np.isfinite(s) else None
                if upcoming is None or s < upcoming["s_start"] - cfg.corner_slow_m / 2:
                    self.safety.check_frame(frame)
            reason = self.safety.check(now)
            if reason != "ok" and not self.shadow:
                self.stop()
                self.log("safety_stop", reason=reason, s=s, obstacle_m=self.safety.obstacle_m)
                if reason == "obstacle":
                    # Wait for it to move (a person) or give up (it stays): never drive into it
                    if not self.wait_until_clear():
                        return "aborted:blocked"
                    continue
                retries += 1
                if retries > cfg.max_retries:
                    return f"aborted:{reason}"
                waited = robot.now()
                while robot.now() - waited < cfg.retry_wait_s:
                    self.sense()
                    robot.sleep(cfg.tick_s)
                self.safety = SafetyMonitor(self.safety.cfg, self.safety.obstacle_check)
                continue
            if not self.estimate["localized"]:
                not_localized_since = not_localized_since or now
                lost_from = lost_from if lost_from is not None else self.odometer.distance
                if now - not_localized_since > cfg.lost_after_s and self.odometer.distance - lost_from > cfg.lost_abort_m:
                    self.stop()
                    return "lost"
            else:
                not_localized_since, lost_from = None, None
            if frame is not None:
                self.hold_heading(frame)
                if goal_feats is not None and np.isfinite(s) and s >= target_s - cfg.arrive_window_m:
                    m = self.verifier.match(self.verifier.features(frame.image, frame.mask), goal_feats)
                    self.approach_log.append((self.estimate["s"], m.inliers, m.heading_deg()))
                self.log("tick", s=s, frame_s=self.estimate["s"], spread=self.estimate["spread_m"],
                         conf=self.estimate["confidence"], localized=self.estimate["localized"],
                         low_info=frame.low_info, motion=frame.info["motion"], cmd=self.command_now,
                         truth=frame.truth or None)
            turn = None
            if np.isfinite(s):
                turn = self.map.next_turn(s - 1.0, until=target_s)
                if turn is not None and turn["id"] in done_turns:
                    turn = self.map.next_turn(turn["s_start"] + 0.01, until=target_s)
                if turn is not None and s >= turn["s_start"] - cfg.corner_stop_lead_m:
                    self.corner(turn)
                    done_turns.add(turn["id"])
                    continue
                if s >= stop_at:
                    self.stop()
                    return "reached"
            near_corner = turn is not None and s >= turn["s_start"] - cfg.corner_slow_m
            near_goal = np.isfinite(s) and s >= target_s - cfg.arrive_window_m
            if not self.estimate["localized"]:
                speed = cfg.creep
            elif near_corner or near_goal:
                speed = cfg.approach
            else:
                speed = cfg.cruise
            self.command(speed, self.steer if self.estimate["localized"] else 0.0)
            robot.sleep(cfg.tick_s)
        self.stop()
        return "timeout"

    def wait_until_clear(self) -> bool:
        """Stopped for an obstacle: True once 3 new frames in a row show the lane clear."""
        cfg, robot = self.cfg, self.robot
        start, clear, last = robot.now(), 0, None
        while robot.now() - start < cfg.obstacle_wait_s:
            frame = self.sense()
            if frame is not None and frame is not last:
                last = frame
                result = self.safety.obstacle_check(frame.image)
                clear = 0 if result.blocked else clear + 1
                if clear >= 3:
                    self.safety.obstacle_hits.clear()
                    self.log("obstacle_cleared", waited=round(robot.now() - start, 1))
                    return True
            robot.sleep(cfg.tick_s)
        self.log("obstacle_timeout", waited=cfg.obstacle_wait_s)
        return False

    def verify_goal(self, goal_feats) -> tuple[int, float]:
        """Best inliers and heading over a few fresh frames while standing still."""
        robot = self.robot
        best = (0, float("nan"))
        seen, deadline = 0, robot.now() + 4.0
        last = None
        while seen < 3 and robot.now() < deadline:
            frame = robot.frame()
            if frame is not None and frame is not last:
                last = frame
                m = self.verifier.match(self.perception.features(frame.image), goal_feats)
                seen += 1
                if m.inliers > best[0]:
                    best = (m.inliers, m.heading_deg())
            robot.sleep(0.1)
        return best

    def arrive(self, goal: GoalResult, goal_feats) -> tuple[str, int, float]:
        """Stopped near the goal: creep forward while the match improves, then face the goal."""
        cfg, robot = self.cfg, self.robot
        if not self.shadow:
            self.turner.settle(robot.now())
        inliers, heading = self.verify_goal(goal_feats)
        self.log("arrive_check", inliers=inliers, heading=heading, s=self.position_now())
        crept = 0.0
        while not self.shadow and crept < cfg.creep_max_m:
            # The approach log tells whether the best match is still ahead
            ahead = [r for r in self.approach_log if r[1] > inliers * 1.2]
            if inliers >= 3 * cfg.arrive_min_inliers and not ahead:
                break
            start = self.odometer.distance
            while self.odometer.distance - start < cfg.creep_step_m:
                self.sense()
                self.command(cfg.creep, 0.0)
                robot.sleep(cfg.tick_s)
            self.stop()
            crept += cfg.creep_step_m
            self.turner.settle(robot.now())
            new_inliers, new_heading = self.verify_goal(goal_feats)
            self.log("arrive_creep", crept=crept, inliers=new_inliers, heading=new_heading)
            if new_inliers < inliers * 0.8:
                break  # passed the best spot; still well within the 3 m tolerance
            inliers, heading = max((inliers, heading), (new_inliers, new_heading))
        # Face the goal: a goal photographed facing away from the route direction needs a larger turn
        for _ in range(2):
            if self.shadow or not np.isfinite(heading) or abs(heading) <= cfg.facing_tol_deg:
                break
            self.turner.turn(heading)
            inliers, heading = self.verify_goal(goal_feats)
            self.log("arrive_face", inliers=inliers, heading=heading)
        ok = inliers >= cfg.arrive_min_inliers and np.isfinite(heading) and abs(heading) <= cfg.facing_tol_deg
        return ("arrived" if ok else "not_verified"), inliers, heading

    def goal_turn(self, goal: GoalResult) -> tuple[dict | None, float]:
        """If the goal photo was taken part-way through a corner, that corner and how much of it."""
        node = self.map.nodes[goal.node]
        if node["turn"] < 0 or not np.isfinite(node["turn_progress"]):
            return None, 0.0
        turn = next((t for t in self.map.turns if t["id"] == int(node["turn"])), None)
        return turn, float(np.clip(node["turn_progress"], 0.0, 1.0))

    # --- main ---------------------------------------------------------------------------------
    def run(self, goal_image: np.ndarray) -> NavResult:
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(self.log_dir / "goal.jpg"), goal_image)
            self.log_file = open(self.log_dir / "log.jsonl", "w", encoding="utf-8")
        self.t_start = self.robot.now()
        try:
            return self._run(goal_image)
        finally:
            self.stop()
            if self.log_file is not None:
                self.log_file.close()

    def _run(self, goal_image: np.ndarray) -> NavResult:
        cfg, robot = self.cfg, self.robot
        goal = self.find_goal(goal_image)
        result = NavResult("goal_not_found", goal.to_dict(), log_dir=str(self.log_dir or ""))
        if goal.status == "not_found":
            return result
        goal_feats = self.perception.features(goal_image)
        if not self.localize():
            result.status = "lost"
            return result
        # Candidate goal positions in the order they will be reached
        candidates = [goal.s]
        if goal.status == "ambiguous":
            extra = [c["s"] for c in goal.candidates if abs(c["s"] - goal.s) > 3.0 and c.get("inliers", 0) >= 15]
            candidates += extra
        s_now = self.position_now()
        candidates.sort(key=lambda g: (g - s_now) % self.map.length if np.isfinite(s_now) else g)
        done_turns: set = set()
        for target in candidates:
            s_now = self.position_now()
            if np.isfinite(s_now) and target < s_now - 2.0:
                # Behind: finish the route, turn around at its end and start again from the start
                status = self.drive_to(self.map.length, None, final=False, done_turns=done_turns)
                self.log("leg_done", status=status, target=self.map.length)
                if status != "reached":
                    result.status = status
                    return result
                self.uturn()
                done_turns = set()
            goal_turn, fraction = self.goal_turn(goal) if target == goal.s else (None, 0.0)
            if goal_turn is not None:
                done_turns.add(goal_turn["id"])  # the corner is turned partially at the goal
            status = self.drive_to(target, goal_feats, final=True, done_turns=done_turns)
            self.log("leg_done", status=status, target=target, s=self.position_now(),
                     truth=self.last_frame.truth if self.last_frame is not None else None)
            if status != "reached":
                result.status = status
                return result
            result.stop_truth = self.last_frame.truth if self.last_frame is not None else None
            if goal_turn is not None:
                self.corner(goal_turn, fraction)
            status, inliers, heading = self.arrive(goal, goal_feats)
            result.status, result.inliers, result.heading_deg = status, inliers, heading
            result.final_s = self.position_now()
            self.log("arrival", status=status, inliers=inliers, heading=heading, s=result.final_s,
                     truth=self.last_frame.truth if self.last_frame is not None else None)
            if status == "arrived":
                break
        result.seconds = robot.now() - self.t_start
        return result


def _jsonable(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return str(value)
