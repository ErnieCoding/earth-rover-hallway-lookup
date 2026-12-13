import numpy as np
import pytest

from rovernav.nav.sim import SimConfig, SimRobot
from rovernav.nav.turning import TurnController, TurnModel


@pytest.mark.parametrize("seed,target,rate_error", [(1, 83.0, 0.2), (2, -95.0, -0.2), (3, 69.0, 0.0)])
def test_pulse_turn_lands_within_tolerance(seed, target, rate_error):
    rng = np.random.default_rng(seed)
    robot = SimRobot(SimConfig(rate_error=rate_error, command_delay=0.8), seed=seed)
    robot.sleep(2.0)
    goal = robot.yaw + target

    def measure(frame):  # simulated vision: the arrived (late) frame vs the view after the corner
        remaining = goal - frame.truth["yaw"]
        return remaining + rng.normal(0, 1.5) if abs(remaining) < 40 else None

    report = TurnController(robot, TurnModel()).turn(target, measure)
    robot.sleep(2.0)
    assert report.success
    assert abs(robot.yaw - goal) < 10.0


def test_settle_waits_for_still_frames_and_gyro():
    robot = SimRobot(SimConfig(), seed=0)
    robot.sleep(1.0)
    robot.command(0.0, 0.5)
    robot.sleep(1.5)
    robot.command(0.0, 0.0)
    stop_sent = robot.now()
    controller = TurnController(robot)
    controller.settle(stop_sent)
    assert controller.last_settle["video_still"] and controller.last_settle["gyro_done"]
    # The rover really is still by then, and the gyro bias was re-measured near the true -0.9 deg/s
    assert abs(robot.yaw_rate) < 1.0
    assert abs(robot.gyro.bias + 0.9) < 0.5
