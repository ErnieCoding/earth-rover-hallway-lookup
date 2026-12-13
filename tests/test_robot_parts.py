import numpy as np

from rovernav.data.odometry import OdometryModel
from rovernav.nav.odometer import Odometer
from rovernav.nav.robot import GyroIntegrator
from rovernav.nav.safety import SafetyMonitor


def test_gyro_integrates_bursts_and_removes_bias():
    g = GyroIntegrator()
    still = [[0, 0, -0.9, t] for t in np.arange(0, 1, 0.02)]
    g.add(still)
    assert g.estimate_bias(0, 1)
    turning = [[0, 0, 40 - 0.9, t] for t in np.arange(1.02, 3.0, 0.02)]
    g.add(turning)
    assert abs(g.yaw - 40 * 2.0) < 2.0


def test_odometer_follows_delayed_commands():
    model = OdometryModel(command_delay_s=0.5)
    odo = Odometer(model)
    for k in range(40):
        t = k * 0.1
        if k == 0:
            odo.command(t, 0.5)
        odo.update(t)
    expected = 0.5 * model.m_per_s_per_command * (3.9 - 0.5)
    assert abs(odo.distance - expected) < 0.05
    assert odo.at(0.3) == 0.0


def test_safety_flags_frozen_video_and_stall():
    s = SafetyMonitor()
    s.note_frame(0.0, {"repeat": False, "motion": 2.0})
    assert s.check(1.0) == "ok"
    assert s.check(3.5) == "frozen_video"
    s = SafetyMonitor()
    s.note_command(0.0, 0.4)
    for k in range(40):
        t = k * 0.1
        s.note_frame(t, {"repeat": False, "motion": 0.3})  # the view is not changing
    assert s.check(4.0) == "stalled"


def test_obstacle_needs_two_of_three_frames():
    s = SafetyMonitor()
    s.note_frame(0.0, {"repeat": False, "motion": 2.0})
    s.note_obstacle(True, 0.6)
    assert s.check(0.1) == "ok"
    s.note_obstacle(False)
    s.note_obstacle(True, 0.5)
    assert s.check(0.2) == "obstacle"
