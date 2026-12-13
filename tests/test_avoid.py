from rovernav.nav.avoid import AvoidConfig, Obstacle, plan

cfg = AvoidConfig()


def test_passes_on_the_side_away_from_the_obstacle():
    right_of_line = plan(Obstacle(1.2, 0.0, 0.3), cfg)
    assert right_of_line["side"] == "left" and right_of_line["shift"] < 0
    left_of_line = plan(Obstacle(1.2, -0.3, 0.0), cfg)
    assert left_of_line["side"] == "right" and left_of_line["shift"] > 0


def test_shift_clears_the_rover_and_margin():
    p = plan(Obstacle(1.2, -0.12, 0.12), cfg)
    edge = -0.12 if p["side"] == "left" else 0.12
    assert abs(p["shift"] - edge) >= cfg.rover_half_width_m + cfg.margin_m - 1e-9
    assert cfg.min_angle_deg <= p["angle"] <= cfg.max_angle_deg


def test_closer_obstacle_needs_a_steeper_side_step():
    far = plan(Obstacle(1.8, -0.1, 0.1), cfg)
    near = plan(Obstacle(0.6, -0.1, 0.1), cfg)
    assert near["angle"] > far["angle"]


def test_simulated_rover_steps_around_a_cone():
    from rovernav.experiments.avoid_sim import trial

    result = trial(3)
    assert result["passed"] and result["gap_cone_m"] > 0 and result["gap_wall_m"] > 0
