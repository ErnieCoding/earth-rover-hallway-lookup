import numpy as np

from rovernav.vision.cones import Cone, detect_cones, draw_cone, remove_cones


def corridor():
    image = np.full((576, 1024, 3), 190, np.uint8)
    image[300:] = 150  # floor
    return image


def test_drawn_cone_is_detected_and_removed():
    image, mask = draw_cone(corridor(), Cone(1.5, 0.2), np.random.default_rng(0))
    found = detect_cones(image)
    assert ((found > 0) & (mask > 0)).sum() / (mask > 0).sum() > 0.9
    cleaned = remove_cones(image, found)
    assert np.abs(cleaned.astype(int) - corridor().astype(int))[mask > 0].mean() < 30


def test_orange_wall_is_not_a_cone():
    image = corridor()
    image[0:400, 800:1024] = (20, 95, 235)  # a tall orange panel touching the frame edge
    assert not detect_cones(image).any()
