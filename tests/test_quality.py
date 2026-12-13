import numpy as np

from rovernav.data.quality import LOW_DETAIL, LiveFrameCheck, detail_score, flatline_mask, grey_small


def test_detail_separates_plain_wall_from_texture():
    flat = np.full((576, 1024, 3), 200, np.uint8)
    textured = np.random.default_rng(0).integers(0, 255, (576, 1024, 3), dtype=np.uint8)
    assert detail_score(grey_small(flat)) < LOW_DETAIL < detail_score(grey_small(textured))


def test_live_check_flags_repeats_and_motion():
    check = LiveFrameCheck()
    a = np.random.default_rng(1).integers(0, 255, (144, 256, 3), dtype=np.uint8)
    b = np.roll(a, 20, axis=1)
    first = check(b"a", a)
    assert not first["repeat"]
    again = check(b"a", a)
    assert again["repeat"] and again["repeats_in_a_row"] == 1 and again["motion"] == 0
    moved = check(b"b", b)
    assert not moved["repeat"] and moved["motion"] > 10


def test_flatline_mask_marks_stuck_values_only():
    t = np.arange(0, 10, 0.1)
    values = np.sin(t)[:, None].repeat(2, axis=1)
    values[30:60] = 0.5  # stuck for 3 s
    mask = flatline_mask(t, values, min_s=2.0)
    assert mask[35:55].all() and not mask[:25].any() and not mask[65:].any()
