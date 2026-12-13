from rovernav.localize.goal import GoalConfig, decide

cfg = GoalConfig()
segment_of = lambda s: int(s >= 30.0)  # one corner at 30 m


def place(s, inliers, similarity=0.6, support=2):
    return {"s": s, "inliers": inliers, "similarity": similarity, "support": support, "nodes": [0]}


def test_clear_winner():
    status, best, _ = decide([place(10, 200), place(45, 40)], cfg, segment_of)
    assert status == "ok" and best["s"] == 10


def test_look_alike_on_other_segment_is_ambiguous():
    status, _, s_range = decide([place(10, 100), place(45, 90)], cfg, segment_of)
    assert status == "ambiguous" and s_range == (10, 45)


def test_look_alike_in_same_corridor_widens_range():
    status, _, s_range = decide([place(10, 100), place(20, 90)], cfg, segment_of)
    assert status == "ok" and s_range == (10, 20)


def test_weak_match_is_not_found_unless_supported():
    assert decide([place(10, 20, support=1)], cfg, segment_of)[0] == "not_found"
    assert decide([place(10, 20, similarity=0.55, support=3)], cfg, segment_of)[0] == "ok"
