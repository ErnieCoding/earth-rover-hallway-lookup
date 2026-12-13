import numpy as np

from rovernav.localize.route_filter import RouteFilter


def test_localizes_from_uniform_prior_and_tracks(toy_map):
    f = RouteFilter(toy_map, node_mask=toy_map.nodes["run"] == 1)
    view = toy_map.front_f32()[toy_map.nodes["run"] == 0]
    s = toy_map.nodes["s"][toy_map.nodes["run"] == 0]
    for k in range(20, 60):  # drive from 10 m to 30 m, one frame per 0.5 m
        f.predict(0.5)
        f.update(view[k])
    est = f.estimate()
    assert est["localized"]
    assert abs(est["s"] - s[59]) < 1.0


def test_predict_moves_forward_without_wrapping(toy_map):
    f = RouteFilter(toy_map, start_s=58.0, start_sigma_m=0.5)
    f.predict(10.0)
    assert f.p[: len(f.p) // 2].sum() < 1e-3  # mass piles up at the end, never reappears at the start
    assert f.estimate()["s"] > 58.0
