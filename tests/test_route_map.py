import numpy as np

from rovernav.mapping.route_map import RouteMap


def test_save_load_roundtrip(toy_map, tmp_path):
    path = tmp_path / "map.h5"
    toy_map.save(path)
    loaded = RouteMap.load(path)
    assert loaded.runs == toy_map.runs and loaded.turns == toy_map.turns
    for name in toy_map.nodes.dtype.names:
        assert np.array_equal(loaded.nodes[name], toy_map.nodes[name], equal_nan=name in ("turn_progress",))
    assert np.allclose(loaded.front_f32(), toy_map.front_f32())
    assert loaded.image(0).shape == (8, 8, 3)


def test_without_run_and_turn_lookup(toy_map):
    sub = toy_map.without_run("a/run_1")
    assert len(sub) == len(toy_map) // 2 and set(sub.nodes["run"]) == {1}
    assert toy_map.next_turn(10.0)["id"] == 0
    assert toy_map.next_turn(10.0, until=20.0) is None
    assert toy_map.turn_at(30.5)["id"] == 0
