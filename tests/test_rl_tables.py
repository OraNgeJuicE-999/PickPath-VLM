"""Step 3 tests: rl/features.py (observation vector) and rl/tables.py (precomputed tables)."""
import math
import os

import numpy as np
import pytest

from vlm_jetracer.common.types import ActorObservation, EgoState, Footprint, Goal, OccupancyGrid
from vlm_jetracer.rl import features, tables

CFG_B = {"bandit": {"k_actors": 4, "n_rays": 36, "ray_max_m": 3.0, "actor_max_m": 10.0}}


def _grid(wall_x=None, size=10.0, res=0.05):
    n = int(round(size / res))
    data = np.zeros((n, n), dtype=bool)
    if wall_x is not None:
        data[:, int(wall_x / res)] = True
    return OccupancyGrid(data=data, resolution=res, origin_x=0.0, origin_y=0.0)


def test_goal_features_relative_to_heading():
    g = features.goal_features(EgoState(1, 1, math.pi / 2), Goal(1, 4))
    assert g[0] == pytest.approx(3.0) and g[1] == pytest.approx(0.0)       # straight ahead
    g = features.goal_features(EgoState(1, 1, 0.0), Goal(1, 4))
    assert g[1] == pytest.approx(math.pi / 2)                               # to the left


def test_rays_open_space_saturate_and_wall_is_found():
    ego = EgoState(5.0, 5.0, 0.0)
    r = features.ray_features(ego, _grid(), 36, 3.0)
    assert np.allclose(r, 3.0)
    r = features.ray_features(ego, _grid(wall_x=6.0), 36, 3.0)
    assert r[0] == pytest.approx(1.0, abs=0.06)          # ray 0 = straight ahead, wall 1 m away
    assert r[18] == pytest.approx(3.0)                   # behind: open
    r = features.ray_features(EgoState(5.0, 5.0, math.pi), _grid(wall_x=6.0), 36, 3.0)
    assert r[18] == pytest.approx(1.0, abs=0.06)         # turned around: the wall is now behind


def test_rays_off_map_counts_as_wall():
    r = features.ray_features(EgoState(0.5, 5.0, 0.0), _grid(), 36, 3.0)
    assert r[18] == pytest.approx(0.5, abs=0.06)


def test_actor_features_sorted_padded_and_velocity():
    ego = EgoState(0.0, 0.0, 0.0)
    walker = ActorObservation("w", Footprint(radius=0.25), [(0.0, 2.0, 1.0, 0.0), (0.1, 2.0, 1.1, 0.0)])
    still = ActorObservation("s", Footprint(radius=0.25), [(0.1, 1.0, 0.0, 0.0)])
    f = features.actor_features(ego, [walker, still], 4, 10.0).reshape(4, 4)
    assert f[0, 0] == pytest.approx(1.0) and f[0, 2] == 0.0               # nearest first, still
    assert f[1, 2] == pytest.approx(1.0) and f[1, 3] == pytest.approx(math.pi / 2)   # walking +y
    assert np.allclose(f[2:], [10.0, 0.0, 0.0, 0.0])                       # padding


def test_actor_distance_capped():
    far = ActorObservation("f", Footprint(radius=0.25), [(0.0, 50.0, 0.0, 0.0)])
    f = features.actor_features(EgoState(0, 0, 0), [far], 4, 10.0)
    assert f[0] == 10.0


@pytest.fixture(scope="module")
def small_tables():
    if not os.path.exists("data/v0/splits/train.txt"):
        pytest.skip("data/v0 not collected")
    from scripts.build_tables import load_cfg
    return tables.build_split("data/v0", "train", load_cfg("configs/rl.yaml"), limit=60)


def test_tables_shapes_and_masks(small_tables):
    a = small_tables
    R = len(a["record_ids"])
    assert a["obs"].shape == (R, features.OBS_DIM) and np.isfinite(a["obs"]).all()
    assert a["pred_scores"].shape == (R, tables.N_MAX, 4)
    assert (a["mask"].sum(1) >= 1).all()
    assert (a["is_stop"] & a["mask"]).sum(1).max() <= 1                    # at most one STOP
    for k in ("pred_gates", "true_gates"):
        assert (a[k][~a["mask"]] == 0).all()                               # empty slots stay 0
    assert ((a["pred_scores"] >= 0) & (a["pred_scores"] <= 1)).all()
    assert (a["obs"][:, -1] == a["n_driving"]).all()


def test_tables_true_collision_means_true_gate_zero(small_tables):
    a = small_tables
    assert (a["true_gates"][a["true_collides"]] == 0).all()


def test_tables_pred_equals_true_without_actors(small_tables):
    a = small_tables
    no_actors = a["obs"][:, 2] == 10.0                                     # nearest actor slot is padding
    assert no_actors.any()
    assert np.allclose(a["pred_scores"][no_actors], a["true_scores"][no_actors])
    assert np.allclose(a["pred_gates"][no_actors], a["true_gates"][no_actors])


def test_save_load_roundtrip(small_tables, tmp_path):
    p = tmp_path / "t.npz"
    tables.save(str(p), small_tables)
    b = tables.load(str(p))
    assert set(b) == set(small_tables)
    assert (b["record_ids"] == small_tables["record_ids"]).all()


def test_with_pred_table_appends_predicted_table():
    R, N, K = 2, tables.N_MAX, tables.NW
    t = {"obs": np.zeros((R, features.OBS_DIM), np.float32),
         "pred_gates": np.ones((R, N)), "pred_scores": np.full((R, N, K), 0.5),
         "mask": np.ones((R, N), bool)}
    a = tables.with_pred_table(t)
    assert a["obs"].shape == (R, tables.OBS_DIM_PRED) and a["obs"].dtype == np.float32
    assert (a["obs"][:, :features.OBS_DIM] == 0).all()                   # base obs kept in front
    assert np.allclose(a["obs"][0, features.OBS_DIM:features.OBS_DIM + N], 1.0)
    assert t["obs"].shape == (R, features.OBS_DIM)                       # input not modified
