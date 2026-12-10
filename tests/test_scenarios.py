"""Medium / hard tier scene generation (sim/scenarios.py, collect.scenario_jobs) and the guarantee that
the old level scenes (data/v0, v1, isaac_v0) are unchanged.

Run from the repo root:  PYTHONPATH=. python3 -m pytest tests/test_scenarios.py -v
"""
import json
import random

import numpy as np
import pytest

from vlm_jetracer.data import collect
from vlm_jetracer.sim.kinematic_sim import KinematicSim
from vlm_jetracer.sim.scenarios import CATEGORIES, sample_category_scene
from vlm_jetracer.sim.scene_generator import build_grid, sample_scene, scene_hash
from tests.test_hybrid_st_astar import PARAMS


# (level, seed, scene hash) as collected into data/isaac_v0 (logs/isaac_collect_*.log, first draw solvable)
ISAAC_V0_SCENES = [(0, 300000, "9787fe9efa6e"), (1, 300001, "ef51d52b4c77"), (2, 300003, "262aaa66b16f"),
                   (3, 300007, "d219001f839d"), (0, 301000, "4f6495768511"), (3, 331400, "29b55167c7e2"),
                   (1, 311050, "fb1c823722ab")]


@pytest.mark.parametrize("level,seed,h", ISAAC_V0_SCENES)
def test_level_scenes_are_bit_identical_to_isaac_v0(level, seed, h):
    assert scene_hash(sample_scene(level, np.random.default_rng(seed))) == h


@pytest.mark.parametrize("cat", CATEGORIES)
def test_category_scenes_are_valid_and_reproducible(cat):
    for seed in range(5):
        a = sample_category_scene(cat, np.random.default_rng(seed), 1.0)
        b = sample_category_scene(cat, np.random.default_rng(seed), 1.0)
        assert a == b and scene_hash(a) == scene_hash(b)
        json.dumps(a)
        assert a["category"] == cat and a["level"] == 4 and a["road_lo"] < a["road_hi"]
        for act in a["actors"]:
            assert 0.0 <= act["x0"] <= a["W"] and act["kind"] == "pedestrian"
            assert act["segments"][-1]["until"] is None
            ts = [s["until"] for s in act["segments"][:-1]]
            assert ts == sorted(ts) and all(t >= 0 for t in ts)
        build_grid(a)
        sim = KinematicSim(PARAMS, episode_s=5.0)
        sim.reset(a, seed)
        sim.observe()
    m = sample_category_scene(cat, np.random.default_rng(1), 0.5)
    assert m["intensity"] == 0.5


def test_unknown_category_raises():
    with pytest.raises(ValueError):
        sample_category_scene("nope", np.random.default_rng(0))


def test_scenario_jobs_scale_shuffle_and_seed():
    cfg = {"levels": {2: 10, 3: 10}, "scenarios": {c: 8 for c in CATEGORIES}}
    jobs = collect.scenario_jobs(cfg, None, 410000)
    assert len(jobs) == 20 + 80 and [j[0] for j in jobs] == list(range(410000, 410100))
    assert jobs == collect.scenario_jobs(cfg, None, 410000)
    assert len({w for _, k, w in jobs[:40] if k == "category"}) >= 8          # any prefix has the mix
    small = collect.scenario_jobs(cfg, 50, 410000)
    assert 45 <= len(small) <= 55 and sum(k == "level" for _, k, _ in small) == 10
