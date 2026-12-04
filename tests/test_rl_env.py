"""Steps 4-5 tests: rl/reward.py, rl/bandit_env.py, rl/baselines.py (hand-made tables + real tables)."""
import os

import numpy as np
import pytest
import yaml

from vlm_jetracer.rl import baselines, reward

M = np.array([True, True, True, False, False, False])


def test_pick_ignores_empty_slots_and_breaks_ties_low():
    assert reward.pick(np.array([0.2, 0.9, 0.5, 0, 0, 0.]), M) == 1
    assert reward.pick(np.array([0.2, 0.9, 0.9, 0, 0, 0.]), M) == 1
    assert reward.pick(np.array([0.1, 0.0, 0.0, 0.7, 0, 0.]), M) == 0


def test_reward_and_cost_use_true_table():
    t = {"true_gates": np.array([[1.0, 0.0]]),
         "true_scores": np.array([[[0.8, 1, 1, 1], [1.0, 0, 0, 1]]]),
         "true_collides": np.array([[False, True]])}
    assert reward.reward_and_cost(t, 0, 0) == pytest.approx((0.8, 0.0))
    assert reward.reward_and_cost(t, 0, 1) == pytest.approx((0.0, 1.0))


def test_lagrangian_rises_falls_and_stays_non_negative():
    lag = reward.Lagrangian(eps=0.02, lam0=1.0, lr=0.5)
    lag.update(0.10)
    assert lag.value() == pytest.approx(1.04)
    lag.update(0.0)
    assert lag.value() == pytest.approx(1.03)
    low = reward.Lagrangian(eps=0.02, lam0=0.005, lr=0.5)
    low.update(0.0)
    assert low.value() == 0


def _toy_tables():
    """Two records, 6 slots. Record 0: 'normal' looks safe (pred) but truly crashes; STOP is safe.
    Record 1: only 'normal' + STOP, both safe."""
    R, N = 2, 6
    t = {"mask": np.zeros((R, N), bool), "is_stop": np.zeros((R, N), bool),
         "n_driving": np.array([2, 1]),
         "pred_gates": np.zeros((R, N)), "true_gates": np.zeros((R, N)),
         "pred_scores": np.zeros((R, N, 4)), "true_scores": np.zeros((R, N, 4)),
         "true_collides": np.zeros((R, N), bool)}
    t["mask"][0, :3] = t["mask"][1, :2] = True
    t["is_stop"][0, 2] = t["is_stop"][1, 1] = True
    # record 0: normal, avoid, stop
    t["pred_gates"][0, :3] = 1
    t["pred_scores"][0, :3] = [[1, 1, 1, 1], [0.6, 1, 1, 1], [0, 1, 1, 1]]
    t["true_gates"][0, :3] = [0, 1, 1]
    t["true_scores"][0, :3] = [[1, 0, 0, 1], [0.6, 1, 1, 1], [0, 1, 1, 1]]
    t["true_collides"][0, 0] = True
    # record 1: normal, stop
    t["pred_gates"][1, :2] = t["true_gates"][1, :2] = 1
    t["pred_scores"][1, :2] = t["true_scores"][1, :2] = [[1, 1, 1, 1], [0, 1, 1, 1]]
    return t


def test_baselines_fixed_vs_oracle_on_toy_tables():
    t = _toy_tables()
    fixed = baselines.evaluate_weights(t, baselines.NAVSIM_WEIGHTS)["all"]
    oracle = baselines.evaluate_oracle(t)["all"]
    assert fixed["collision_rate"] == 0.5 and fixed["mean_ep"] == 0.5     # crashes in record 0
    assert oracle["collision_rate"] == 0.0 and oracle["mean_ep"] == pytest.approx(0.8)
    assert oracle["oracle_agree"] == 1.0


def test_weights_only_ratios_matter():
    t = _toy_tables()
    a = baselines.picks(t, [5, 5, 2, 2])
    b = baselines.picks(t, [50, 50, 20, 20])
    assert (a == b).all()


def test_per_record_weights_match_shared_weights():
    t = _toy_tables()
    w = np.array([5, 5, 2, 2.])
    assert (baselines.picks(t, w) == baselines.picks(t, np.tile(w, (2, 1)))).all()


@pytest.fixture(scope="module")
def train_tables():
    path = "data/v0/tables/train.npz"
    if not os.path.exists(path):
        pytest.skip("run scripts/build_tables.py first")
    from vlm_jetracer.rl import tables
    return tables.load(path)


def test_env_matches_baselines_and_passes_gym_check(train_tables):
    pytest.importorskip("gymnasium")          # installed in the pickpath env, not system python
    from gymnasium.utils.env_checker import check_env
    from vlm_jetracer.rl.bandit_env import WeightBanditEnv
    cfg = yaml.safe_load(open("configs/rl.yaml"))
    env = WeightBanditEnv(train_tables, cfg, train=True, seed=0)
    w = np.array(baselines.NAVSIM_WEIGHTS)
    a = (2 * (w - cfg["weight_low"]) / (cfg["weight_high"] - cfg["weight_low"]) - 1).astype(np.float32)
    costs, eps = [], []
    for r in env.rows:
        env.r = int(r)
        _, _, term, trunc, info = env.step(a)
        assert term and not trunc
        costs.append(info["cost"])
        eps.append(info["reward_raw"])
    m = baselines.evaluate_weights(train_tables, w)["multi"]
    assert np.mean(costs) == pytest.approx(m["collision_rate"])
    assert np.mean(eps) == pytest.approx(m["mean_ep"])
    check_env(env, skip_render_check=True)


def test_weight_oracle_between_fixed_and_true_oracle(train_tables):
    fixed = baselines.evaluate_weights(train_tables, baselines.NAVSIM_WEIGHTS)["multi"]
    wo = baselines.evaluate_weight_oracle(train_tables, 0.1, 5.0, n_samples=100)["multi"]
    tr = baselines.evaluate_oracle(train_tables)["multi"]
    assert tr["collision_rate"] <= wo["collision_rate"] <= fixed["collision_rate"]
