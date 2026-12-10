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


def test_selection_key_prefers_feasible_then_ep_else_lowest_collision():
    k = lambda c, e: reward.selection_key(c, e, eps=0.06)
    assert k(0.05, 0.80) > k(0.07, 0.95)          # feasible beats infeasible, whatever the ep
    assert k(0.05, 0.90) > k(0.04, 0.85)          # among feasible: higher ep
    assert k(0.065, 0.80) > k(0.07, 0.95)         # among infeasible: lower collision
    assert k(0.07, 0.90) > k(0.07, 0.85)          # tie on collision: higher ep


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


# ---- planC 4.7c: STOP bias / fixed-weight action layouts ----

def _cfg_with(**bandit):
    cfg = yaml.safe_load(open("configs/rl.yaml"))
    cfg["bandit"].update(bandit)
    return cfg


def test_stop_bias_flips_pick_to_stop_on_toy_tables():
    t = _toy_tables()
    w = baselines.NAVSIM_WEIGHTS                  # normal 1.0 vs STOP (5 + 2 + 2) / 14 = 0.643
    assert (baselines.picks(t, w, stop_bias=None) == [0, 0]).all()
    assert (baselines.picks(t, w, stop_bias=0.0) == [0, 0]).all()
    assert (baselines.picks(t, w, stop_bias=0.4) == [2, 1]).all()
    assert (baselines.picks(t, w, stop_bias=np.array([0.4, 0.0])) == [2, 0]).all()
    m = baselines.evaluate_weights(t, w, stop_bias=np.array([0.4, 0.0]))["all"]
    assert m["collision_rate"] == 0.0 and m["stop_rate"] == 0.5


def test_action_layout_and_decode():
    assert baselines.action_layout({}) == (True, False, 4)
    assert baselines.action_layout({"stop_bias": True}) == (True, True, 5)
    assert baselines.action_layout({"stop_bias": True, "fixed_weights": [5, 5, 2, 2]}) == (False, True, 1)
    with pytest.raises(ValueError):
        baselines.action_layout({"fixed_weights": [5, 5, 2, 2]})
    cfg = _cfg_with(stop_bias=True, stop_bias_range=[-0.5, 0.5], fixed_weights=None)
    w, b = baselines.decode_actions(np.array([-1, 1, 0, 0, 1.0]), cfg)
    assert w == pytest.approx([0.1, 5.0, 2.55, 2.55]) and b == pytest.approx(0.5)
    cfg = _cfg_with(stop_bias=True, stop_bias_range=[-0.5, 0.5], fixed_weights=[5, 5, 2, 2])
    w, b = baselines.decode_actions(np.array([[0.0], [-1.0]]), cfg)
    assert w.shape == (2, 4) and (w == [5, 5, 2, 2]).all() and b == pytest.approx([0.0, -0.5])
    w, b = baselines.decode_actions(np.zeros(4), _cfg_with(stop_bias=False, fixed_weights=None))
    assert b is None


def test_env_with_stop_bias_matches_baselines():
    pytest.importorskip("gymnasium")
    from gymnasium.utils.env_checker import check_env
    from vlm_jetracer.rl.bandit_env import WeightBanditEnv
    t = _toy_tables()
    t["obs"] = np.zeros((2, 3), np.float32)
    for fixed, a in ((None, np.array([0.96, 0.96, -0.22, -0.22, 0.6], np.float32)),
                     ([5, 5, 2, 2], np.array([0.6], np.float32))):
        cfg = _cfg_with(stop_bias=True, stop_bias_range=[-0.5, 0.5], fixed_weights=fixed)
        env = WeightBanditEnv(t, cfg, train=False, seed=0)
        assert env.action_space.shape == a.shape
        w, b = baselines.decode_actions(a, cfg)
        want = baselines.picks(t, w, stop_bias=b)
        for r in range(2):
            env.r = r
            _, _, _, _, info = env.step(a)
            assert info["pick"] == want[r] and info["stop_bias"] == pytest.approx(0.3, abs=1e-6)
        check_env(env, skip_render_check=True)


def test_weight_stop_oracle_not_worse_than_weight_oracle():
    t = _toy_tables()
    wo = baselines.evaluate_weight_oracle(t, 0.1, 5.0, n_samples=20)["all"]
    ws = baselines.evaluate_weight_oracle(t, 0.1, 5.0, n_samples=20, with_stop=True)["all"]
    assert ws["collision_rate"] <= wo["collision_rate"]
