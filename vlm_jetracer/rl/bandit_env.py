"""Step 4: offline contextual-bandit environment over precomputed tables (C1). TEMPLATE.

One episode = one decision:
    reset()  -> pick a random record (only those with n_driving >= min_options when training),
                return its observation vector
    step(a)  -> a in [-1, 1]^4 -> weights = low + (a + 1)/2 * (high - low)
                pred final scores = pdm on (pred_gates, pred_scores) with these weights
                i = reward.pick(...); reward, cost = reward.reward_and_cost(tables, r, i)
                return obs, reward - lambda * cost, terminated=True, truncated=False,
                       info={"cost": cost, "reward_raw": reward, "pick": i, "weights": weights}
No planner, no simulator: a step is a dot product + argmax (microseconds).
Use with stable-baselines3 SAC, gamma = 0 (configs/rl.yaml bandit.sac).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from . import baselines, features, reward
from ..planning import subscores


class WeightBanditEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, tables: dict, cfg: dict, train: bool = True, seed: int = 0):
        """TODO:
        self.t = tables; self.low/high from cfg; self.lam = 1.0 (set from outside by the Lagrangian)
        self.rows = indices with n_driving >= cfg['bandit']['min_options'] if train else all rows
        self.observation_space = gym.spaces.Box(-inf, inf, (OBS_DIM,), float32)
        self.action_space = gym.spaces.Box(-1, 1, (4,), float32)
        self.rng = np.random.default_rng(seed)
        """
        super().__init__()
        self.tables = tables
        self.low = cfg["weight_low"]
        self.high = cfg["weight_high"]
        self.lam = 1.0
        if train:
            # only decisions where the weights can change the pick: >= 2 options, STOP counted
            # (1 driving path vs STOP is a real choice too; see docs/planC.md 4.7 test results)
            self.rows = baselines.option_rows(tables, cfg["bandit"]["min_options"])
        else:
            # evaluation: every decision
            self.rows = np.arange(len(tables["n_driving"]))
        # input size from the tables (features.OBS_DIM, or tables.OBS_DIM_PRED with bandit.obs_pred_table)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (tables["obs"].shape[1],), np.float32) # Decides the input size
        self.action_space = gym.spaces.Box(-1, 1, (4,), np.float32) # Decides the output size
        # planC 4.7c (optional): bandit.stop_bias adds a 5th action (a bias on STOP's score);
        # bandit.fixed_weights removes the 4 weights from the action. Default: unchanged (4 weights).
        self.cfg = cfg
        self.learn_w, self.use_stop_bias, dim = baselines.action_layout(cfg["bandit"])
        if dim != 4 or not self.learn_w:
            self.action_space = gym.spaces.Box(-1, 1, (dim,), np.float32)
        self.rng = np.random.default_rng(seed)
        self.r = int(self.rows[0])

    def action_to_weights(self, a: np.ndarray) -> np.ndarray:
        """TODO: low + (clip(a, -1, 1) + 1) / 2 * (high - low)."""
        return self.low + (np.clip(a, -1, 1) + 1) / 2 * (self.high - self.low)

    def reset(self, *, seed=None, options=None):
        """TODO: self.r = rng.choice(self.rows); return self.t['obs'][self.r], {}."""
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.r = int(self.rng.choice(self.rows))
        return self.tables['obs'][self.r].copy(), {}

    def step(self, action):
        """TODO: see module docstring."""
        # Convert the action into weights
        w = self.action_to_weights(np.asarray(action, dtype=float))
        bias = None
        if self.use_stop_bias or not self.learn_w:   # planC 4.7c layouts: weights (learned or fixed) + STOP bias
            w, bias = baselines.decode_actions(action, self.cfg)
        # Recieved the current row #
        r = self.r

        # prediction score are multiplied by the weights and guarded by the gates
        s = self.tables["pred_gates"][r] * (self.tables["pred_scores"][r] @ w) / w.sum()
        if bias is not None:   # caution: STOP's score + the learned bias
            s = s + self.tables["is_stop"][r] * bias

        # Pick the winner (From the score and mask list)
        i = reward.pick(s, self.tables["mask"][r])

        # Look up on the table of the progress (rew = progress/cost = collision indicator)
        rew, cost = reward.reward_and_cost(self.tables, r, i)
        
        # Return the obs back to the gym
        obs = self.tables["obs"][r].copy()

        # rew - lam * cost = grade
        return obs, float(rew - self.lam * cost), True, False, {"cost": cost, "reward_raw": rew, "pick": i, "weights": w, "stop_bias": bias}
