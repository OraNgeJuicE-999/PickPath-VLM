"""Step 5: evaluate weight choices on a whole split of tables (no RL).

Every arm is scored the same way: it PICKS with the predicted table (pred_gates / pred_scores, the
oracle excepted) and is GRADED on the TRUE table:
    collision_rate   fraction of records whose pick truly collides
    mean_ep          mean true ep of the pick (true gate x true ep; 0 if it truly crashes)
    stop_rate        fraction of records where the pick is STOP
    oracle_agree     fraction where the pick == the oracle's pick
reported on all records, on "multi" = records with >= 2 OPTIONS counting STOP (one driving path vs
STOP is a real choice the weights decide; this is the set SAC trains on), and on "drive2" = records
with >= 2 DRIVING options (the older, narrower set).

Arms:
    fixed(w)        same weights everywhere (NAVSIM [5, 5, 2, 2]; CMA-ES tuned)
    random          uniformly random weights per record in [low, high] (sanity floor)
    oracle          pick with the TRUE table and NAVSIM weights (ceiling, not deployable)
    policy          weights per record from the trained SAC policy (policy_weights)
"""
from __future__ import annotations

import numpy as np

NAVSIM_WEIGHTS = (5.0, 5.0, 2.0, 2.0)


def final_scores(gates: np.ndarray, scores: np.ndarray, weights) -> np.ndarray:
    """(R, N) pdm scores for every record. weights: (4,) shared, or (R, 4) one row per record."""
    w = np.asarray(weights, dtype=float)
    if w.ndim == 1:
        w = np.broadcast_to(w, (scores.shape[0], w.shape[0]))
    if (w <= 0).any():
        raise ValueError("weights must be > 0")
    return gates * np.einsum("rnk,rk->rn", scores, w) / w.sum(axis=1, keepdims=True)


def picks(tables: dict, weights, use_true: bool = False, stop_bias=None) -> np.ndarray:
    """(R,) slot index each record picks (argmax over existing slots; ties -> lowest slot).
    stop_bias (optional, planC 4.7c): scalar or (R,) added to the STOP slot's score before the argmax
    (> 0 = more cautious). None = the plain scorer."""
    pre = "true" if use_true else "pred"
    s = final_scores(tables[f"{pre}_gates"], tables[f"{pre}_scores"], weights)
    if stop_bias is not None:
        b = np.broadcast_to(np.asarray(stop_bias, dtype=float), (s.shape[0],))
        s = s + tables["is_stop"] * b[:, None]
    return np.where(tables["mask"], s, -np.inf).argmax(axis=1)


def _metrics(tables: dict, pick: np.ndarray, oracle_pick: np.ndarray, rows: np.ndarray) -> dict:
    r = rows
    p = pick[r]
    ep = tables["true_gates"][r, p] * tables["true_scores"][r, p, 0]
    return {"n": int(len(r)),
            "collision_rate": float(tables["true_collides"][r, p].mean()) if len(r) else float("nan"),
            "mean_ep": float(ep.mean()) if len(r) else float("nan"),
            "stop_rate": float(tables["is_stop"][r, p].mean()) if len(r) else float("nan"),
            "oracle_agree": float((p == oracle_pick[r]).mean()) if len(r) else float("nan")}


def n_options(tables: dict) -> np.ndarray:
    """(R,) choices the weights decide between: valid driving candidates + STOP (if present)."""
    return tables["n_driving"] + (tables["is_stop"] & tables["mask"]).any(axis=1)


def option_rows(tables: dict, min_options: int = 2) -> np.ndarray:
    """Rows with >= min_options options (STOP counts). The SAC training set (bandit.min_options)."""
    return np.flatnonzero(n_options(tables) >= min_options)


def evaluate_picks(tables: dict, pick: np.ndarray, min_options: int = 2) -> dict:
    """Metrics for given picks: all records, "multi" (>= min_options options, STOP counts) and
    "drive2" (>= 2 driving options)."""
    oracle_pick = picks(tables, NAVSIM_WEIGHTS, use_true=True)
    return {"all": _metrics(tables, pick, oracle_pick, np.arange(len(pick))),
            "multi": _metrics(tables, pick, oracle_pick, option_rows(tables, min_options)),
            "drive2": _metrics(tables, pick, oracle_pick, np.flatnonzero(tables["n_driving"] >= 2))}


def evaluate_weights(tables: dict, weights_per_record, min_options: int = 2, stop_bias=None) -> dict:
    """Weights (4,) or (R, 4) [+ optional STOP bias] -> picks on the PREDICTED table -> metrics on
    the TRUE table."""
    return evaluate_picks(tables, picks(tables, weights_per_record, stop_bias=stop_bias), min_options)


def evaluate_oracle(tables: dict, weights=NAVSIM_WEIGHTS, min_options: int = 2) -> dict:
    """Ceiling: the same scorer, but picking with the TRUE futures (not deployable)."""
    return evaluate_picks(tables, picks(tables, weights, use_true=True), min_options)


def random_weights(n: int, low: float, high: float, seed: int = 0) -> np.ndarray:
    """(n, 4) uniform random weights in [low, high]."""
    return np.random.default_rng(seed).uniform(low, high, size=(n, 4))


def policy_weights(model, tables: dict, low: float, high: float) -> np.ndarray:
    """(R, 4) weights the trained SB3 policy gives every record (deterministic)."""
    obs = tables["obs"]
    if model.observation_space.shape[0] != obs.shape[1]:      # policy trained with bandit.obs_pred_table
        from .tables import with_pred_table
        obs = with_pred_table(tables)["obs"]
    a, _ = model.predict(obs, deterministic=True)
    return low + (np.clip(a, -1.0, 1.0) + 1.0) / 2.0 * (high - low)


def action_layout(bandit_cfg: dict) -> tuple:
    """(learn_weights, use_stop_bias, action_dim) for configs/rl.yaml `bandit` (planC 4.7c).
    bandit.fixed_weights set -> the 4 weights are fixed and not part of the action;
    bandit.stop_bias true -> one extra action: a bias added to STOP's score. Old default: 4 weights."""
    learn_w = not bandit_cfg.get("fixed_weights")
    sb = bool(bandit_cfg.get("stop_bias", False))
    dim = (4 if learn_w else 0) + (1 if sb else 0)
    if dim == 0:
        raise ValueError("fixed_weights without stop_bias leaves nothing to learn")
    return learn_w, sb, dim


def decode_actions(a: np.ndarray, cfg: dict) -> tuple:
    """Actions in [-1, 1] ((A,) or (R, A)) -> (weights (.., 4), stop_bias (..,) or None)."""
    a = np.clip(np.asarray(a, dtype=float), -1.0, 1.0)
    b = cfg["bandit"]
    learn_w, sb, dim = action_layout(b)
    if a.shape[-1] != dim:
        raise ValueError(f"action has {a.shape[-1]} numbers, the config expects {dim}")
    lo, hi = cfg["weight_low"], cfg["weight_high"]
    if learn_w:
        w = lo + (a[..., :4] + 1.0) / 2.0 * (hi - lo)
    else:
        w = np.broadcast_to(np.asarray(b["fixed_weights"], dtype=float), a.shape[:-1] + (4,)).copy()
    bias = None
    if sb:
        blo, bhi = b.get("stop_bias_range", [-0.5, 0.5])
        bias = blo + (a[..., -1] + 1.0) / 2.0 * (bhi - blo)
    return w, bias


def policy_decisions(model, tables: dict, cfg: dict) -> tuple:
    """(weights (R, 4), stop_bias (R,) or None) the trained policy gives every record
    (deterministic). Works for every action layout (action_layout)."""
    obs = tables["obs"]
    if model.observation_space.shape[0] != obs.shape[1]:      # policy trained with bandit.obs_pred_table
        from .tables import with_pred_table
        obs = with_pred_table(tables)["obs"]
    a, _ = model.predict(obs, deterministic=True)
    return decode_actions(a, cfg)


def evaluate_weight_oracle(tables: dict, low: float, high: float, n_samples: int = 500, seed: int = 0,
                           min_options: int = 2, with_stop: bool = False) -> dict:
    """Ceiling for ANY weight policy: per record, the best of n_samples random weight sets chosen
    with hindsight (no true crash first, then max true ep). Still picks on the PREDICTED table, so it
    shows what weights alone can fix; the gap to evaluate_oracle is what weights can never fix.
    with_stop (planC 4.7c): STOP is one more choice (the ceiling of weights + a STOP bias)."""
    R = np.arange(len(tables["mask"]))
    W = random_weights(n_samples, low, high, seed)
    P = np.stack([picks(tables, w) for w in W])                                  # (S, R)
    if with_stop:
        st = tables["is_stop"] & tables["mask"]
        if st.any(axis=1).all():
            P = np.concatenate([P, st.argmax(axis=1)[None]], axis=0)
        else:   # records without STOP keep the weight picks only
            P = np.concatenate([P, np.where(st.any(axis=1), st.argmax(axis=1), P[0])[None]], axis=0)
    crash = tables["true_collides"][R[None], P]
    ep = tables["true_gates"][R[None], P] * tables["true_scores"][R[None], P, 0]
    best = (ep - 10.0 * crash).argmax(axis=0)
    return evaluate_picks(tables, P[best, R], min_options)
