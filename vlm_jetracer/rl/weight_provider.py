"""Step 7: give the scorer its weights (and STOP bias) at each closed-loop decision (planC 4.7d).

Closed loop needs no change in eval/closed_loop.run_episode: it already calls a selector.
AdaptiveGeometricSelector is that selector. At every decision, from the CURRENT observation only:
    1. predict the actors (predict_all on their observed history, same settings as the tables)
    2. table = subscore_table(candidates, PREDICTED futures, grid, goal)   (exactly rl/tables.py)
    3. provider.decide(obs, candidates, padded table) -> weights (4,), stop_bias or None, force_stop
    4. s = gates * (scores @ w) / sum(w) + is_stop * stop_bias; argmax over existing slots, ties ->
       lowest slot (exactly rl/baselines.picks / rl/reward.pick); force_stop -> the STOP slot
    5. safety net (closed loop only): if the argmax lands on an INVALID driving candidate (all
       scores 0 and STOP also invalid), drive STOP instead (counted in .n_invalid_fallback)

Providers (all .decide(obs, cands, tab) -> dict(weights, stop_bias, force_stop)):
    FixedWeights(w)                 same weights every time (NAVSIM [5, 5, 2, 2], CMA-ES ...)
    PolicyWeights(model_path)       SAC policy; action layout (4 weights | 4 weights + STOP bias |
                                    STOP bias with fixed weights) and the observation (55, or 55 +
                                    predicted table if the run used bandit.obs_pred_table) come from
                                    the run's metrics.json "cfg", exactly as in training
    StopGate(model_path)            supervised "will the fixed-weight pick truly crash?" MLP
                                    (scripts/stop_gate_baseline.py --save_model): STOP if risk > thr
TrueFuturesSelector (privileged, upper bound): same scorer on the TRUE actor futures from the sim.

Vehicle parameters: the policies were trained on tables built with rear_axle_to_center_m 0.15;
closed_loop_params() loads configs/vehicle.yaml and overrides that value (default 0.15).
"""
from __future__ import annotations

import json
import os
import time
from typing import List, Optional

import numpy as np
import yaml

from ..common.types import Candidate, CandidateKind, Decision, Observation
from . import baselines, features
from .tables import N_MAX, NW

TRAINED_REAR_AXLE_TO_CENTER_M = 0.15


def closed_loop_params(path: str = "configs/vehicle.yaml",
                       rear_axle_to_center_m: Optional[float] = TRAINED_REAR_AXLE_TO_CENTER_M):
    """VehicleParams from the yaml, with rear_axle_to_center_m overridden (None = keep the yaml)."""
    import dataclasses
    from ..common.vehicle import VehicleParams
    p = VehicleParams.from_yaml(path)
    if rear_axle_to_center_m is not None:
        p = dataclasses.replace(p, rear_axle_to_center_m=float(rear_axle_to_center_m))
    return p


def run_cfg(model_path: str) -> dict:
    """The rl config a run was trained with: <run>/metrics.json "cfg" (written by
    train_weight_policy.py), for a model at <run>/best.zip or <run>/last.zip."""
    with open(os.path.join(os.path.dirname(os.path.abspath(model_path)), "metrics.json")) as f:
        return json.load(f)["cfg"]


def subscore_cfg(rl_cfg: dict, params) -> dict:
    """configs/rl.yaml subscores + VehicleParams, as scripts/build_tables.load_cfg makes it."""
    return dict(rl_cfg["subscores"], params=params)


def pad_table(table, candidates: List[Candidate]) -> dict:
    """One decision's SubscoreTable padded to N_MAX slots, same layout as one row of rl/tables.py."""
    n = len(candidates)
    if n > N_MAX:
        raise ValueError(f"{n} candidates > N_MAX={N_MAX}")
    mask = np.zeros(N_MAX, bool)
    mask[:n] = True
    is_stop = np.zeros(N_MAX, bool)
    is_stop[:n] = [c.kind == CandidateKind.STOP or c.uid == "stop" for c in candidates]
    gates = np.zeros(N_MAX)
    gates[:n] = table.gates
    scores = np.zeros((N_MAX, NW))
    scores[:n] = table.scores
    return {"mask": mask, "is_stop": is_stop, "pred_gates": gates, "pred_scores": scores}


def pred_table_obs(base_obs: np.ndarray, tab: dict) -> np.ndarray:
    """The obs_pred_table observation: base 55 + pred_gates (N_MAX) + pred_scores (N_MAX*4) + mask
    (N_MAX), exactly rl/tables.with_pred_table for one row."""
    return np.concatenate([base_obs, tab["pred_gates"], tab["pred_scores"].reshape(-1),
                           tab["mask"].astype(float)]).astype(np.float32)


def scores_of(tab: dict, weights, stop_bias=None) -> np.ndarray:
    """(N_MAX,) final scores, exactly rl/baselines.final_scores (+ STOP bias as baselines.picks)."""
    w = np.asarray(weights, dtype=float)
    if (w <= 0).any():
        raise ValueError("weights must be > 0")
    s = tab["pred_gates"] * (tab["pred_scores"] @ w) / w.sum()
    if stop_bias is not None:
        s = s + tab["is_stop"] * float(stop_bias)
    return s


def argmax_slot(s: np.ndarray, mask: np.ndarray) -> int:
    """argmax over existing slots, ties -> lowest slot (rl/reward.pick)."""
    return int(np.argmax(np.where(mask, s, -np.inf)))


# --------------------------------------------------------------------------- providers

class FixedWeights:
    name = "fixed"

    def __init__(self, weights, stop_bias: Optional[float] = None):
        self.w = np.asarray(weights, dtype=float)
        if self.w.shape != (NW,) or (self.w <= 0).any():
            raise ValueError(f"need {NW} positive weights, got {weights}")
        self.stop_bias = stop_bias

    def weights(self, obs=None):
        return self.w

    def decide(self, obs, candidates, tab) -> dict:
        return {"weights": self.w, "stop_bias": self.stop_bias, "force_stop": False}


EXPORT_DIR = "results/rl/closed_loop/policies"


def exported_path(model_path: str) -> str:
    """Where export_policy puts the numpy copy of an SB3 policy: <EXPORT_DIR>/<run>__<file>.npz."""
    run = os.path.basename(os.path.dirname(os.path.abspath(model_path)))
    return os.path.join(EXPORT_DIR, f"{run}__{os.path.splitext(os.path.basename(model_path))[0]}.npz")


def export_policy(model_path: str, out: Optional[str] = None) -> str:
    """Save the deterministic SAC actor (latent_pi Linear/ReLU layers + mu) and the run's cfg as a
    plain .npz, so the policy runs where stable-baselines3 is not installed (Isaac's Python)."""
    from stable_baselines3 import SAC
    m = SAC.load(model_path, device="cpu")
    if m.actor.use_sde:
        raise ValueError("gSDE actors are not supported by the numpy export")
    sd = {k: v.detach().cpu().numpy() for k, v in m.actor.state_dict().items()}
    layers = sorted({int(k.split(".")[1]) for k in sd if k.startswith("latent_pi.")})
    arrays = {f"W{i}": sd[f"latent_pi.{j}.weight"] for i, j in enumerate(layers)}
    arrays.update({f"b{i}": sd[f"latent_pi.{j}.bias"] for i, j in enumerate(layers)})
    arrays.update(mu_W=sd["mu.weight"], mu_b=sd["mu.bias"], n_layers=np.array(len(layers)),
                  cfg_json=np.array(json.dumps(run_cfg(model_path))), source=np.array(os.path.abspath(model_path)))
    out = out or exported_path(model_path)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    np.savez(out, **arrays)
    return out


class NumpyActor:
    """export_policy's .npz with the part of the SB3 SAC interface PolicyWeights uses:
    predict(x, deterministic=True) -> (tanh(mu(ReLU MLP(x))), None), observation_space / action_space .shape.
    (SB3's deterministic action for a Box(-1, 1) space is exactly tanh(mu); the obs is not normalised.)"""

    def __init__(self, path: str):
        from types import SimpleNamespace
        d = np.load(path, allow_pickle=False)
        n = int(d["n_layers"])
        self.layers = [(d[f"W{i}"].astype(np.float32), d[f"b{i}"].astype(np.float32)) for i in range(n)]
        self.mu = (d["mu_W"].astype(np.float32), d["mu_b"].astype(np.float32))
        self.cfg = json.loads(str(d["cfg_json"]))
        self.observation_space = SimpleNamespace(shape=(self.layers[0][0].shape[1],))
        self.action_space = SimpleNamespace(shape=(self.mu[0].shape[0],))

    def predict(self, x, deterministic: bool = True):
        h = np.asarray(x, dtype=np.float32)
        for W, b in self.layers:
            h = np.maximum(h @ W.T + b, 0.0)
        return np.tanh(h @ self.mu[0].T + self.mu[1]), None


class PolicyWeights:
    """A trained SB3 SAC weight policy. cfg defaults to the run's own metrics.json cfg (action layout,
    weight range, obs_pred_table, rays, actor cap), so the observation and the action decoding are the
    ones used in training. model_path: the SB3 .zip, or an export_policy .npz; a .zip whose export
    exists is read from the export when stable-baselines3 is not installed (Isaac)."""
    name = "policy"

    def __init__(self, model_path: str, cfg: Optional[dict] = None, device: str = "cpu"):
        import importlib.util
        if model_path.endswith(".zip") and importlib.util.find_spec("stable_baselines3") is None:
            model_path = exported_path(model_path)
        if model_path.endswith(".npz"):
            self.model = NumpyActor(model_path)
            self.cfg = cfg if cfg is not None else self.model.cfg
        else:
            from stable_baselines3 import SAC
            self.model = SAC.load(model_path, device=device)
            self.cfg = cfg if cfg is not None else run_cfg(model_path)
        self.obs_dim = int(self.model.observation_space.shape[0])
        want = features.OBS_DIM + N_MAX * (NW + 2) if self.cfg["bandit"].get("obs_pred_table") else features.OBS_DIM
        if want != self.obs_dim:
            raise ValueError(f"{model_path}: policy obs {self.obs_dim} != config's {want}")
        _, _, dim = baselines.action_layout(self.cfg["bandit"])
        if dim != int(self.model.action_space.shape[0]):
            raise ValueError(f"{model_path}: policy action {self.model.action_space.shape[0]} != config's {dim}")

    def observation(self, obs: Observation, candidates: List[Candidate], tab: dict) -> np.ndarray:
        base = features.observation_from(obs, candidates, self.cfg)
        return pred_table_obs(base, tab) if self.obs_dim != features.OBS_DIM else base

    def act(self, x: np.ndarray) -> tuple:
        a, _ = self.model.predict(x, deterministic=True)
        w, bias = baselines.decode_actions(a, self.cfg)
        return np.asarray(w, float), (None if bias is None else float(bias))

    def weights(self, obs, candidates=None, tab=None):
        return self.act(self.observation(obs, candidates, tab))[0]

    def decide(self, obs, candidates, tab) -> dict:
        w, bias = self.act(self.observation(obs, candidates, tab))
        return {"weights": w, "stop_bias": bias, "force_stop": False}


class StopGate:
    """scripts/stop_gate_baseline.py classifier: fixed weights pick on the predicted table; the MLP
    (inputs: obs 55 + predicted table 36 + predicted gate / 4 sub-scores of that pick) predicts whether
    the pick truly crashes; STOP if the risk > threshold (chosen on val in that script)."""
    name = "stop_gate"

    def __init__(self, model_path: str, rl_cfg: Optional[dict] = None, limit: Optional[float] = None):
        import torch
        ck = torch.load(model_path, map_location="cpu", weights_only=False)
        self.w = np.asarray(ck["weights"], dtype=float)
        h = int(ck["hidden"])
        self.net = torch.nn.Sequential(torch.nn.Linear(ck["n_in"], h), torch.nn.ReLU(),
                                       torch.nn.Linear(h, h), torch.nn.ReLU(), torch.nn.Linear(h, 1))
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval()
        self.mu, self.sd = np.asarray(ck["mu"], np.float32), np.asarray(ck["sd"], np.float32)
        thr = ck["thresholds"]                                   # {limit (str): threshold}
        key = str(limit) if limit is not None else ck.get("default_limit", sorted(thr)[0])
        self.limit, self.threshold = key, float(thr[key])
        if rl_cfg is None:
            with open("configs/rl.yaml") as f:
                rl_cfg = yaml.safe_load(f)
        self.cfg = rl_cfg
        self._torch = torch

    def risk(self, obs, candidates, tab) -> tuple:
        pk = argmax_slot(scores_of(tab, self.w), tab["mask"])
        x = np.concatenate([pred_table_obs(features.observation_from(obs, candidates, self.cfg), tab),
                            [tab["pred_gates"][pk]], tab["pred_scores"][pk]]).astype(np.float32)
        with self._torch.no_grad():
            z = self.net(self._torch.tensor((x - self.mu) / self.sd)[None]).squeeze()
        return float(self._torch.sigmoid(z)), pk

    def decide(self, obs, candidates, tab) -> dict:
        r, _ = self.risk(obs, candidates, tab)
        return {"weights": self.w, "stop_bias": None, "force_stop": bool(r > self.threshold and tab["is_stop"].any()),
                "risk": r}


# --------------------------------------------------------------------------- selectors

class AdaptiveGeometricSelector:
    """Selector interface used by run_episode: select(obs, candidates) -> Decision.
    cfg = an rl config dict (subscores section used); params = VehicleParams for the sub-scores (use
    closed_loop_params(): rear_axle_to_center_m of the training tables). Keeps a per-decision log in
    .log (pick kind, weights, STOP bias, ...) for the closed-loop analysis; .reset_log() per episode."""

    def __init__(self, provider, cfg: dict, prediction_cfg: dict, params, name: Optional[str] = None,
                 max_stop_streak: Optional[int] = None):
        """max_stop_streak (planC 4.7d anti-freeze fix, None = off = the offline rule): after this many
        consecutive STOP decisions chosen while a valid driving candidate with predicted gate > 0 existed,
        the next decision takes the best-scoring such DRIVING candidate instead (the safety monitor still brakes)."""
        self.provider = provider
        self.max_stop_streak = max_stop_streak
        self._streak = 0
        self.sub_cfg = subscore_cfg(cfg, params)
        self.pred_cfg = prediction_cfg
        self.name = name or getattr(provider, "name", "adaptive")
        self.log: list = []
        self.n_invalid_fallback = 0

    def reset_log(self) -> None:
        self.log = []
        self._streak = 0

    def futures(self, obs: Observation):
        from ..planning.hybrid_st_astar.prediction import predict_all
        p = self.pred_cfg
        return predict_all(obs.actors, p["horizon_s"], p["dt_s"], p["uncertainty_growth_mps"])

    def pick_index(self, obs: Observation, candidates: List[Candidate]) -> tuple:
        """(slot index the offline code would pick, decide() output, padded table)."""
        from ..planning.subscores import subscore_table
        table = subscore_table(candidates, self.futures(obs), obs.grid, obs.goal, self.sub_cfg)
        tab = pad_table(table, candidates)
        d = self.provider.decide(obs, candidates, tab)
        i = argmax_slot(scores_of(tab, d["weights"], d.get("stop_bias")), tab["mask"])
        if d.get("force_stop"):
            i = int(np.flatnonzero(tab["is_stop"])[0])
        d["s"] = scores_of(tab, d["weights"], d.get("stop_bias"))
        return i, d, tab

    def select(self, obs: Observation, candidates: List[Candidate]) -> Decision:
        t0 = time.perf_counter()
        i, d, tab = self.pick_index(obs, candidates)
        c = candidates[i]
        fallback = override = False
        driving = [k for k, cc in enumerate(candidates)                    # valid, not STOP, no predicted hit
                   if cc.valid and not tab["is_stop"][k] and tab["pred_gates"][k] > 0]
        if self.max_stop_streak is not None and tab["is_stop"][i] and driving:
            if self._streak >= self.max_stop_streak:
                i = max(driving, key=lambda k: (d["s"][k], -k))
                c, override = candidates[i], True
                self._streak = 0
            else:
                self._streak += 1
        else:
            self._streak = 0
        if not c.valid and not tab["is_stop"][i]:
            stops = [k for k, cc in enumerate(candidates) if cc.kind == CandidateKind.STOP]
            if stops:
                i, c, fallback = stops[0], candidates[stops[0]], True
                self.n_invalid_fallback += 1
        self.log.append({"t": round(obs.t, 3), "slot": i, "uid": c.uid,
                         "stop": bool(c.kind == CandidateKind.STOP),
                         "n_driving": features.n_driving(candidates),
                         "weights": [round(float(x), 4) for x in d["weights"]],
                         "stop_bias": None if d.get("stop_bias") is None else round(float(d["stop_bias"]), 4),
                         "force_stop": bool(d.get("force_stop", False)),
                         "risk": None if d.get("risk") is None else round(float(d["risk"]), 4),
                         "invalid_fallback": fallback, "streak_override": override})
        return Decision(chosen_uid=c.uid, parsed_ok=True, latency_s=time.perf_counter() - t0, selector=self.name)


class TrueFuturesSelector(AdaptiveGeometricSelector):
    """PRIVILEGED upper bound (the offline "oracle" arm): the same scorer with fixed weights, but on
    the TRUE actor futures read from the simulator. Not deployable."""

    def __init__(self, sim, weights, cfg: dict, prediction_cfg: dict, params, name: str = "expert_true"):
        super().__init__(FixedWeights(weights), cfg, prediction_cfg, params, name)
        self.sim = sim

    def futures(self, obs: Observation):
        _, priv = self.sim.observe()             # same instant as obs (called inside run_episode's decide step)
        return priv["gt_actor_futures"]


class LoggingSelector:
    """Wraps a plain selector (e.g. eval.offline_eval.PlannerSelector) with the same per-decision log."""

    def __init__(self, inner, name: str):
        self.inner, self.name = inner, name
        self.log: list = []
        self.n_invalid_fallback = 0

    def reset_log(self) -> None:
        self.log = []

    def select(self, obs: Observation, candidates: List[Candidate]) -> Decision:
        d = self.inner.select(obs, candidates)
        c = next((c for c in candidates if c.uid == d.chosen_uid), None)
        self.log.append({"t": round(obs.t, 3), "uid": d.chosen_uid,
                         "stop": bool(c is None or c.kind == CandidateKind.STOP),
                         "n_driving": features.n_driving(candidates)})
        return d


def default_selector(rl_cfg: Optional[dict] = None, prediction_cfg: Optional[dict] = None, params=None,
                     **overrides) -> AdaptiveGeometricSelector:
    """The chosen closed-loop weight policy (configs/rl.yaml `closed_loop`; user's choice 2026-12-09:
    run 5 + max_stop_streak 3). overrides: policy=..., max_stop_streak=None (plain policy, old
    behaviour), rear_axle_to_center_m=... . params (VehicleParams) wins over rear_axle_to_center_m."""
    if rl_cfg is None:
        with open("configs/rl.yaml") as f:
            rl_cfg = yaml.safe_load(f)
    if prediction_cfg is None:
        with open("configs/planner.yaml") as f:
            prediction_cfg = yaml.safe_load(f)["prediction"]
    c = dict(rl_cfg.get("closed_loop") or {}, **overrides)
    if params is None:
        params = closed_loop_params("configs/vehicle.yaml", c.get("rear_axle_to_center_m", TRAINED_REAR_AXLE_TO_CENTER_M))
    return AdaptiveGeometricSelector(PolicyWeights(c["policy"]), rl_cfg, prediction_cfg, params,
                                     name="weight_policy", max_stop_streak=c.get("max_stop_streak"))

