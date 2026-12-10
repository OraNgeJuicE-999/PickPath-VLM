"""planC 4.7d: rl/weight_provider.py. The closed-loop selector must make the SAME pick as the offline
rl/baselines code for the same policy, when it is given a stored v1 record (observation + candidates)."""
import json
import os

import numpy as np
import pytest
import yaml

from vlm_jetracer.common.types import CandidateKind
from vlm_jetracer.rl import baselines, tables, weight_provider as wp

DATASET = "data/v1"
VAL = os.path.join(DATASET, "tables", "val.npz")
RUN5 = "runs/sac_c1_v1_sb_n64_pred_li25/best.zip"
RUN1 = "runs/sac_c1_v1_n64_pred_lr5/best.zip"
GATE = "results/rl/closed_loop/stop_gate/stop_gate_navsim.pt"
CMA = "results/rl/v1/fixed_weights.json"


def test_closed_loop_params_override_keeps_other_fields():
    p = wp.closed_loop_params("configs/vehicle.yaml", 0.15)
    q = wp.closed_loop_params("configs/vehicle.yaml", None)
    assert p.rear_axle_to_center_m == 0.15
    assert p.wheelbase_m == q.wheelbase_m and p.length_m == q.length_m


def test_scores_and_argmax_match_baselines_on_toy_row():
    tab = {"mask": np.array([1, 1, 1, 0, 0, 0], bool), "is_stop": np.array([0, 0, 1, 0, 0, 0], bool),
           "pred_gates": np.array([1.0, 1.0, 1.0, 0, 0, 0]),
           "pred_scores": np.array([[1, 0, 1, 1], [0.6, 1, 1, 1], [0, 1, 1, 1]] + [[0] * 4] * 3, float)}
    t = {k: v[None] for k, v in tab.items()}
    for w, b in [((5, 5, 2, 2), None), ((5, 5, 2, 2), 0.4), ((1, 5, 5, 0.3), -0.2)]:
        assert wp.argmax_slot(wp.scores_of(tab, w, b), tab["mask"]) == baselines.picks(t, w, stop_bias=b)[0]


@pytest.fixture(scope="module")
def stored():
    """~40 val multi records (+ the first records where run 5 STOPs), their table rows, grids."""
    pytest.importorskip("stable_baselines3")
    for p in (VAL, RUN5, RUN1, os.path.join(DATASET, "records.jsonl")):
        if not os.path.exists(p):
            pytest.skip(f"{p} missing")
    from vlm_jetracer.data.records import load_grid, read_jsonl
    t = tables.load(VAL)
    multi = set(baselines.option_rows(t).tolist())
    pol5 = wp.PolicyWeights(RUN5)
    w5, b5 = baselines.policy_decisions(pol5.model, t, pol5.cfg)
    p5 = baselines.picks(t, w5, stop_bias=b5)
    stop5 = {int(r) for r in np.flatnonzero(t["is_stop"][np.arange(len(p5)), p5]) if r in multi}
    row_of = {rid: i for i, rid in enumerate(t["record_ids"])}
    want_multi, want_stop, got = 30, 10, {}
    n_m = n_s = 0
    for rec in read_jsonl(os.path.join(DATASET, "records.jsonl")):
        r = row_of.get(rec["record_id"])
        if r is None or r not in multi:
            continue
        if r in stop5 and n_s < want_stop:
            got[r], n_s = rec, n_s + 1
        elif r not in stop5 and n_m < want_multi:
            got[r], n_m = rec, n_m + 1
        if n_m >= want_multi and n_s >= want_stop:
            break
    grids = {}
    for rec in got.values():
        if rec["scene_hash"] not in grids:
            grids[rec["scene_hash"]] = load_grid(DATASET, rec["scene_hash"])
    return t, got, grids


def _selector(provider):
    with open("configs/rl.yaml") as f:
        cfg = yaml.safe_load(f)
    with open("configs/planner.yaml") as f:
        pred = yaml.safe_load(f)["prediction"]
    return wp.AdaptiveGeometricSelector(provider, cfg, pred, wp.closed_loop_params(rear_axle_to_center_m=0.15))


def _live_picks(sel, got, grids):
    from vlm_jetracer.data.records import record_candidates, record_observation
    out, tabs = {}, {}
    for r, rec in got.items():
        obs = record_observation(rec, "", grids[rec["scene_hash"]])
        cands = record_candidates(rec)
        i, _, tab = sel.pick_index(obs, cands)
        d = sel.select(obs, cands)
        assert d.chosen_uid == cands[i].uid or not cands[i].valid
        out[r], tabs[r] = i, tab
    return out, tabs


def test_live_table_and_obs_equal_stored(stored):
    t, got, grids = stored
    pol = wp.PolicyWeights(RUN5)
    _, tabs = _live_picks(_selector(wp.FixedWeights(baselines.NAVSIM_WEIGHTS)), got, grids)
    tp = tables.with_pred_table(t)
    from vlm_jetracer.data.records import record_candidates, record_observation
    for r, tab in tabs.items():
        for k in ("mask", "is_stop", "pred_gates", "pred_scores"):
            np.testing.assert_allclose(tab[k], t[k][r], atol=1e-9, err_msg=k)
        rec = got[r]
        x = pol.observation(record_observation(rec, "", grids[rec["scene_hash"]]), record_candidates(rec), tab)
        np.testing.assert_allclose(x, tp["obs"][r], atol=1e-5)


@pytest.mark.parametrize("arm", ["navsim", "cma", "run1", "run5", "gate"])
def test_live_pick_equals_offline_pick(stored, arm):
    t, got, grids = stored
    if arm == "navsim":
        prov = wp.FixedWeights(baselines.NAVSIM_WEIGHTS)
        off = baselines.picks(t, baselines.NAVSIM_WEIGHTS)
    elif arm == "cma":
        if not os.path.exists(CMA):
            pytest.skip("no CMA-ES weights")
        w = json.load(open(CMA))["weights"]
        prov, off = wp.FixedWeights(w), baselines.picks(t, w)
    elif arm in ("run1", "run5"):
        prov = wp.PolicyWeights(RUN1 if arm == "run1" else RUN5)
        w, b = baselines.policy_decisions(prov.model, t, prov.cfg)
        off = baselines.picks(t, w, stop_bias=b)
    else:
        if not os.path.exists(GATE):
            pytest.skip("no saved STOP-gate model")
        torch = pytest.importorskip("torch")
        prov = wp.StopGate(GATE, limit="0.05")
        # offline rule of scripts/stop_gate_baseline.py
        tp = tables.with_pred_table(t)
        pk = baselines.picks(t, prov.w)
        R = np.arange(len(pk))
        X = np.concatenate([tp["obs"], t["pred_gates"][R, pk][:, None], t["pred_scores"][R, pk]], 1).astype(np.float32)
        with torch.no_grad():
            risk = torch.sigmoid(prov.net(torch.tensor((X - prov.mu) / prov.sd)).squeeze(1)).numpy()
        off = pk.copy()
        go = (risk > prov.threshold) & (t["is_stop"] & t["mask"]).any(1)
        off[go] = (t["is_stop"] & t["mask"]).argmax(1)[go]
    live, _ = _live_picks(_selector(prov), got, grids)
    assert {r: int(off[r]) for r in live} == live
    if arm in ("run5", "gate"):     # the sample contains records where these arms STOP
        assert any(t["is_stop"][r, i] for r, i in live.items())


def test_stop_streak_limit_forces_best_safe_driving_candidate():
    """max_stop_streak=3: three chosen STOPs, then the best valid driving candidate with predicted gate
    > 0; a forced STOP (no such candidate) resets the streak. Default (None) never overrides."""
    from types import SimpleNamespace
    from vlm_jetracer.common.types import Candidate, EgoState, TrajectoryPoint
    pts = [TrajectoryPoint(0, 0, 0, 0, 0, 0, 0)]
    cands = [Candidate(uid="normal", points=pts, kind=CandidateKind.STRAIGHT),
             Candidate(uid="alt", points=pts, kind=CandidateKind.STRAIGHT),
             Candidate(uid="stop", points=pts, kind=CandidateKind.STOP)]
    tab = {"mask": np.array([1, 1, 1, 0, 0, 0], bool), "is_stop": np.array([0, 0, 1, 0, 0, 0], bool),
           "pred_gates": np.array([0.0, 1, 1, 0, 0, 0]), "pred_scores": np.ones((6, 4))}
    obs = SimpleNamespace(t=0.0)

    def run(limit, gates_seq):
        sel = wp.AdaptiveGeometricSelector(wp.FixedWeights((5, 5, 2, 2), stop_bias=0.5), {"subscores": {}}, {},
                                           None, max_stop_streak=limit)
        out = []
        for g in gates_seq:
            tab["pred_gates"] = np.array(g + [0, 0, 0], float)
            sel.pick_index = lambda o, c: (2, {"weights": np.ones(4), "stop_bias": 0.5,
                                               "s": wp.scores_of(tab, np.ones(4), 0.5)}, tab)
            out.append(sel.select(obs, cands).chosen_uid)
        return out

    seq = [[0, 1, 1]] * 9
    assert run(None, seq) == ["stop"] * 9
    assert run(3, seq) == ["stop"] * 3 + ["alt"] + ["stop"] * 3 + ["alt", "stop"]
    # gate 0 on every driving candidate = no safe option -> forced STOP, streak reset
    seq2 = [[0, 1, 1]] * 3 + [[0, 0, 1]] + [[0, 1, 1]] * 4
    assert run(3, seq2) == ["stop"] * 7 + ["alt"]


def test_numpy_export_matches_sb3(tmp_path):
    """export_policy / NumpyActor (used inside Isaac, which has no stable-baselines3) give the same
    actions and picks as the SB3 policy on the val table."""
    pytest.importorskip("stable_baselines3")
    if not (os.path.exists(RUN5) and os.path.exists(VAL)):
        pytest.skip("run 5 / val tables missing")
    out = wp.export_policy(RUN5, str(tmp_path / "run5.npz"))
    a, b = wp.PolicyWeights(RUN5), wp.PolicyWeights(out)
    assert a.cfg == b.cfg and a.obs_dim == b.obs_dim
    t = tables.load(VAL)
    x = tables.with_pred_table(t)["obs"]
    pa, _ = a.model.predict(x, deterministic=True)
    pb, _ = b.model.predict(x)
    assert np.abs(pa - pb).max() < 1e-4
    wa, ba = baselines.decode_actions(pa, a.cfg)
    wb, bb = baselines.decode_actions(pb, b.cfg)
    assert (baselines.picks(t, wa, stop_bias=ba) == baselines.picks(t, wb, stop_bias=bb)).all()


def test_default_selector_is_run5_with_streak_limit():
    """configs/rl.yaml closed_loop = the chosen policy (run 5 + max_stop_streak 3, axle 0.15);
    max_stop_streak=None override gives the plain policy."""
    if not os.path.exists(RUN5):
        pytest.skip("run 5 missing")
    import importlib.util
    if importlib.util.find_spec("stable_baselines3") is None and not os.path.exists(wp.exported_path(RUN5)):
        pytest.skip("no stable-baselines3 and no numpy export")
    sel = wp.default_selector()
    assert sel.max_stop_streak == 3 and sel.sub_cfg["params"].rear_axle_to_center_m == 0.15
    assert sel.provider.cfg["bandit"]["stop_bias"] is True
    assert wp.default_selector(max_stop_streak=None).max_stop_streak is None
