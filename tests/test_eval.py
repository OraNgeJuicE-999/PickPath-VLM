"""Specs for evaluation: metrics (pure counting) and the offline_eval loop (dummy labels).

Run from the repo root:  PYTHONPATH=. python3 -m pytest tests/test_eval.py -v
"""
import random

import pytest
import yaml

from tests.test_hybrid_st_astar import PARAMS, make_planner
from vlm_jetracer.common.types import Decision, ExpertLabel
from vlm_jetracer.data import collect, label, split
from vlm_jetracer.eval.metrics import closed_loop_metrics, format_offline, offline_metrics
from vlm_jetracer.eval.offline_eval import PlannerSelector, StopSelector, evaluate
from vlm_jetracer.sim.scene_generator import sample_scene

import numpy as np


def D(uid, latency=0.1):
    return Decision(uid, parsed_ok=uid is not None, latency_s=latency)


def L(best, acceptable=None, hard=False, collides=None):
    return ExpertLabel(best, acceptable or [best], collides=collides or {}, is_hard=hard)


# --------------------------------------------------------------------------- metrics

def test_exact_vs_acceptable_and_hard_easy_split():
    decs = [D("a"), D("b"), D("c"), D("a")]
    labs = [L("a", hard=True), L("a", ["a", "b"], hard=True), L("a"), L("a")]
    m = offline_metrics(decs, labs)
    assert m["all"]["n"] == 4 and m["hard"]["n"] == 2 and m["easy"]["n"] == 2
    assert m["all"]["exact"] == 0.5                  # a, a right; b, c wrong
    assert m["all"]["acceptable"] == 0.75            # b is a near-tie for record 2
    assert m["hard"]["acceptable"] == 1.0 and m["easy"]["acceptable"] == 0.5


def test_invalid_output_falls_back_to_stop():
    decs = [D(None), D(None)]
    labs = [L("stop"), L("a")]
    m = offline_metrics(decs, labs, ["stop", "stop"])["all"]
    assert m["invalid"] == 1.0 and m["exact"] == 0.0
    assert m["effective_exact"] == 0.5               # the fallback STOP happened to be right once
    assert m["stop_rate"] == 1.0


def test_collision_pick_uses_the_true_future():
    decs = [D("a"), D("b")]
    labs = [L("b", collides={"a": True, "b": False}), L("b", collides={"a": True, "b": False})]
    assert offline_metrics(decs, labs)["all"]["collision_pick"] == 0.5


def test_latency_and_empty_parts():
    m = offline_metrics([D("a", 0.1), D("a", 0.3)], [L("a"), L("a")])
    assert m["all"]["latency_mean_s"] == pytest.approx(0.2)
    assert m["hard"] == {"n": 0}                     # no hard records -> just n
    assert "all" in format_offline(m)                # table prints with empty columns
    with pytest.raises(ValueError):
        offline_metrics([D("a")], [])


def test_closed_loop_metrics():
    eps = [{"outcome": "goal", "path_length_m": 6.0, "ref_length_m": 5.0, "min_clearance_m": 0.2},
           {"outcome": "collision", "path_length_m": 2.0, "ref_length_m": 5.0},
           {"outcome": "timeout", "path_length_m": 1.0, "ref_length_m": 5.0, "selector_timeouts": 3}]
    m = closed_loop_metrics(eps)
    assert m["goal_rate"] == pytest.approx(1 / 3) and m["collision_rate"] == pytest.approx(1 / 3)
    assert m["path_ratio_mean"] == pytest.approx(1.2)  # successful runs only
    assert m["selector_timeouts_total"] == 3


# --------------------------------------------------------------------------- offline_eval loop

@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    """A tiny collected + dummy-labelled + split dataset."""
    out = str(tmp_path_factory.mktemp("evaldata"))
    with open("configs/planner.yaml") as f:
        pred = yaml.safe_load(f)["prediction"]
    with open("configs/data.yaml") as f:
        cfg = dict(yaml.safe_load(f)["collect"], policy="planner", record_prob_easy=1.0)
    planner = make_planner()
    for seed in (4, 5, 6):
        collect.collect_scene(sample_scene(0, np.random.default_rng(seed)), seed, planner, PARAMS,
                              pred, cfg, out, random.Random(seed))
    label.label_all(out, lambda c, f, g, goal, ctx: ExpertLabel(c[0].uid, [c[0].uid], is_hard=len(c) > 2))
    split.make_splits(out, {"train": 1.0}, "t")
    return out


def test_planner_selector_matches_a_planner_expert(dataset):
    """Dummy expert = 'first candidate' = what E0 picks -> 100 %."""
    rows, m = evaluate(PlannerSelector(), dataset, "train", progress=False)
    assert len(rows) == m["all"]["n"] > 0
    assert m["all"]["exact"] == 1.0 and m["all"]["invalid"] == 0.0


def test_stop_selector_scores_zero_and_rows_are_saved(dataset):
    rows, m = evaluate(StopSelector(), dataset, "train", progress=False)
    assert m["all"]["exact"] == 0.0 and m["all"]["stop_rate"] == 1.0
    assert all(r["decision"]["chosen_uid"] == "stop" for r in rows)


def test_crashing_or_unknown_uid_selector_counts_as_invalid(dataset):
    class Crash:
        def select(self, obs, cands):
            raise RuntimeError("boom")

    class Unknown:
        def select(self, obs, cands):
            return Decision("Z", parsed_ok=True)

    for sel in (Crash(), Unknown()):
        _, m = evaluate(sel, dataset, "train", progress=False)
        assert m["all"]["invalid"] == 1.0 and m["all"]["effective_exact"] == 0.0


def test_selector_sees_no_privileged_data(dataset):
    """The Observation handed to selectors holds only past actor poses."""
    seen = []

    class Spy:
        def select(self, obs, cands):
            seen.append(obs)
            return Decision(cands[0].uid, parsed_ok=True)

    evaluate(Spy(), dataset, "train", progress=False)
    for obs in seen:
        assert not hasattr(obs, "gt_actor_futures")
        assert all(p[0] <= obs.t + 1e-6 for a in obs.actors for p in a.history)
