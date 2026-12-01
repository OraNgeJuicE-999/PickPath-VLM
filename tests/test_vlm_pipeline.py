"""Specs for the VLM pipeline. Tests of the user's modules (prompts, backbone, dataset) skip
automatically until those functions are implemented, then start checking them.

Run from the repo root:  PYTHONPATH=. python3 -m pytest tests/test_vlm_pipeline.py -v
"""
import json
import random

import pytest

from vlm_jetracer.common.types import (ActorObservation, Candidate, CandidateKind, EgoState,
                                       Footprint, Goal, Observation, TrajectoryPoint)
from vlm_jetracer.vlm.parse_output import extract_reason, parse
from vlm_jetracer.vlm.selector import GeometricSelector, VLMSelector

IDS = ["A", "B", "C", "STOP"]


def _todo(fn, *a, **k):
    """Call a user function; skip the test if it still raises NotImplementedError."""
    try:
        return fn(*a, **k)
    except NotImplementedError:
        pytest.skip(f"{fn.__module__}.{fn.__name__} not implemented yet")


# --------------------------------------------------------------------------- parser

@pytest.mark.parametrize("text, expected", [
    ("B", "B"), ("**b**", "B"), (" STOP. ", "STOP"), ("Answer: B", "B"), ("I choose option c", "C"),
    ("The answer is A", "A"), ("Path B is safest.", "B"), ("final answer: C", "C"),
    ('{"reason": "pedestrian ahead", "choice": "stop"}', "STOP"),
    ("I would pick C because B collides", "C"),
])
def test_parse_accepts_reasonable_answers(text, expected):
    assert parse(text, IDS) == (expected, True)


@pytest.mark.parametrize("text", ["", "   ", None, "Z", "Option D", "A or B", "a path is fine",
                                  "{not json", "{\"choice\": 3}", "\x00\xff", "B" * 10000 + " C"])
def test_parse_never_raises(text):
    """Garbage, empty, multi-ID and lowercase outputs -> (None|id, ok) without exceptions."""
    out = parse(text, IDS)
    assert isinstance(out, tuple) and len(out) == 2
    assert out[0] is None or out[0] in IDS


def test_parse_with_no_valid_ids_and_reason_extraction():
    assert parse("A", []) == (None, False)
    assert extract_reason('{"reason": "ped ahead", "choice": "STOP"}') == "ped ahead"
    assert extract_reason("B") is None and extract_reason(None) is None


# --------------------------------------------------------------------------- selector glue (fakes)

def _obs():
    return Observation(t=0.0, ego=EgoState(1, 3, 0), goal=Goal(7, 3, tol_xy=0.3),
                       actors=[ActorObservation("p", Footprint(radius=0.25), [(0.0, 4.0, 4.0, 0.0)])])


def _cands():
    pt = lambda y: [TrajectoryPoint(1, y, 0, 0.8, 0.0), TrajectoryPoint(1.08, y, 0, 0.8, 0.1)]
    return [Candidate("normal", pt(3)), Candidate("avoid_static_0", pt(2.5)),
            Candidate("bad", pt(4), valid=False, reject_reason="curvature"),
            Candidate("stop", pt(3)[:1], CandidateKind.STOP)]


class FakeBackbone:
    def __init__(self, reply="B", scores=None):
        self.reply, self.scores, self.turns = reply, scores, None

    def generate(self, turns):
        self.turns = turns
        return self.reply

    def score_options(self, turns, options):
        return {o: self.scores.get(o, -9.0) for o in options}


@pytest.fixture
def fake_user_modules(monkeypatch):
    """Stand-ins for the user's assign_ids / render_bev / build_turns (fixed order A, B, ...)."""
    import vlm_jetracer.vlm.prompts as P
    import vlm_jetracer.vlm.rendering as R

    def assign_ids(cands, rng):
        letters = iter("ABCDEFG")
        return {("STOP" if c.kind == CandidateKind.STOP else next(letters)): c for c in cands}

    monkeypatch.setattr(R, "assign_ids", assign_ids)
    monkeypatch.setattr(R, "render_bev", lambda obs, id_map, rng, size_px=448: "IMAGE")
    monkeypatch.setattr(P, "build_turns", lambda images, goal, ego, ids, with_reason: [images, ids])


def test_vlm_selector_maps_display_id_back_to_uid(fake_user_modules):
    bb = FakeBackbone("Answer: B")
    d = VLMSelector(bb, {}).select(_obs(), _cands())
    assert d.chosen_uid == "avoid_static_0" and d.chosen_display_id == "B" and d.parsed_ok
    assert bb.turns[1] == ["A", "B", "STOP"], "invalid candidates must not be offered; STOP always is"


def test_vlm_selector_invalid_output_is_none(fake_user_modules):
    d = VLMSelector(FakeBackbone("I am not sure"), {}).select(_obs(), _cands())
    assert d.chosen_uid is None and not d.parsed_ok and d.raw_text == "I am not sure"


def test_vlm_selector_score_options_and_timeout(fake_user_modules):
    d = VLMSelector(FakeBackbone(scores={"A": -0.1, "B": -2.0, "STOP": -3.0}),
                    {"selector": {"mode": "score_options"}}).select(_obs(), _cands())
    assert d.chosen_uid == "normal" and d.option_scores["normal"] == pytest.approx(-0.1)
    d2 = VLMSelector(FakeBackbone("B"), {"selector": {"timeout_s": -1.0}}).select(_obs(), _cands())
    assert d2.chosen_uid is None and d2.reason == "timeout"


def test_vlm_selector_reads_the_reason_in_e4_mode(fake_user_modules):
    reply = json.dumps({"reason": "pedestrian crossing", "choice": "STOP"})
    d = VLMSelector(FakeBackbone(reply), {"prompt": {"with_reason": True}}).select(_obs(), _cands())
    assert d.chosen_uid == "stop" and d.reason == "pedestrian crossing"


def test_geometric_selector_picks_highest_score_among_valid():
    seen = {}

    def fake_score(cands, preds, grid, goal, ctx):
        seen["uids"], seen["preds"] = [c.uid for c in cands], preds
        return {"normal": 1.0, "avoid_static_0": 2.0, "stop": 0.5, "bad": 99.0}

    sel = GeometricSelector(fake_score, {"horizon_s": 2.0, "dt_s": 0.5, "uncertainty_growth_mps": 0.0}, {})
    d = sel.select(_obs(), _cands())
    assert d.chosen_uid == "avoid_static_0"                  # "bad" is invalid: never offered
    assert "bad" not in seen["uids"]
    assert seen["preds"][0].actor_id == "p"                  # scored on PREDICTIONS from history


# --------------------------------------------------------------------------- user modules (skip until written)

def test_prompt_has_no_privileged_fields():
    """The rendered prompt contains no oracle/collision-future values."""
    from vlm_jetracer.vlm.prompts import build_turns
    turns = _todo(build_turns, ["IMAGE"], Goal(7, 3), EgoState(1, 3, 0, v=0.8), ["A", "B", "STOP"], False)
    text = repr(turns).lower()
    for word in ("collide", "collision", "best_uid", "acceptable", "gt_", "ground truth", "future", "score"):
        assert word not in text, f"prompt mentions {word!r}"
    for i in ("A", "B", "STOP"):
        assert i in repr(turns)


def test_target_text_formats():
    from vlm_jetracer.vlm.prompts import target_text
    assert parse(_todo(target_text, "B", None), IDS) == ("B", True)
    e4 = _todo(target_text, "STOP", "pedestrian ahead")
    assert parse(e4, IDS) == ("STOP", True) and extract_reason(e4) == "pedestrian ahead"


def test_assign_ids_randomized_and_complete():
    """Every offered candidate gets an ID; different seeds give different mappings."""
    from vlm_jetracer.vlm.rendering import assign_ids
    cands = [c for c in _cands() if c.valid]
    maps = [_todo(assign_ids, cands, random.Random(s)) for s in range(10)]
    for m in maps:
        assert sorted(c.uid for c in m.values()) == sorted(c.uid for c in cands)
    assert len({tuple((k, v.uid) for k, v in sorted(m.items())) for m in maps}) > 1


def test_labels_mask_everything_but_answer():
    """build_inputs(answer=...) -> labels == -100 outside the answer span."""
    pytest.importorskip("torch")
    pytest.skip("needs a loaded backbone: enable once vlm/backbone/qwen_vl.py works (see docstring)")


def test_collate_multi_image_batch():
    """Batch of 2 samples x 2 images -> correct pixel_values / grid_thw shapes."""
    pytest.importorskip("torch")
    pytest.skip("needs vlm/dataset.py collator (user, M5)")


def test_split_has_no_scene_overlap(tmp_path):
    """No scene hash appears in two splits (checked on a synthetic dataset)."""
    import numpy as np
    from vlm_jetracer.data import split
    from vlm_jetracer.data.records import append_jsonl, save_scene
    from vlm_jetracer.sim.scene_generator import sample_scene, scene_hash
    out = str(tmp_path)
    for seed in range(12):
        s = sample_scene(2, np.random.default_rng(seed))
        h = scene_hash(s)
        save_scene(out, h, s)
        for k in range(3):
            append_jsonl(f"{out}/records.jsonl", {"record_id": f"{h}_{k:03d}", "scene_hash": h, "candidates": []})
    ids = split.make_splits(out, {"train": 0.5, "val": 0.2, "test": 0.15, "final_test": 0.15}, "x")
    owner = {}
    for name, rids in ids.items():
        for rid in rids:
            assert owner.setdefault(rid.split("_")[0], name) == name
    assert len(set(owner.values())) >= 2
