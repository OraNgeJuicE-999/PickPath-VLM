"""End-to-end inference pipeline: Observation + candidates -> Decision. Milestone M4.

  ids = assign_ids(valid candidates) -> images = [camera..., render_bev] -> turns = build_turns
  -> text = backbone.generate (or score_options) -> parse -> map ID back -> Decision
Fallbacks: invalid output -> Decision.chosen_uid = None (the executor / eval falls back to STOP and
counts it); over the time budget -> also None with reason "timeout" (closed loop keeps the last
validated trajectory).

The renderer, prompts and backbone are the user's modules; this file only wires them together,
calling exactly the signatures in vlm/rendering.py, vlm/prompts.py and vlm/backbone/base.py.
"""
from __future__ import annotations

import random
import time
from typing import List, Optional

import yaml

from ..common.types import Candidate, CandidateKind, Decision, Observation
from .backbone.base import VLMBackbone
from .parse_output import extract_reason, parse


class VLMSelector:
    """cfg = the parsed configs/vlm.yaml dict (sections prompt, rendering, selector)."""

    def __init__(self, backbone: VLMBackbone, cfg: dict, seed: int = 0):
        self.backbone = backbone
        self.cfg = cfg
        self.rng = random.Random(seed)
        self.mode = cfg.get("selector", {}).get("mode", "generate")           # generate | score_options
        self.timeout_s = cfg.get("selector", {}).get("timeout_s")
        self.with_reason = bool(cfg.get("prompt", {}).get("with_reason", False))
        self.n_frames = cfg.get("prompt", {}).get("n_history_frames") or 0
        self.size_px = int(cfg.get("rendering", {}).get("bev_size_px", 448))

    def _images(self, obs: Observation, id_map) -> list:
        from PIL import Image
        from .rendering import render_bev
        frames = [Image.open(p).convert("RGB") for p in obs.rgb_paths[-self.n_frames:]] if self.n_frames else []
        return frames + [render_bev(obs, id_map, self.rng, size_px=self.size_px)]

    def select(self, obs: Observation, candidates: List[Candidate]) -> Decision:
        from .prompts import build_turns
        from .rendering import assign_ids
        t0 = time.perf_counter()
        offered = [c for c in candidates if c.valid or c.kind == CandidateKind.STOP]   # STOP always offered
        id_map = assign_ids(offered, self.rng)                  # {'A': cand, ..., 'STOP': stop}
        ids = list(id_map)
        turns = build_turns(self._images(obs, id_map), obs.goal, obs.ego, ids, self.with_reason)

        text, scores = "", {}
        if self.mode == "score_options":
            by_id = self.backbone.score_options(turns, ids)     # {display_id: log-prob}
            chosen_id = max(by_id, key=by_id.get) if by_id else None
            ok = chosen_id is not None
            scores = {id_map[i].uid: float(s) for i, s in by_id.items() if i in id_map}
        else:
            text = self.backbone.generate(turns)
            chosen_id, ok = parse(text, ids)

        latency = time.perf_counter() - t0
        reason = extract_reason(text) if self.with_reason else None
        if self.timeout_s is not None and latency > self.timeout_s:
            chosen_id, ok, reason = None, False, "timeout"
        return Decision(chosen_uid=id_map[chosen_id].uid if chosen_id in id_map else None,
                        chosen_display_id=chosen_id if chosen_id in id_map else None, parsed_ok=ok,
                        raw_text=text, reason=reason, option_scores=scores, latency_s=latency,
                        selector="vlm")


class GeometricSelector:
    """Baseline E1 with the same interface, so eval code treats every arm identically.

    Predicts the actors from their OBSERVED history (same predictor as the planner), scores the
    candidates with planning/scorer.geometric_score (higher = better) and picks the best valid one."""

    def __init__(self, scorer_fn=None, prediction_cfg: Optional[dict] = None, scorer_ctx: Optional[dict] = None):
        if scorer_fn is None:
            from ..planning.scorer import geometric_score as scorer_fn
        self.scorer_fn = scorer_fn
        if prediction_cfg is None:
            with open("configs/planner.yaml") as f:
                prediction_cfg = yaml.safe_load(f)["prediction"]
        self.pred_cfg = prediction_cfg
        if scorer_ctx is None:
            from ..data.label import scorer_context
            scorer_ctx = scorer_context()
        self.ctx = scorer_ctx

    def select(self, obs: Observation, candidates: List[Candidate]) -> Decision:
        from ..planning.hybrid_st_astar.prediction import predict_all
        t0 = time.perf_counter()
        preds = predict_all(obs.actors, self.pred_cfg["horizon_s"], self.pred_cfg["dt_s"],
                            self.pred_cfg["uncertainty_growth_mps"])
        offered = [c for c in candidates if c.valid or c.kind == CandidateKind.STOP]
        scores = self.scorer_fn(offered, preds, obs.grid, obs.goal, self.ctx)
        best = max((c for c in offered if c.uid in scores), key=lambda c: scores[c.uid], default=None)
        return Decision(chosen_uid=best.uid if best else None, parsed_ok=best is not None,
                        option_scores={k: float(v) for k, v in scores.items()},
                        latency_s=time.perf_counter() - t0, selector="geometric")
