"""Render the candidate overlay image(s) the VLM sees.

Anti-shortcut rules: randomize ID<->candidate assignment and colors per sample, never encode
validity/score visually, keep line style identical across candidates, and draw the ego car,
goal and observed actors (with a short history trail, not predicted futures, unless that is
the ablation).
"""
from __future__ import annotations

import random
from typing import Dict, List, Tuple

from ..common.types import Candidate, Observation


def assign_ids(candidates: List[Candidate], rng: random.Random) -> Dict[str, Candidate]:
    """Shuffle -> {'A': cand, 'B': ...}. STOP may keep the fixed ID 'STOP'. Store the mapping for labels."""
    raise NotImplementedError


def render_bev(obs: Observation, id_map: Dict[str, Candidate], rng: random.Random, size_px: int = 448):
    """Top-down local map: grid, ego, goal arrow, actors with trails, labelled candidate polylines -> PIL.Image."""
    raise NotImplementedError


def render_camera_overlay(rgb, id_map: Dict[str, Candidate], camera_intrinsics, camera_extrinsics):
    """Optional: project candidates into the front camera image."""
    raise NotImplementedError
