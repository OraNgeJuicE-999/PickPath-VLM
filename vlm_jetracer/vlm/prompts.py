"""Prompt templates. Version them: training and eval must use the same version."""
from __future__ import annotations

from typing import Dict, List

PROMPT_VERSION = "v0"

SYSTEM_PROMPT = """TODO: role + output contract (e.g. 'Answer with exactly one ID from the list.')"""

USER_TEMPLATE = """TODO: placeholders for goal, ego speed, list of candidate IDs, observable numeric context."""


def build_turns(images: List, goal, ego, candidate_ids: List[str], with_reason: bool):
    """Return List[ChatTurn]. Only observable quantities go in here (no oracle flags)."""
    raise NotImplementedError


def target_text(chosen_id: str, reason: str | None) -> str:
    """Training target. ID-only (E3) or JSON {"reason":..., "choice":...} (E4)."""
    raise NotImplementedError
