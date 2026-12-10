"""Prompt templates. Version them: training and eval must use the same version.

Questioning follows PIVOT (arXiv 2402.07872) visual question answering, adapted to planner paths
(docs/planC.md 4.8): the candidates are drawn and lettered on the camera image, the VLM is asked which
letter, optionally in 2 rounds (round 1: top 2 -> redraw only those -> round 2: best) and/or several
parallel calls with different letter shuffles (majority vote; the voting lives in vlm/selector.py).
"""
from __future__ import annotations

from typing import Dict, List
import math, json
from .backbone.base import ChatTurn

PROMPT_VERSION = "v0"

"""
System Prompts: 

1. Who it is: The role of the LM

2. What's drawn on the image: Describe the information precisely to ensure that the LM doesnt misunderstand

3. What STOP means: STOP is the one that needs the explaining different from the otehr path options

4. What a good choice would be: Establish the rules or the standard clearly, e.g. Safety first, progress second, STOP when necessary

5. A general answering rule: 
    - In this case, ordering the LM to only answer with the path it thinks is the best
    - e.g. Banning words/Descirbe things only from the robot's view/Short and concise
"""
# Candidate P8 from the zero-shot ablation (docs/prompt_design.md). One line, exactly as tested.
SYSTEM_PROMPT = (
    "You are a small wheeled robot. You see the world only through your front camera. "
    "Candidate paths are drawn on the camera image as coloured lines on the floor. "
    "Every line starts at the bottom of the image, where you are, and shows where you would drive. "
    "Each path has a letter, placed where the first visible stretch of its line ends. "
    "Parts of a path that are hidden behind something are not drawn. "
    "The colours are random and mean nothing. "
    "Your goal is not drawn; its position is given in the text. "
    "STOP means staying where you are; it has no line. "
    "Pick the option that keeps you safe first: look at anything in or near each path, "
    "including anything that may be moving. "
    "Among safe options, pick the one that makes the most progress toward the goal."
)

# Candidate P8 user text (docs/prompt_design.md section 1). The user turn = [image(s), this text].
# Fill with USER_TEMPLATE.format(distance_m=..., bearing=..., in_view_px=..., ego_speed_mps=..., options=..., format=...)
USER_TEMPLATE = (
    "The goal is {distance_m} m away, {bearing}. {in_view_px} Your speed is {ego_speed_mps} m/s.\n"
    "Options: {options}.\n"
    "{format}"
)

# The {format} sentence, chosen by (top_k, with_reason). Exact tested wording; passed as a VALUE to
# .format(), so the JSON braces inside are not re-parsed.
FORMAT_SENTENCES = {
    (1, False): "Answer with only the letter of your choice, or STOP.",
    (1, True): 'Answer in JSON: {"reason": "<one short sentence>", "choice": "<letter or STOP>"}.',
    (2, False): 'Give your two best options as JSON: {"choice": "<best>", "second": "<second best, a different option>"}.',
    (2, True): 'Give your two best options as JSON: {"reason": "<one short sentence>", "choice": "<best>", '
               '"second": "<second best, a different option>"}.',
}

def _goal_relative(goal, ego):
    """
    The VLm only sees the camera, so "goal at world (7, 3)" means nothing to the LM
    It needs how far, and which way from the ego pose in order to be useful
    """
    dx = goal.x - ego.x
    dy = goal.y - ego.y
    
    forward = math.cos(ego.yaw) * dx + math.sin(ego.yaw) * dy
    left = -math.sin(ego.yaw) * dx + math.cos(ego.yaw) * dy

    dist_m = math.hypot(forward, left)
    bearing = math.degrees(math.atan2(left, forward))
    
    return forward, left, dist_m, bearing 

def build_turns(images: List, goal, ego, candidate_ids: List[str], with_reason: bool, top_k: int = 1,
                goal_px=None):
    """
    From the base.py, the output would be the ChatTurn (role, content)

    """
    fwd, left, dist, bearing = _goal_relative(goal, ego)

    # bearing as words: "straight ahead" / "N degree(s) to your left|right" (+ = left)
    n = round(abs(bearing))
    if abs(bearing) < 0.5:
        bearing_text = "straight ahead"
    else:
        side = "left" if bearing > 0 else "right"
        unit = "degree" if n == 1 else "degrees"
        bearing_text = f"{n} {unit} to your {side}"

    # goal pixel sentence (goal_px = (x, y) in the 640x480 overlay image, or None if not in view)
    if goal_px is None:
        px_text = "It is outside the camera view."
    else:
        x, y = goal_px
        px_text = f"In the image it is at pixel (x={round(x)}, y={round(y)}) of 640x480."

    text = USER_TEMPLATE.format(
        distance_m=round(dist, 1),
        bearing=bearing_text,
        in_view_px=px_text,
        ego_speed_mps=round(ego.v, 1),
        options=", ".join(candidate_ids),
        format=FORMAT_SENTENCES[(top_k, with_reason)],
    )

    system_turn = ChatTurn("system", [{"type": "text", "text": SYSTEM_PROMPT}])
    parts = [{"type": "image", "image": img} for img in images]   # images first, then the question
    parts.append({"type": "text", "text": text})
    user_turn = ChatTurn("user", parts)
    return [system_turn, user_turn]

def target_text(chosen_id: str, reason: str | None) -> str:
    """Training target. ID-only (E3) or JSON {"reason":..., "choice":...} (E4). Training is single-round
    (top_k = 1); rounds / voting are inference-time only."""
    
    if reason is None:
        return chosen_id
    else:
        return json.dumps({"reason": reason, "choice": chosen_id})

    