"""Deterministic output parsing. Must never raise: return (id or None, ok flag).

Accepted, in priority order:
  1. JSON object with a "choice" / "answer" / "id" key      {"reason": "...", "choice": "B"}
  2. the whole answer is just an ID (any case, markdown/punctuation ignored)   "B", "**b**", "STOP."
  3. a cue word followed by an ID                            "Answer: B", "I choose option c"
  4. exactly ONE distinct valid ID appears as a whole word   "Path B is safest."
Anything else (empty, no ID, two different IDs, an ID not in the list) -> (None, False).
Single letters are only matched in upper case in rule 4, so the English word "a" isn't read as "A".
"""
from __future__ import annotations

import json
import re
from typing import List, Optional, Tuple

_CUES = r"(?:answer|choice|choose|chosen|option|pick|select|selected|final)"


def _canon(token: str, valid_ids: List[str]) -> Optional[str]:
    """Map a token to the valid ID it names (case-insensitive), or None."""
    t = token.strip().strip("*_`'\".,:;!()[]{} \n\t")
    for v in valid_ids:
        if t.lower() == v.lower():
            return v
    return None


def _json_choice(text: str, valid_ids: List[str]) -> Optional[str]:
    for m in re.finditer(r"\{[^{}]*\}", text, flags=re.S):
        try:
            obj = json.loads(m.group(0))
        except (ValueError, TypeError):
            continue
        if isinstance(obj, dict):
            for key in ("choice", "answer", "id"):
                if key in obj and isinstance(obj[key], str):
                    return _canon(obj[key], valid_ids)
    return None


def parse(text: str, valid_ids: List[str]) -> Tuple[Optional[str], bool]:
    try:
        if not isinstance(text, str) or not text.strip() or not valid_ids:
            return None, False
        # 1. JSON
        if "{" in text:
            v = _json_choice(text, valid_ids)
            if v is not None:
                return v, True
        # 2. the whole answer is one ID
        v = _canon(text, valid_ids)
        if v is not None:
            return v, True
        # 3. cue word + ID   ("answer: B", "option c", "I choose STOP")
        ids_alt = "|".join(re.escape(i) for i in sorted(valid_ids, key=len, reverse=True))
        m = re.search(rf"\b{_CUES}\b\W{{0,3}}(?:is\W{{0,3}})?(?:option\W{{0,3}})?({ids_alt})\b", text,
                      flags=re.I)
        if m:
            return _canon(m.group(1), valid_ids), True
        # 4. exactly one distinct ID as a whole word (single letters: upper case only)
        found = set()
        for vid in valid_ids:
            flags = 0 if len(vid) == 1 else re.I
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(vid)}(?![A-Za-z0-9])", text, flags=flags):
                found.add(vid)
        if len(found) == 1:
            return found.pop(), True
        return None, False
    except Exception:            # never raise, whatever the model produced
        return None, False


def extract_reason(text: str) -> Optional[str]:
    """The "reason" field of a JSON answer (E4), if any. Never raises."""
    try:
        for m in re.finditer(r"\{[^{}]*\}", text or "", flags=re.S):
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and isinstance(obj.get("reason"), str):
                return obj["reason"]
    except Exception:
        pass
    return None
