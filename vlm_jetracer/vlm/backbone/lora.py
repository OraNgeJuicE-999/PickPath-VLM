"""LoRA helpers (peft)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class LoraSettings:
    """TODO: r, alpha, dropout, target_modules (LLM attention/MLP projections; decide whether to
    touch the vision tower), use_qlora, gradient_checkpointing."""


def attach(model, s: LoraSettings):
    raise NotImplementedError


def save(model, out_dir: str) -> None:
    raise NotImplementedError


def load(model, adapter_dir: str):
    raise NotImplementedError


def merge(model):
    """Merge for faster inference / export to a student."""
    raise NotImplementedError
