"""Qwen2-VL / Qwen2.5-VL backbone.

Notes from jetracer_nav:
  - Qwen2.5-VL uses Qwen2_5_VLForConditionalGeneration; Qwen2-VL uses Qwen2VLForConditionalGeneration.
    Choose by model_id.
  - Use qwen_vl_utils.process_vision_info (or equivalent) for multi-image inputs.
  - Cap max_pixels: image tokens dominate memory with 2+ images.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from .base import BackboneConfig, ChatTurn, VLMBackbone


class QwenVLBackbone(VLMBackbone):
    def load(self) -> None:
        raise NotImplementedError

    def build_inputs(self, turns: List[ChatTurn], answer: Optional[str] = None) -> Dict[str, Any]:
        raise NotImplementedError

    def generate(self, turns: List[ChatTurn]) -> str:
        raise NotImplementedError

    def score_options(self, turns: List[ChatTurn], options: List[str]) -> Dict[str, float]:
        raise NotImplementedError

    def trainable_model(self):
        raise NotImplementedError
