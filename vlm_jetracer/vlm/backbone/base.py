"""Abstract backbone interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class BackboneConfig:
    """TODO: model_id, dtype (bf16), quantization (None | '4bit'), device_map, max_new_tokens,
    image resolution limits (min_pixels / max_pixels), attn implementation, lora_path (optional)."""


@dataclass
class ChatTurn:
    """A model-agnostic message: role + ordered list of parts ({'type': 'image', 'image': PIL} / {'type': 'text', 'text': str})."""


class VLMBackbone(ABC):
    def __init__(self, cfg: BackboneConfig):
        self.cfg = cfg

    @abstractmethod
    def load(self) -> None:
        """Load the processor + model (+ LoRA if cfg.lora_path)."""

    @abstractmethod
    def build_inputs(self, turns: List[ChatTurn], answer: Optional[str] = None) -> Dict[str, Any]:
        """Apply the chat template and process images -> tensors.
        If `answer` is given (training), also return `labels` with everything except the
        answer tokens masked to -100."""

    @abstractmethod
    def generate(self, turns: List[ChatTurn]) -> str:
        """Greedy decode, return text only. Inference path for the selector."""

    @abstractmethod
    def score_options(self, turns: List[ChatTurn], options: List[str]) -> Dict[str, float]:
        """Optional but very useful: log-prob of each candidate ID as the answer.
        Gives calibrated confidences and makes invalid outputs impossible."""

    @abstractmethod
    def trainable_model(self):
        """Return the underlying nn.Module (with LoRA attached) for the trainer."""
