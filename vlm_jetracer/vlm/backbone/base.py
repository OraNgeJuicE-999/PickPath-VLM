"""Abstract backbone interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class BackboneConfig:
    """TODO: model_id, dtype (bf16), quantization (None | '4bit'), device_map, max_new_tokens,
    image resolution limits (min_pixels / max_pixels), attn implementation, lora_path (optional)."""

    model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct" # Which model to load
    dtype: str = "bfloat16" # Precision
    quantization: Optional[str] = None # 4bit = QLoRA if memory runs out
    max_new_tokens: int = 16 # Longest answer it may write
    min_pixels: Optional[int] = None # Smallest imgsz
    max_pixels: Optional[int] = None # Largest imgsz
    lora_path: Optional[str] = None # Trained adapter folder, None = Zero-shot
    # Not in YAML
    device_map: str = "auto" # Put the model on the GPU
    attn_implementation: Optional[str] = None # The library picks 


@dataclass
class ChatTurn:
    """A model-agnostic message: role + ordered list of parts ({'type': 'image', 'image': PIL} / {'type': 'text', 'text': str})."""
    role: str 
    """
    it's "system", "user" or "assistant", the words Qwen's chat template uses
    
    - System: The rules of the game, set before the chat starts
        - e.g. "You are a small wheeled robot... coloured lines are paths... asnwer with one letter.." 
    
    - User: The person asking
        - e.g. The camera image plus "Goal is 7.6m ahead. Options: A, B, C, STOP. which one?"
    
    - Assistant: The model's replay
        - e.g. "B" output at inference Qwen writes it
    """
    
    content: List[Dict[str, Any]] = field(default_factory=list) 
    """
    One message can mix pictures and text, and order matters
    - e.g. content = [
            {"type": "image", "image": camera_img},
            {"type": "text", "text": "Goal is 7.6m ahead. Options: A, B, C, STOP."}
            ] 

    - type: Tells Qwen how to handle the information (image/text)
    """
    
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
