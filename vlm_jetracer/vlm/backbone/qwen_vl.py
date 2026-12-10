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
        # heavy imports here, so importing this file stays fast and works without torch
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        # image size limits only if set in the config (None = Qwen's defaults)
        pixel_kw = {k: v for k, v in (("min_pixels", self.cfg.min_pixels), ("max_pixels", self.cfg.max_pixels))
                    if v is not None}
        
        self.processor = AutoProcessor.from_pretrained(self.cfg.model_id, **pixel_kw)
        # Turns text + image into numbers (tokens and pixel patches) and numbers back into text

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.cfg.model_id,
            dtype=getattr(torch, self.cfg.dtype),          # "bfloat16" -> torch.bfloat16
            device_map=self.cfg.device_map,
            attn_implementation=self.cfg.attn_implementation,
        )
        # 7B NN that predicts the next token
        # .from_pretrained: Load a model that is pretrained 

        self.model.eval() # Change it to answering question mode (testing/driving)

    def build_inputs(self, turns: List[ChatTurn], answer: Optional[str] = None) -> Dict[str, Any]:
        raise NotImplementedError

    def _message_and_images(self, turns):
        """ChatTurns -> List of plain dicts for the chat template, list of images in order"""
        messages = [{"roles": t.role, "content": t.content} for t in turns]

        images = [part["image"] for t in turns for part in t.content if part["type"] == "image"]

        return messages, images
    
    def generate(self, turns: List[ChatTurn]) -> str:
        """
        1. ChatTurn: Convert to plain dicts + collect images

        2. Messages/Images: Chat template, one long text with Qwen's markers

        3. Processor: Numbers (tensors) on the GPU 

        4. model.generate: Prompt tokens + new answer tokens 

        5. Cut off the prompt part 

        6. Numbers -> Text

        => Turns the 2 ChatTurns into Qwen's answer (e.g. "B")
        """
        import torch 

        # 1. turns -> plain dicts + images
        messages, images = self._message_and_images(turns) 

        # 2. chat template -> one text string, ending with "assistant, your turn"
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        # 3. text + images -> tensors, moved to the model's GPU
        inputs = self.processor(text=[text], images=images or None, return_tensors="pt").to(self.model.device)

        # 4. Let the model write (greed, no learning)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.cfg.max_new_tokens, do_sample=False)

        # 5. Keep only the new tokens (out = prompt + answer)
        prompt_len = inputs["input_ids"].shape[1] # input_ids has shape (batch, length)
        new_tokens = out[:, prompt_len:]

        # 6. number -> text 
        answer = self.processor.batch_decodes(new_tokens, skip_special_tokens=True)[0]

        return answer.strip()


    def score_options(self, turns: List[ChatTurn], options: List[str]) -> Dict[str, float]:
        raise NotImplementedError

    def trainable_model(self):
        raise NotImplementedError
