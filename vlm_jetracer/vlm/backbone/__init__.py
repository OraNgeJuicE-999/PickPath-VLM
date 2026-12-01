"""VLM backbones behind one interface (base.VLMBackbone), so the selector, trainer and
evaluator never import a specific model. Add new models by subclassing.

Available locally: Qwen/Qwen2.5-VL-7B-Instruct, Qwen/Qwen2-VL-7B-Instruct (~/.cache/huggingface).
"""
