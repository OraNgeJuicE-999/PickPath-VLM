"""Torch Dataset + collator for LoRA SFT.

Lessons from jetracer_nav: write a custom collator (the default one breaks multi-image batches),
mask the loss to answer tokens only, and re-randomize ID assignment per epoch (augmentation +
anti-shortcut). Oversampling alone just repeats examples: prefer more distinct hard samples.
"""
from __future__ import annotations

from torch.utils.data import Dataset


class SelectionDataset(Dataset):
    def __init__(self, records_path: str, backbone, prompt_cfg, train: bool):
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, idx: int):
        raise NotImplementedError


def collate(batch, pad_token_id: int):
    raise NotImplementedError
