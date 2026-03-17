"""Optimizer and LR scheduler construction."""

import torch
import torch.nn as nn
from typing import List


def build_optimizer(params: List[nn.Parameter], lr: float, use_8bit: bool = True):
    """
    Build optimizer for LoRA parameters only.
    Prefers bitsandbytes 8-bit AdamW to reduce optimizer state memory.
    Falls back to standard AdamW if bitsandbytes is not installed.
    """
    if use_8bit:
        try:
            import bitsandbytes as bnb
            optimizer = bnb.optim.AdamW8bit(params, lr=lr, betas=(0.9, 0.999), eps=1e-8)
            print("[Optimizer] Using bitsandbytes 8-bit AdamW")
            return optimizer
        except ImportError:
            print("[Optimizer] bitsandbytes not available, falling back to torch AdamW")

    optimizer = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2)
    print("[Optimizer] Using torch AdamW (fp32 optimizer states)")
    return optimizer


def build_scheduler(optimizer, scheduler_name: str, num_training_steps: int,
                    warmup_steps: int, num_cycles: int = 1):
    """Build learning rate scheduler."""
    try:
        from transformers import get_scheduler
        scheduler = get_scheduler(
            name=scheduler_name,
            optimizer=optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=num_training_steps,
            scheduler_specific_kwargs={"num_cycles": num_cycles} if "restarts" in scheduler_name else {},
        )
        return scheduler
    except Exception as e:
        print(f"[Scheduler] Warning: {e}. Falling back to cosine annealing.")
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_training_steps)
