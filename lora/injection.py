"""
Injects LoRA layers into a UNet2DConditionModel by replacing target nn.Linear
modules with LoRALinear wrappers.

Uses setattr on the parent module to replace submodules cleanly, preserving
the module tree structure so that existing forward hooks and weight access
patterns continue to work.
"""

from __future__ import annotations

import torch.nn as nn
from dataclasses import dataclass
from typing import Dict, List

from .layers import LoRALinear


@dataclass
class LoRAConfig:
    rank: int = 4
    alpha: float = 4.0
    target_modules: List[str] = None  # e.g. ["to_q", "to_k", "to_v", "to_out.0"]
    dropout: float = 0.0

    def __post_init__(self):
        if self.target_modules is None:
            self.target_modules = ["to_q", "to_k", "to_v", "to_out.0",
                                   "add_q_proj", "add_k_proj", "add_v_proj"]


def _get_parent_and_attr(model: nn.Module, module_path: str):
    """
    Given a dotted module path like "down_blocks.0.attentions.0.proj_in",
    return (parent_module, attr_name) so that:
        getattr(parent, attr_name) == the target module
        setattr(parent, attr_name, new_module) replaces it
    """
    parts = module_path.split(".")
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def inject_lora_layers(
    unet: nn.Module,
    config: LoRAConfig,
) -> Dict[str, LoRALinear]:
    """
    Walk the UNet, find all nn.Linear modules whose attribute name ends with
    one of config.target_modules, and replace them with LoRALinear wrappers.

    Returns a dict of {full_module_path: LoRALinear} for easy parameter access.
    """
    lora_layers: Dict[str, LoRALinear] = {}
    target_set = set(config.target_modules)

    # Collect replacements first, then apply (avoid mutating tree during iteration)
    replacements = []
    for full_name, module in unet.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        # Check if the last component of the path matches a target
        attr_name = full_name.split(".")[-1]
        if attr_name not in target_set:
            continue
        replacements.append((full_name, module))

    for full_name, original_linear in replacements:
        lora_layer = LoRALinear(
            original_layer=original_linear,
            rank=config.rank,
            alpha=config.alpha,
            dropout=config.dropout,
        )
        parent, attr = _get_parent_and_attr(unet, full_name)
        setattr(parent, attr, lora_layer)
        lora_layers[full_name] = lora_layer

    print(f"[LoRA] Injected {len(lora_layers)} LoRA layers into UNet.")
    return lora_layers


def get_lora_parameters(lora_layers: Dict[str, LoRALinear]) -> List[nn.Parameter]:
    """Return only the trainable LoRA parameters (A and B matrices)."""
    params = []
    for layer in lora_layers.values():
        params.append(layer.lora_A.weight)
        params.append(layer.lora_B.weight)
    return params


def count_trainable_parameters(lora_layers: Dict[str, LoRALinear]) -> int:
    total = sum(
        layer.lora_A.weight.numel() + layer.lora_B.weight.numel()
        for layer in lora_layers.values()
    )
    return total
