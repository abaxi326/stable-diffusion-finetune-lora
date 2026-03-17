"""
LoRA checkpoint save/load using safetensors format.

Key naming convention is compatible with AUTOMATIC1111/ComfyUI LoRA loaders:
  "lora_unet_<path_with_dots_replaced_by_underscores>.lora_down.weight"
  "lora_unet_<path_with_dots_replaced_by_underscores>.lora_up.weight"

"lora_down" = lora_A (down-projection), "lora_up" = lora_B (up-projection).
This matches kohya_ss naming which is the de facto standard for SDXL LoRA files.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict

import torch


def _module_path_to_kohya_key(module_path: str) -> str:
    """
    Convert a dotted module path from PyTorch named_modules() to a kohya-style
    flat key with underscores, compatible with AUTOMATIC1111/ComfyUI.

    Example:
        "down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q"
        → "lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q"
    """
    # Replace dots with underscores
    flat = module_path.replace(".", "_")
    return f"lora_unet_{flat}"


def save_lora_weights(lora_layers: dict, path: str):
    """
    Save LoRA weights as a .safetensors file.
    Keys follow kohya_ss naming convention for cross-tool compatibility.
    """
    from safetensors.torch import save_file

    state = {}
    for module_path, layer in lora_layers.items():
        base_key = _module_path_to_kohya_key(module_path)
        state[f"{base_key}.lora_down.weight"] = layer.lora_A.weight.detach().cpu()
        state[f"{base_key}.lora_up.weight"] = layer.lora_B.weight.detach().cpu()
        # Save alpha as a scalar tensor for completeness
        state[f"{base_key}.alpha"] = torch.tensor(layer.alpha)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_file(state, path)
    print(f"[Checkpoint] Saved {len(lora_layers)} LoRA layers to {path}")


def load_lora_weights(lora_layers: dict, path: str, strict: bool = True):
    """
    Load LoRA weights from a .safetensors file into existing LoRALinear layers.
    Expects the same kohya-style key format used by save_lora_weights.
    """
    from safetensors.torch import load_file

    state = load_file(path)
    loaded = 0

    for module_path, layer in lora_layers.items():
        base_key = _module_path_to_kohya_key(module_path)
        down_key = f"{base_key}.lora_down.weight"
        up_key = f"{base_key}.lora_up.weight"

        if down_key in state and up_key in state:
            layer.lora_A.weight.data.copy_(state[down_key].to(layer.lora_A.weight.device))
            layer.lora_B.weight.data.copy_(state[up_key].to(layer.lora_B.weight.device))
            loaded += 1
        elif strict:
            raise KeyError(f"Missing keys for module '{module_path}': expected '{down_key}' and '{up_key}'")

    print(f"[Checkpoint] Loaded {loaded}/{len(lora_layers)} LoRA layers from {path}")
