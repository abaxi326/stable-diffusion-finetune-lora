"""VRAM monitoring utilities."""

import gc
import torch


def log_vram(tag: str = "") -> dict:
    if not torch.cuda.is_available():
        return {}
    allocated = torch.cuda.memory_allocated() / 1e9
    reserved = torch.cuda.memory_reserved() / 1e9
    free = (torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_reserved()) / 1e9
    info = {"allocated_gb": allocated, "reserved_gb": reserved, "free_gb": free}
    label = f" [{tag}]" if tag else ""
    print(f"[VRAM{label}] allocated={allocated:.2f}GB  reserved={reserved:.2f}GB  free={free:.2f}GB")
    return info


def aggressive_gc():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def assert_vram_budget(max_gb: float = 7.8, tag: str = ""):
    info = log_vram(tag)
    if info and info["reserved_gb"] > max_gb:
        raise RuntimeError(
            f"VRAM budget exceeded at '{tag}': {info['reserved_gb']:.2f}GB > {max_gb}GB. "
            "Try reducing lora.rank, enabling cache_latents, or lowering resolution."
        )
