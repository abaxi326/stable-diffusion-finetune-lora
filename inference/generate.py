"""
Load an SDXL pipeline with trained LoRA weights and run inference.

Usage:
    python inference/generate.py \
        --lora_path ./output/lora_final.safetensors \
        --prompt "a photo of sks cat in a garden" \
        --output result.png
"""

from __future__ import annotations

import argparse
import torch
from pathlib import Path
from diffusers import StableDiffusionXLPipeline, DPMSolverMultistepScheduler

from lora.injection import LoRAConfig, inject_lora_layers
from utils.checkpoint import load_lora_weights


def load_pipeline_with_lora(
    base_model: str,
    lora_path: str,
    lora_config: LoRAConfig,
    dtype: torch.dtype = torch.bfloat16,
    merge_weights: bool = False,
) -> StableDiffusionXLPipeline:
    """
    Load SDXL pipeline and inject trained LoRA weights.

    Args:
        merge_weights: If True, merge LoRA weights into base weights for faster
                       inference (no runtime overhead). Cannot be unmerged after.
    """
    print(f"[Inference] Loading pipeline from {base_model}")
    pipe = StableDiffusionXLPipeline.from_pretrained(
        base_model,
        torch_dtype=dtype,
        use_safetensors=True,
    )

    # Use faster DPM++ scheduler (optional, better quality/speed tradeoff than DDPM)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config,
        use_karras_sigmas=True,
    )

    # Inject LoRA layers
    lora_layers = inject_lora_layers(pipe.unet, lora_config)
    load_lora_weights(lora_layers, lora_path)

    if merge_weights:
        print("[Inference] Merging LoRA weights into base weights...")
        for name, layer in list(lora_layers.items()):
            # Replace LoRALinear back with merged nn.Linear
            parts = name.split(".")
            parent = pipe.unet
            for part in parts[:-1]:
                parent = getattr(parent, part)
            merged_linear = layer.merge_weights()
            setattr(parent, parts[-1], merged_linear)
        print("[Inference] Merge complete.")

    # Memory optimizations
    try:
        pipe.enable_xformers_memory_efficient_attention()
    except Exception:
        pass

    pipe = pipe.to("cuda")
    return pipe


def generate(
    pipe: StableDiffusionXLPipeline,
    prompt: str,
    negative_prompt: str = "blurry, low quality, distorted, watermark",
    num_inference_steps: int = 30,
    guidance_scale: float = 7.5,
    width: int = 1024,
    height: int = 1024,
    seed: int | None = None,
) -> "PIL.Image.Image":
    generator = torch.Generator("cuda").manual_seed(seed) if seed is not None else None
    result = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        width=width,
        height=height,
        generator=generator,
    )
    return result.images[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SDXL LoRA inference")
    parser.add_argument("--base_model", default="stabilityai/stable-diffusion-xl-base-1.0")
    parser.add_argument("--lora_path", required=True, help="Path to .safetensors LoRA file")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative_prompt", default="blurry, low quality, distorted, watermark")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", default="output.png")
    parser.add_argument("--lora_rank", type=int, default=4)
    parser.add_argument("--lora_alpha", type=float, default=4.0)
    parser.add_argument("--merge", action="store_true", help="Merge LoRA into base weights")
    args = parser.parse_args()

    lora_config = LoRAConfig(rank=args.lora_rank, alpha=args.lora_alpha)
    pipe = load_pipeline_with_lora(
        base_model=args.base_model,
        lora_path=args.lora_path,
        lora_config=lora_config,
        merge_weights=args.merge,
    )

    print(f"[Inference] Generating: {args.prompt}")
    image = generate(
        pipe,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        width=args.width,
        height=args.height,
        seed=args.seed,
    )
    image.save(args.output)
    print(f"[Inference] Saved to {args.output}")
