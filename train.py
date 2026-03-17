"""
SDXL LoRA fine-tuning — entry point.

Usage:
    python train.py --config configs/train_config.yaml

Dataset structure (caption_pairs mode):
    dataset/
        img_001.jpg
        img_001.txt    ← caption for img_001.jpg
        img_002.png
        img_002.txt
        ...

Dataset structure (dreambooth mode):
    dataset/
        img_001.jpg    ← all share the instance_prompt in config
        img_002.jpg
        ...
"""

import argparse
import sys

from training.trainer import SDXLLoRATrainer


def main():
    parser = argparse.ArgumentParser(description="SDXL LoRA fine-tuning")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train_config.yaml",
        help="Path to training config YAML",
    )
    args = parser.parse_args()

    import torch
    if not torch.cuda.is_available():
        print("ERROR: CUDA GPU not found. This trainer requires a CUDA-capable GPU.")
        sys.exit(1)

    device_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"[System] GPU: {device_name} ({vram_gb:.1f} GB VRAM)")

    if vram_gb < 7.0:
        print("WARNING: Less than 7GB VRAM detected. Consider reducing lora.rank to 2 "
              "and resolution to 768 in the config.")

    trainer = SDXLLoRATrainer(config_path=args.config)
    trainer.train()


if __name__ == "__main__":
    main()
