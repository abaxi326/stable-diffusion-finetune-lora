# SDXL LoRA Fine-Tuning Framework

PyTorch implementation of LoRA fine-tuning for Stable Diffusion XL, optimized for **8GB VRAM**.

## Hardware Requirements

| Component | Minimum | This setup |
|---|---|---|
| VRAM | 8 GB | RTX 5050 8GB |
| RAM | 16 GB | 32 GB |
| CUDA | 11.8+ | |

## Installation

```bash
pip install -r requirements.txt
```

> **Note:** xformers must match your PyTorch + CUDA version. Check [xformers releases](https://github.com/facebookresearch/xformers).

## Quick Start

### 1. Prepare your dataset

```
dataset/
    img_001.jpg
    img_001.txt    ← "a photo of a fluffy orange cat"
    img_002.png
    img_002.txt    ← "an orange cat sitting on a window sill"
    ...
```

Validate the structure:
```bash
python prepare_dataset.py --dir ./dataset --validate
```

Auto-generate captions (requires extra VRAM, run separately before training):
```bash
python prepare_dataset.py --dir ./dataset --auto_caption
```

### 2. Configure training

Edit `configs/train_config.yaml`:
- Set `training.dataset_dir` to your dataset path
- For DreamBooth-style training, set `training.mode: "dreambooth"` and update `instance_prompt`
- Adjust `lora.rank` (default 4, lower = less VRAM, less capacity)

### 3. Train

```bash
python train.py --config configs/train_config.yaml
```

Checkpoints are saved to `./output/` every 500 steps.

### 4. Generate images

```bash
python inference/generate.py \
    --lora_path ./output/lora_final.safetensors \
    --prompt "a photo of sks cat in a garden, highly detailed" \
    --seed 42 \
    --output result.png
```

## Memory Budget (8GB VRAM)

| Component | VRAM |
|---|---|
| UNet (bf16, frozen base) | ~5.1 GB |
| LoRA parameters (rank 4) | ~0.05 GB |
| Activations (grad checkpointing) | ~0.5 GB |
| Optimizer states (8-bit AdamW) | ~0.1 GB |
| Text encoder (GPU during encode only) | ~0.2 GB peak |
| **Total** | **~6.0–7.5 GB** |

VAE is freed after latent pre-caching. Text encoders stay on CPU.

## Configuration Reference

```yaml
lora:
  rank: 4        # 4=safe, 8=more capacity but more VRAM, 16=risky at 8GB
  alpha: 4       # alpha/rank = scaling factor; keep equal to rank for neutral scaling

training:
  mode: "caption_pairs"   # or "dreambooth"
  resolution: 1024        # reduce to 768 if OOM
  batch_size: 1
  gradient_accumulation_steps: 4   # effective batch = 4
  cache_latents: true     # critical for 8GB — pre-encodes images, frees VAE
  use_xformers: true      # memory-efficient attention
  gradient_checkpointing: true
  snr_gamma: 5.0          # enable min-SNR loss weighting (recommended)
```

## LoRA Output Compatibility

Saved `.safetensors` files use **kohya_ss key naming** (`lora_unet_*.lora_down.weight`),
which is compatible with:
- AUTOMATIC1111 WebUI
- ComfyUI
- InvokeAI

## Project Structure

```
sd-finetune/
├── configs/train_config.yaml   # All hyperparameters
├── data/dataset.py             # Dataset loading + latent caching
├── lora/
│   ├── layers.py               # LoRALinear implementation
│   └── injection.py            # Injects LoRA into UNet
├── training/
│   ├── trainer.py              # Main training loop
│   ├── optimizer.py            # 8-bit AdamW setup
│   └── memory.py               # VRAM monitoring
├── utils/checkpoint.py         # Save/load .safetensors
├── inference/generate.py       # Inference script
├── train.py                    # Entry point
└── prepare_dataset.py          # Dataset validation + auto-captioning
```
