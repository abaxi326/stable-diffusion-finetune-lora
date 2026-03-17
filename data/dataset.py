"""
Dataset classes for SDXL LoRA fine-tuning.

Modes:
  "caption_pairs" — folder containing image files and matching .txt caption files
                    e.g. cat.jpg + cat.txt (containing "a photo of a fluffy cat")
  "dreambooth"    — all images share a single instance_prompt token

Latent pre-caching (cache_latents=True):
  Before training starts, all images are encoded through the VAE and saved as
  .pt files alongside the originals. During training, the dataset returns latents
  directly instead of pixel_values, which keeps the VAE off the GPU during the
  training loop and saves ~0.5 GB VRAM.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Optional, List

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class SDXLDataset(Dataset):
    def __init__(
        self,
        dataset_dir: str,
        tokenizer_1,
        tokenizer_2,
        resolution: int = 1024,
        mode: str = "caption_pairs",
        instance_prompt: str = "photo of sks subject",
        cache_latents: bool = True,
        flip_prob: float = 0.5,
    ):
        self.dataset_dir = Path(dataset_dir)
        self.tokenizer_1 = tokenizer_1
        self.tokenizer_2 = tokenizer_2
        self.resolution = resolution
        self.mode = mode
        self.instance_prompt = instance_prompt
        self.cache_latents = cache_latents
        self.flip_prob = flip_prob
        self._latents_cached = False

        # Discover image files
        self.image_paths: List[Path] = sorted([
            p for p in self.dataset_dir.iterdir()
            if p.suffix.lower() in IMAGE_EXTENSIONS
        ])
        if len(self.image_paths) == 0:
            raise ValueError(f"No images found in {dataset_dir}")

        # Load captions
        self.captions: List[str] = []
        for img_path in self.image_paths:
            caption = self._load_caption(img_path)
            self.captions.append(caption)

        # Image transforms (applied only when not using cached latents)
        self.transform = transforms.Compose([
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),  # normalize to [-1, 1]
        ])

        print(f"[Dataset] Found {len(self.image_paths)} images in '{dataset_dir}' (mode={mode})")

    def _load_caption(self, img_path: Path) -> str:
        if self.mode == "dreambooth":
            return self.instance_prompt
        # caption_pairs mode: look for .txt with same stem
        txt_path = img_path.with_suffix(".txt")
        if txt_path.exists():
            caption = txt_path.read_text(encoding="utf-8").strip()
            if caption:
                return caption
        # Fallback: use filename as caption
        return img_path.stem.replace("_", " ").replace("-", " ")

    def cache_all_latents(self, vae, device: torch.device, dtype: torch.dtype):
        """
        Pre-encode all images through the VAE and save as .pt files.
        Call this once before training starts. After caching, the VAE can be
        moved back to CPU and won't be needed during the training loop.
        """
        print("[Dataset] Pre-caching latents...")
        vae = vae.to(device)
        vae.eval()

        for idx, img_path in enumerate(self.image_paths):
            cache_path = img_path.with_suffix(".latent.pt")
            if cache_path.exists():
                continue

            img = Image.open(img_path).convert("RGB")
            pixel_values = self.transform(img).unsqueeze(0).to(device, dtype=dtype)

            with torch.no_grad():
                latent = vae.encode(pixel_values).latent_dist.sample()
            torch.save(latent.squeeze(0).cpu(), cache_path)

            if (idx + 1) % 10 == 0:
                print(f"  Cached {idx + 1}/{len(self.image_paths)}")

        vae.cpu()
        torch.cuda.empty_cache()
        self._latents_cached = True
        print(f"[Dataset] Latent caching complete. {len(self.image_paths)} files cached.")

    def tokenize_caption(self, caption: str):
        """Tokenize a caption for both text encoders. Returns token id tensors."""
        tokens_1 = self.tokenizer_1(
            caption,
            padding="max_length",
            max_length=self.tokenizer_1.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids.squeeze(0)

        tokens_2 = self.tokenizer_2(
            caption,
            padding="max_length",
            max_length=self.tokenizer_2.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids.squeeze(0)

        return tokens_1, tokens_2

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> dict:
        img_path = self.image_paths[idx]
        caption = self.captions[idx]

        tokens_1, tokens_2 = self.tokenize_caption(caption)

        if self.cache_latents and self._latents_cached:
            cache_path = img_path.with_suffix(".latent.pt")
            latent = torch.load(cache_path, map_location="cpu", weights_only=True)
            # Apply random horizontal flip to latent (approximate but fast)
            if random.random() < self.flip_prob:
                latent = torch.flip(latent, dims=[-1])
            return {
                "latents": latent,
                "tokens_1": tokens_1,
                "tokens_2": tokens_2,
                "caption": caption,
            }
        else:
            img = Image.open(img_path).convert("RGB")
            pixel_values = self.transform(img)
            if random.random() < self.flip_prob:
                pixel_values = torch.flip(pixel_values, dims=[-1])
            return {
                "pixel_values": pixel_values,
                "tokens_1": tokens_1,
                "tokens_2": tokens_2,
                "caption": caption,
            }


def build_dataloader(dataset: SDXLDataset, batch_size: int, shuffle: bool = True) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,  # Keep 0 on Windows to avoid multiprocessing issues
        pin_memory=True,
        drop_last=True,
    )
