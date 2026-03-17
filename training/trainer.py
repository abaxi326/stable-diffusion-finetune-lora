"""
SDXL LoRA Trainer — PyTorch implementation optimized for 8GB VRAM.

Memory strategy:
  1. VAE: encode → latent cache → move to CPU, never used again during training
  2. Text encoders: kept on CPU, moved to GPU only for the encode call (or pre-cached)
  3. UNet: GPU in bf16 with gradient checkpointing + xformers
  4. Optimizer: 8-bit AdamW for optimizer state compression
  5. Gradient accumulation: effective batch size without extra activation graphs

SDXL specifics:
  - Requires TWO text encoders (CLIP-L + OpenCLIP-bigG)
  - UNet needs `added_cond_kwargs` with `text_embeds` (pooled) and `time_ids`
  - time_ids encodes: [orig_H, orig_W, crop_top, crop_left, target_H, target_W]
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from tqdm import tqdm
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

from data.dataset import SDXLDataset, build_dataloader
from lora.injection import LoRAConfig, inject_lora_layers, get_lora_parameters, count_trainable_parameters
from training.optimizer import build_optimizer, build_scheduler
from training.memory import log_vram, aggressive_gc, assert_vram_budget
from utils.checkpoint import save_lora_weights


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


class SDXLLoRATrainer:
    def __init__(self, config_path: str):
        self.cfg = load_config(config_path)
        self.model_cfg = self.cfg["model"]
        self.lora_cfg_raw = self.cfg["lora"]
        self.train_cfg = self.cfg["training"]

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.train_cfg["mixed_precision"] == "bf16" else torch.float16

        seed = self.train_cfg.get("seed", 42)
        torch.manual_seed(seed)
        random.seed(seed)

        self.output_dir = Path(self.train_cfg["output_dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._load_models()
        self._setup_lora()
        self._setup_dataset()
        self._setup_optimizer()

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _load_models(self):
        base_model = self.model_cfg["base_model"]
        vae_model = self.model_cfg.get("vae_model") or base_model
        print(f"[Trainer] Loading models from {base_model}")

        # Tokenizers — CPU, small footprint
        self.tokenizer_1 = CLIPTokenizer.from_pretrained(base_model, subfolder="tokenizer")
        self.tokenizer_2 = CLIPTokenizer.from_pretrained(base_model, subfolder="tokenizer_2")

        # Text encoders — keep on CPU unless encoding
        self.text_encoder_1 = CLIPTextModel.from_pretrained(
            base_model, subfolder="text_encoder", torch_dtype=self.dtype
        )
        self.text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
            base_model, subfolder="text_encoder_2", torch_dtype=self.dtype
        )
        self.text_encoder_1.requires_grad_(False)
        self.text_encoder_2.requires_grad_(False)

        # VAE — will be moved to CPU after caching latents
        if vae_model != base_model:
            self.vae = AutoencoderKL.from_pretrained(vae_model, torch_dtype=self.dtype)
        else:
            self.vae = AutoencoderKL.from_pretrained(base_model, subfolder="vae", torch_dtype=self.dtype)
        self.vae.requires_grad_(False)

        # UNet — stays on GPU throughout training
        self.unet = UNet2DConditionModel.from_pretrained(
            base_model, subfolder="unet", torch_dtype=self.dtype
        )
        self.unet.requires_grad_(False)
        self.unet = self.unet.to(self.device)

        # Noise scheduler
        self.noise_scheduler = DDPMScheduler.from_pretrained(base_model, subfolder="scheduler")

        log_vram("after model load")

    # ------------------------------------------------------------------
    # LoRA injection
    # ------------------------------------------------------------------

    def _setup_lora(self):
        lora_config = LoRAConfig(
            rank=self.lora_cfg_raw["rank"],
            alpha=self.lora_cfg_raw["alpha"],
            target_modules=self.lora_cfg_raw["target_modules"],
            dropout=self.lora_cfg_raw.get("dropout", 0.0),
        )
        self.lora_layers = inject_lora_layers(self.unet, lora_config)
        trainable = count_trainable_parameters(self.lora_layers)
        print(f"[LoRA] Trainable parameters: {trainable:,} ({trainable / 1e6:.2f}M)")

        if self.train_cfg.get("gradient_checkpointing", True):
            self.unet.enable_gradient_checkpointing()
            print("[Trainer] Gradient checkpointing enabled")

        if self.train_cfg.get("use_xformers", True):
            try:
                self.unet.enable_xformers_memory_efficient_attention()
                print("[Trainer] xformers memory-efficient attention enabled")
            except Exception as e:
                print(f"[Trainer] xformers not available: {e}")

        log_vram("after LoRA injection")

    # ------------------------------------------------------------------
    # Dataset + latent caching
    # ------------------------------------------------------------------

    def _setup_dataset(self):
        self.dataset = SDXLDataset(
            dataset_dir=self.train_cfg["dataset_dir"],
            tokenizer_1=self.tokenizer_1,
            tokenizer_2=self.tokenizer_2,
            resolution=self.train_cfg["resolution"],
            mode=self.train_cfg["mode"],
            instance_prompt=self.train_cfg.get("instance_prompt", ""),
            cache_latents=self.train_cfg.get("cache_latents", True),
        )

        if self.train_cfg.get("cache_latents", True):
            self.dataset.cache_all_latents(self.vae, self.device, self.dtype)
            # VAE no longer needed — free GPU memory
            del self.vae
            aggressive_gc()
            print("[Trainer] VAE released from memory after latent caching")
            log_vram("after VAE release")

        self.dataloader = build_dataloader(
            self.dataset,
            batch_size=self.train_cfg["batch_size"],
        )

    # ------------------------------------------------------------------
    # Optimizer
    # ------------------------------------------------------------------

    def _setup_optimizer(self):
        lora_params = get_lora_parameters(self.lora_layers)
        self.optimizer = build_optimizer(
            lora_params,
            lr=self.train_cfg["learning_rate"],
        )

        num_steps = (
            len(self.dataloader)
            * self.train_cfg["num_epochs"]
            // self.train_cfg.get("gradient_accumulation_steps", 4)
        )
        self.lr_scheduler = build_scheduler(
            self.optimizer,
            scheduler_name=self.train_cfg.get("lr_scheduler", "cosine_with_restarts"),
            num_training_steps=num_steps,
            warmup_steps=self.train_cfg.get("warmup_steps", 100),
            num_cycles=self.train_cfg.get("lr_num_cycles", 1),
        )
        print(f"[Trainer] Total training steps: {num_steps}")

    # ------------------------------------------------------------------
    # Text encoding
    # ------------------------------------------------------------------

    @torch.no_grad()
    def encode_prompt(self, tokens_1: torch.Tensor, tokens_2: torch.Tensor):
        """
        Encode tokens through both text encoders.
        If text_encoder_cpu_offload is enabled, models stay on CPU and the
        result tensor is moved to self.device.
        """
        offload = self.train_cfg.get("text_encoder_cpu_offload", True)
        device = "cpu" if offload else self.device

        # Encoder 1 (CLIP-L) — outputs last_hidden_state [B, seq_len, 768]
        self.text_encoder_1 = self.text_encoder_1.to(device)
        enc1_out = self.text_encoder_1(
            tokens_1.to(device),
            output_hidden_states=True,
        )
        # SDXL uses the penultimate layer hidden states from encoder 1
        prompt_embeds_1 = enc1_out.hidden_states[-2].to(self.device)

        # Encoder 2 (OpenCLIP-bigG) — outputs last_hidden_state + text_embeds (pooled)
        self.text_encoder_2 = self.text_encoder_2.to(device)
        enc2_out = self.text_encoder_2(
            tokens_2.to(device),
            output_hidden_states=True,
        )
        prompt_embeds_2 = enc2_out.hidden_states[-2].to(self.device)
        pooled_embeds = enc2_out.text_embeds.to(self.device)  # [B, 1280]

        # Concatenate along embedding dim: [B, seq_len, 768+1280] = [B, 77, 2048]
        prompt_embeds = torch.cat([prompt_embeds_1, prompt_embeds_2], dim=-1)

        if offload:
            self.text_encoder_1 = self.text_encoder_1.to("cpu")
            self.text_encoder_2 = self.text_encoder_2.to("cpu")

        return prompt_embeds, pooled_embeds

    # ------------------------------------------------------------------
    # SDXL time_ids (conditioning on image size metadata)
    # ------------------------------------------------------------------

    def _get_add_time_ids(self, batch_size: int) -> torch.Tensor:
        """
        SDXL requires time_ids encoding [orig_H, orig_W, crop_top, crop_left, target_H, target_W].
        During training with center-cropped images at full resolution, these are all the same.
        """
        res = self.train_cfg["resolution"]
        time_ids = torch.tensor(
            [[res, res, 0, 0, res, res]],
            dtype=self.dtype,
            device=self.device,
        ).repeat(batch_size, 1)
        return time_ids

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def train(self):
        grad_accum_steps = self.train_cfg.get("gradient_accumulation_steps", 4)
        log_every = self.train_cfg.get("log_every_n_steps", 10)
        save_every = self.train_cfg.get("save_every_n_steps", 500)
        snr_gamma = self.train_cfg.get("snr_gamma")

        self.unet.train()
        global_step = 0
        total_loss = 0.0

        assert_vram_budget(7.8, "start of training")

        for epoch in range(self.train_cfg["num_epochs"]):
            for batch in tqdm(self.dataloader, desc=f"Epoch {epoch+1}/{self.train_cfg['num_epochs']}"):

                loss = self._training_step(batch, snr_gamma=snr_gamma)
                loss_scaled = loss / grad_accum_steps
                loss_scaled.backward()
                total_loss += loss.item()

                if (global_step + 1) % grad_accum_steps == 0:
                    torch.nn.utils.clip_grad_norm_(
                        get_lora_parameters(self.lora_layers),
                        self.train_cfg.get("max_grad_norm", 1.0),
                    )
                    self.optimizer.step()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad()

                if (global_step + 1) % log_every == 0:
                    avg_loss = total_loss / log_every
                    lr = self.optimizer.param_groups[0]["lr"]
                    print(f"  step={global_step+1}  loss={avg_loss:.4f}  lr={lr:.2e}")
                    total_loss = 0.0

                if (global_step + 1) % save_every == 0:
                    ckpt_path = self.output_dir / f"lora_step_{global_step+1}.safetensors"
                    save_lora_weights(self.lora_layers, str(ckpt_path))
                    print(f"  [Checkpoint] Saved to {ckpt_path}")

                global_step += 1

        # Final save
        final_path = self.output_dir / "lora_final.safetensors"
        save_lora_weights(self.lora_layers, str(final_path))
        print(f"[Trainer] Training complete. Final weights saved to {final_path}")

    def _training_step(self, batch: dict, snr_gamma: Optional[float] = None) -> torch.Tensor:
        """Single forward/backward step."""

        # --- Get latents ---
        if "latents" in batch:
            latents = batch["latents"].to(self.device, dtype=self.dtype)
        else:
            # Encode on-the-fly (only if cache_latents=False)
            pixel_values = batch["pixel_values"].to(self.device, dtype=self.dtype)
            with torch.no_grad():
                latents = self.vae.encode(pixel_values).latent_dist.sample()
        latents = latents * self.noise_scheduler.config.scaling_factor

        # --- Sample noise and timesteps ---
        bsz = latents.shape[0]
        noise = torch.randn_like(latents)
        timesteps = torch.randint(
            0,
            self.noise_scheduler.config.num_train_timesteps,
            (bsz,),
            device=self.device,
        ).long()

        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)

        # --- Encode text ---
        prompt_embeds, pooled_embeds = self.encode_prompt(
            batch["tokens_1"], batch["tokens_2"]
        )
        add_time_ids = self._get_add_time_ids(bsz)

        # --- UNet forward ---
        with torch.autocast("cuda", dtype=self.dtype):
            noise_pred = self.unet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=prompt_embeds,
                added_cond_kwargs={
                    "text_embeds": pooled_embeds,
                    "time_ids": add_time_ids,
                },
            ).sample

        # --- Loss ---
        # Determine prediction target
        if self.noise_scheduler.config.prediction_type == "epsilon":
            target = noise
        elif self.noise_scheduler.config.prediction_type == "v_prediction":
            target = self.noise_scheduler.get_velocity(latents, noise, timesteps)
        else:
            raise ValueError(f"Unknown prediction_type: {self.noise_scheduler.config.prediction_type}")

        if snr_gamma is not None:
            # Min-SNR loss weighting (Hang et al. 2023) — improves training stability
            loss = self._snr_weighted_loss(noise_pred, target, timesteps, snr_gamma)
        else:
            loss = F.mse_loss(noise_pred.float(), target.float(), reduction="mean")

        return loss

    def _snr_weighted_loss(
        self,
        noise_pred: torch.Tensor,
        target: torch.Tensor,
        timesteps: torch.Tensor,
        snr_gamma: float,
    ) -> torch.Tensor:
        """Min-SNR loss weighting. Reference: https://arxiv.org/abs/2303.09556"""
        alphas_cumprod = self.noise_scheduler.alphas_cumprod.to(self.device)
        snr = alphas_cumprod[timesteps] / (1 - alphas_cumprod[timesteps])
        # Clamp SNR to gamma from above, then normalize by gamma
        min_snr_gamma = torch.minimum(snr, torch.full_like(snr, snr_gamma))
        weights = min_snr_gamma / snr

        # Per-sample MSE then weight-average
        per_sample_loss = F.mse_loss(
            noise_pred.float(), target.float(), reduction="none"
        ).mean(dim=[1, 2, 3])
        return (weights * per_sample_loss).mean()
