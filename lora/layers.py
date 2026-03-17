"""
LoRA (Low-Rank Adaptation) layer implementation in pure PyTorch.

For a weight matrix W (out x in), LoRA adds:
    output = W @ x + (B @ A @ x) * (alpha / rank)

A is initialized with Kaiming uniform, B is initialized to zeros.
This ensures the LoRA delta is exactly 0 at initialization, so training
starts from the pretrained model's exact behavior.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """
    Drop-in replacement for nn.Linear with LoRA adaptation.

    The original layer's weights are frozen. Only lora_A and lora_B
    are trainable. The effective weight is:
        W_eff = W_original + (lora_B @ lora_A) * scaling
    """

    def __init__(
        self,
        original_layer: nn.Linear,
        rank: int,
        alpha: float,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.in_features = original_layer.in_features
        self.out_features = original_layer.out_features

        # Freeze the original layer — copy weight/bias as non-trainable buffers
        self.weight = original_layer.weight
        self.weight.requires_grad_(False)
        self.bias = original_layer.bias
        if self.bias is not None:
            self.bias.requires_grad_(False)

        # LoRA matrices
        # A: down-projection (in -> rank)  — Kaiming uniform init
        # B: up-projection   (rank -> out) — zeros init
        self.lora_A = nn.Linear(self.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, self.out_features, bias=False)

        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

        self.lora_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Base forward pass
        base_out = F.linear(x, self.weight, self.bias)
        # LoRA delta
        lora_out = self.lora_B(self.lora_A(self.lora_dropout(x))) * self.scaling
        return base_out + lora_out

    def merge_weights(self) -> nn.Linear:
        """
        Merge LoRA weights into the base weight for faster inference.
        Returns a plain nn.Linear with merged weights (no LoRA overhead).
        """
        merged_weight = self.weight + (self.lora_B.weight @ self.lora_A.weight) * self.scaling
        merged_layer = nn.Linear(self.in_features, self.out_features, bias=self.bias is not None)
        merged_layer.weight = nn.Parameter(merged_weight)
        if self.bias is not None:
            merged_layer.bias = nn.Parameter(self.bias.clone())
        return merged_layer

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, out={self.out_features}, "
            f"rank={self.rank}, alpha={self.alpha}, scaling={self.scaling:.4f}"
        )
