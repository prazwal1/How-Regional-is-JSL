"""Pose Conformer: linear frame projection, torchaudio Conformer blocks, mean pooling, class head.

Same input as the Transformer (64 frames x 98 features). Skobov and Bono (2023) used a Conformer on 100
frames; we keep 64 frames for all models so the comparison between models is fair.
"""
from __future__ import annotations

import torch
from torch import nn
from torchaudio.models import Conformer


class PoseConformer(nn.Module):
    def __init__(self, n_features: int, n_classes: int = 100, d_model: int = 128, heads: int = 4, layers: int = 4,
                 ffn_dim: int = 256, kernel: int = 15, dropout: float = 0.1) -> None:
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(n_features, d_model), nn.LayerNorm(d_model))
        self.encoder = Conformer(input_dim=d_model, num_heads=heads, ffn_dim=ffn_dim, num_layers=layers,
                                 depthwise_conv_kernel_size=kernel, dropout=dropout)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lengths = torch.full((x.shape[0],), x.shape[1], dtype=torch.long, device=x.device)
        h, _ = self.encoder(self.embed(x), lengths)
        return self.head(h.mean(dim=1))
