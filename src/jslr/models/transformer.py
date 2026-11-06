"""Small pose Transformer (SPOTER-style: frame embedding, learned positions, encoder, pooled head)."""
from __future__ import annotations

import torch
from torch import nn


class PoseTransformer(nn.Module):
    def __init__(self, n_features: int, n_classes: int = 100, length: int = 64, d_model: int = 128, heads: int = 4,
                 layers: int = 3, dropout: float = 0.2) -> None:
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(n_features, d_model), nn.LayerNorm(d_model))
        self.pos = nn.Parameter(torch.zeros(1, length, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        block = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(block, layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(self.embed(x) + self.pos[:, : x.shape[1]])
        return self.head(h.mean(dim=1))
