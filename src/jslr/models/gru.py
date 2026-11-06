"""Bidirectional GRU classifier over a (T, D) pose sequence."""
from __future__ import annotations

import torch
from torch import nn


class GRUClassifier(nn.Module):
    def __init__(self, n_features: int, n_classes: int = 100, hidden: int = 256, layers: int = 2,
                 dropout: float = 0.3) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(n_features, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        self.gru = nn.GRU(hidden, hidden, layers, batch_first=True, bidirectional=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * hidden, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(self.proj(x))
        return self.head(torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=1))
