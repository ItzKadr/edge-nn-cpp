"""Tiny 1D CNN for vibration windows: ~2.5k parameters, fits on a microcontroller."""
from __future__ import annotations

import torch
from torch import nn

from .data import CLASSES


class VibNet(nn.Module):
    """Conv-BN-ReLU-Pool x2, Conv-BN-ReLU, global average pool, linear head.

    Shapes for a 256-sample window:
      [1,256] -conv7/pool4-> [8,64] -conv5/pool4-> [16,16] -conv3-> [32,16] -GAP-> [32] -> [4]
    Receptive field of one conv3 output is ~70 samples (~1.7 periods of the slowest shaft),
    enough to see 1x vs 2x harmonics.
    """

    def __init__(self, n_classes: int = len(CLASSES)):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 8, kernel_size=7, padding=3), nn.BatchNorm1d(8), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(8, 16, kernel_size=5, padding=2), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(16, 32, kernel_size=3, padding=1), nn.BatchNorm1d(32), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Linear(32, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x).flatten(1))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
