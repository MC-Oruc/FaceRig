"""Small MLP used to map face-rig parameters to blendshape values."""

from __future__ import annotations

import torch
from torch import nn


class FaceRigMLP(nn.Module):
    """35 -> 64 -> 64 -> 24 MLP with sigmoid blendshape output."""

    def __init__(self, input_size: int = 35, hidden_size: int = 64, output_size: int = 24) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, output_size),
            nn.Sigmoid(),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values)
