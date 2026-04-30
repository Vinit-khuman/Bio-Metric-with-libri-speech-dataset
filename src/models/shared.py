"""Shared building blocks reused across all models."""

import torch
import torch.nn as nn


class SEBlock1D(nn.Module):
    """Squeeze-Excitation over the channel axis for 1-D sequences."""
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):           # (B, C, T)
        return x * self.fc(x).unsqueeze(-1)


class SEBlock2D(nn.Module):
    """Squeeze-Excitation over the channel axis for 2-D feature maps."""
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, max(channels // reduction, 8)),
            nn.ReLU(inplace=True),
            nn.Linear(max(channels // reduction, 8), channels),
            nn.Sigmoid(),
        )

    def forward(self, x):           # (B, C, H, W)
        return x * self.fc(x).view(x.size(0), x.size(1), 1, 1)
