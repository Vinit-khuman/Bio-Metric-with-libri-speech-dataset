"""
TDNN x-vector (Snyder et al. 2018)
Five frame-level Time-Delay Neural Network layers with increasing dilation
capture temporal context, followed by statistics pooling and two dense
segment-level layers to produce a fixed-length speaker embedding.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TDNNLayer(nn.Module):
    """Dilated 1-D convolution implementing one TDNN layer."""
    def __init__(self, in_ch, out_ch, kernel, dilation):
        super().__init__()
        pad = dilation * (kernel - 1) // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel, dilation=dilation, padding=pad),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class StatsPool(nn.Module):
    """Mean + standard deviation pooling → (B, 2C)."""
    def forward(self, x):               # (B, C, T)
        return torch.cat([x.mean(dim=-1), x.std(dim=-1)], dim=1)


class TDNN_Xvector(nn.Module):
    """
    TDNN x-vector network.
    Input: (B, 1, n_mels, T) → squeeze → (B, n_mels, T)
    """
    def __init__(self, n_mels: int, emb_dim: int, n_classes: int):
        super().__init__()
        self.frame = nn.Sequential(
            TDNNLayer(n_mels,  512, 5, dilation=1),
            TDNNLayer(512,     512, 3, dilation=2),
            TDNNLayer(512,     512, 3, dilation=3),
            TDNNLayer(512,     512, 1, dilation=1),
            TDNNLayer(512,    1500, 1, dilation=1),
        )
        self.pool = StatsPool()             # → (B, 3000)
        self.seg  = nn.Sequential(
            nn.Linear(3000, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, emb_dim),
            nn.BatchNorm1d(emb_dim),
            nn.ReLU(inplace=True),
        )
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(emb_dim, n_classes)

    def forward(self, x):
        x = x.squeeze(1)
        x = self.frame(x)
        x = self.drop(self.seg(self.pool(x)))
        return self.head(x)

    def get_embedding(self, x):
        x = x.squeeze(1)
        x = self.frame(x)
        return F.normalize(self.seg(self.pool(x)), dim=-1)
