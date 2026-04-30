"""
ECAPA-TDNN — INTERSPEECH 2020
Multi-scale Res2Net TDNN blocks + Squeeze-Excitation +
Attentive Statistics Pooling for speaker recognition.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .shared import SEBlock1D


class Res2Block(nn.Module):
    """SE-enhanced Res2Net TDNN block with hierarchical multi-scale connections."""
    def __init__(self, in_ch: int, out_ch: int, kernel: int, dilation: int, scale: int = 8):
        super().__init__()
        assert out_ch % scale == 0
        self.scale = scale
        self.width = out_ch // scale

        self.conv1 = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, 1), nn.BatchNorm1d(out_ch), nn.ReLU(inplace=True)
        )
        pad = dilation * (kernel - 1) // 2
        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(self.width, self.width, kernel, dilation=dilation, padding=pad),
                nn.BatchNorm1d(self.width),
                nn.ReLU(inplace=True),
            )
            for _ in range(scale - 1)
        ])
        self.conv3 = nn.Sequential(nn.Conv1d(out_ch, out_ch, 1), nn.BatchNorm1d(out_ch))
        self.se    = SEBlock1D(out_ch, reduction=8)
        self.res   = nn.Sequential(nn.Conv1d(in_ch, out_ch, 1), nn.BatchNorm1d(out_ch)) \
                     if in_ch != out_ch else nn.Identity()
        self.act   = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = self.res(x)
        x        = self.conv1(x)
        chunks   = torch.chunk(x, self.scale, dim=1)
        out, prev = [], None
        for i, conv in enumerate(self.convs):
            xi   = chunks[i] if prev is None else chunks[i] + prev
            prev = conv(xi)
            out.append(prev)
        out.append(chunks[-1])
        x = self.conv3(torch.cat(out, dim=1))
        x = self.se(x)
        return self.act(x + residual)


class AttentiveStatsPool(nn.Module):
    """Attention-weighted mean + std pooling → (B, 2C)."""
    def __init__(self, in_ch: int, attn_ch: int = 128):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv1d(in_ch, attn_ch, 1), nn.Tanh(), nn.Conv1d(attn_ch, in_ch, 1)
        )

    def forward(self, x):                           # (B, C, T)
        w    = F.softmax(self.attn(x), dim=-1)
        mean = (x * w).sum(dim=-1)
        std  = (w * (x - mean.unsqueeze(-1)).pow(2)).sum(dim=-1).clamp(min=1e-9).sqrt()
        return torch.cat([mean, std], dim=1)        # (B, 2C)


class ECAPA_TDNN(nn.Module):
    """
    ECAPA-TDNN (INTERSPEECH 2020).
    Input : (B, 1, n_mels, T) → squeeze → (B, n_mels, T)
    """
    def __init__(self, n_mels: int, channels: int, emb_dim: int, n_classes: int):
        super().__init__()
        C          = channels
        self.stem  = nn.Sequential(nn.Conv1d(n_mels, C, 5, padding=2), nn.BatchNorm1d(C), nn.ReLU(inplace=True))
        self.b1    = Res2Block(C, C, 3, dilation=2)
        self.b2    = Res2Block(C, C, 3, dilation=3)
        self.b3    = Res2Block(C, C, 3, dilation=4)
        self.mfa   = nn.Sequential(nn.Conv1d(C * 3, C * 3, 1), nn.ReLU(inplace=True))
        self.pool  = AttentiveStatsPool(C * 3, attn_ch=128)
        self.bn1   = nn.BatchNorm1d(C * 6)
        self.fc    = nn.Linear(C * 6, emb_dim)
        self.bn2   = nn.BatchNorm1d(emb_dim)
        self.drop  = nn.Dropout(0.2)
        self.head  = nn.Linear(emb_dim, n_classes)

    def forward(self, x):
        x  = x.squeeze(1)
        x  = self.stem(x)
        x1 = self.b1(x);  x2 = self.b2(x1);  x3 = self.b3(x2)
        x  = self.mfa(torch.cat([x1, x2, x3], dim=1))
        x  = self.bn1(self.pool(x))
        x  = self.drop(self.bn2(self.fc(x)))
        return self.head(x)

    def get_embedding(self, x):
        x  = x.squeeze(1)
        x  = self.stem(x)
        x1 = self.b1(x);  x2 = self.b2(x1);  x3 = self.b3(x2)
        x  = self.mfa(torch.cat([x1, x2, x3], dim=1))
        x  = self.bn1(self.pool(x))
        return F.normalize(self.bn2(self.fc(x)), dim=-1)
