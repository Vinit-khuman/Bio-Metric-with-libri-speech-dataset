"""
Conformer (Gulati et al. 2020)
Conv + Multi-Head Self-Attention hybrid.
Each ConformerBlock combines:
  • Feed-Forward (pre)
  • Multi-Head Self-Attention
  • Depthwise-Separable Convolution module
  • Feed-Forward (post)
followed by mean pooling for speaker identification.
"""

import torch.nn as nn
import torch.nn.functional as F


class FeedForward(nn.Module):
    def __init__(self, d_model: int, expansion: int = 4, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * expansion),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * expansion, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + 0.5 * self.net(x)


class ConvModule(nn.Module):
    def __init__(self, d_model: int, kernel: int = 31, dropout: float = 0.1):
        super().__init__()
        assert kernel % 2 == 1
        self.ln   = nn.LayerNorm(d_model)
        self.pw1  = nn.Conv1d(d_model, d_model * 2, 1)
        self.dw   = nn.Conv1d(d_model, d_model, kernel, padding=kernel // 2, groups=d_model)
        self.bn   = nn.BatchNorm1d(d_model)
        self.pw2  = nn.Conv1d(d_model, d_model, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):               # (B, T, d)
        r = x
        x = self.ln(x).transpose(1, 2)
        x = F.glu(self.pw1(x), dim=1)
        x = F.silu(self.bn(self.dw(x)))
        x = self.drop(self.pw2(x))
        return r + x.transpose(1, 2)


class ConformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.ff1      = FeedForward(d_model, dropout=dropout)
        self.attn_ln  = nn.LayerNorm(d_model)
        self.attn     = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.attn_drop= nn.Dropout(dropout)
        self.conv     = ConvModule(d_model, dropout=dropout)
        self.ff2      = FeedForward(d_model, dropout=dropout)
        self.ln       = nn.LayerNorm(d_model)

    def forward(self, x):
        x   = self.ff1(x)
        r   = x
        x_  = self.attn_ln(x)
        x_, _ = self.attn(x_, x_, x_)
        x   = r + self.attn_drop(x_)
        x   = self.conv(x)
        x   = self.ff2(x)
        return self.ln(x)


class Conformer(nn.Module):
    """
    Conformer with mean pooling for speaker identification.
    Input: (B, 1, n_mels, T) → project → (B, T, d_model) → N blocks → pool → classify
    """
    def __init__(self, n_mels: int, d_model: int, n_heads: int, n_layers: int,
                 emb_dim: int, n_classes: int, dropout: float = 0.1):
        super().__init__()
        self.proj   = nn.Linear(n_mels, d_model)
        self.blocks = nn.ModuleList([
            ConformerBlock(d_model, n_heads, dropout) for _ in range(n_layers)
        ])
        self.ln     = nn.LayerNorm(d_model)
        self.fc     = nn.Linear(d_model, emb_dim)
        self.bn     = nn.BatchNorm1d(emb_dim)
        self.drop   = nn.Dropout(0.2)
        self.head   = nn.Linear(emb_dim, n_classes)

    def forward(self, x):
        x = x.squeeze(1).permute(0, 2, 1)      # (B, T, n_mels)
        x = self.proj(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln(x).mean(dim=1)
        x = self.drop(self.bn(self.fc(x)))
        return self.head(x)

    def get_embedding(self, x):
        x = x.squeeze(1).permute(0, 2, 1)
        x = self.proj(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln(x).mean(dim=1)
        return F.normalize(self.bn(self.fc(x)), dim=-1)
