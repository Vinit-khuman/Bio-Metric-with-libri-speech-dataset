"""
CNN-BiLSTM with Self-Attention
Hybrid architecture:
  • 2-D CNN frontend extracts local spectro-temporal features
  • 2-layer Bidirectional LSTM captures long-range temporal dependencies
  • Learned self-attention pool collapses the time axis
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttnPool(nn.Module):
    """Softmax attention weights over T → weighted sum → (B, H)."""
    def __init__(self, hidden: int):
        super().__init__()
        self.attn = nn.Linear(hidden, 1)

    def forward(self, x):               # (B, T, H)
        w = F.softmax(self.attn(x), dim=1)
        return (w * x).sum(dim=1)


class CNN_BiLSTM_Attention(nn.Module):
    """
    CNN-BiLSTM with Self-Attention.
    Input: (B, 1, n_mels, T)
    """
    def __init__(self, n_mels: int, emb_dim: int, n_classes: int):
        super().__init__()

        def cnn_block(ci, co, stride=1):
            return nn.Sequential(
                nn.Conv2d(ci, co, 3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(co),
                nn.ReLU(inplace=True),
            )

        self.cnn = nn.Sequential(
            cnn_block(1,   32),
            cnn_block(32,  64),
            cnn_block(64,  128, stride=(2, 1)),   # halve freq dim
            cnn_block(128, 256, stride=(2, 1)),   # halve again
        )
        lstm_in  = 256 * (n_mels // 4)
        self.lstm = nn.LSTM(
            input_size    = lstm_in,
            hidden_size   = 512,
            num_layers    = 2,
            batch_first   = True,
            bidirectional = True,
            dropout       = 0.3,
        )
        self.pool = SelfAttnPool(1024)
        self.fc   = nn.Linear(1024, emb_dim)
        self.bn   = nn.BatchNorm1d(emb_dim)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(emb_dim, n_classes)

    def forward(self, x):
        x = self.cnn(x)
        B, C, F_, T = x.shape
        x = x.permute(0, 3, 1, 2).reshape(B, T, C * F_)
        x, _ = self.lstm(x)
        x = self.drop(self.bn(self.fc(self.pool(x))))
        return self.head(x)

    def get_embedding(self, x):
        x = self.cnn(x)
        B, C, F_, T = x.shape
        x = x.permute(0, 3, 1, 2).reshape(B, T, C * F_)
        x, _ = self.lstm(x)
        return F.normalize(self.bn(self.fc(self.pool(x))), dim=-1)
