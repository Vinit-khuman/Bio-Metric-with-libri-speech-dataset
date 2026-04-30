"""
ResNet34-SE
2-D CNN treating the mel-spectrogram as an image,
with Squeeze-Excitation blocks after each residual block.
Architecture: stem → [3, 4, 6, 3] residual stages → GAP → embedding → classifier.
"""

import torch.nn as nn
import torch.nn.functional as F
from .shared import SEBlock2D


class ResBlock2D(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.se  = SEBlock2D(out_ch)
        self.res = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
            nn.BatchNorm2d(out_ch),
        ) if (in_ch != out_ch or stride != 1) else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.se(self.conv(x)) + self.res(x))


def _make_stage(in_ch, out_ch, n_blocks, stride):
    layers = [ResBlock2D(in_ch, out_ch, stride=stride)]
    for _ in range(1, n_blocks):
        layers.append(ResBlock2D(out_ch, out_ch))
    return nn.Sequential(*layers)


class ResNet34_SE(nn.Module):
    """
    ResNet-34 with Squeeze-Excitation — 2-D mel-spectrogram as image.
    Input: (B, 1, n_mels, T)
    """
    def __init__(self, n_mels: int, emb_dim: int, n_classes: int):
        super().__init__()
        self.stem   = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
        )
        self.stage1 = _make_stage(32,  64,  3, stride=1)
        self.stage2 = _make_stage(64,  128, 4, stride=2)
        self.stage3 = _make_stage(128, 256, 6, stride=2)
        self.stage4 = _make_stage(256, 512, 3, stride=2)
        self.pool   = nn.AdaptiveAvgPool2d(1)
        self.fc     = nn.Linear(512, emb_dim)
        self.bn     = nn.BatchNorm1d(emb_dim)
        self.drop   = nn.Dropout(0.2)
        self.head   = nn.Linear(emb_dim, n_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x);  x = self.stage2(x)
        x = self.stage3(x);  x = self.stage4(x)
        x = self.pool(x).flatten(1)
        x = self.drop(self.bn(self.fc(x)))
        return self.head(x)

    def get_embedding(self, x):
        x = self.stem(x)
        for s in [self.stage1, self.stage2, self.stage3, self.stage4]:
            x = s(x)
        return F.normalize(self.bn(self.fc(self.pool(x).flatten(1))), dim=-1)
