"""U-Net (Ronneberger et al., 2015) implemented from scratch in PyTorch.

Deviations from the original, chosen for training stability on modern hardware:
'same' padding (output size == input size, so tiles stitch without cropping) and
batch normalisation after each convolution. Dropout sits at the end of the
contracting path as in the paper.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, in_ch=3, n_classes=2, base=64, depth=4, dropout=0.5):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.downs = nn.ModuleList([DoubleConv(in_ch, ch[0])] + [DoubleConv(ch[i], ch[i + 1]) for i in range(depth)])
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.ups = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))])
        self.up_convs = nn.ModuleList([DoubleConv(ch[i] * 2, ch[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(ch[0], n_classes, 1)
        self.depth = depth
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255)

    def forward(self, x):
        """x: uint8-range float tensor (B,3,H,W); H, W are padded to a multiple of 2**depth."""
        h, w = x.shape[-2:]
        m = 2 ** self.depth
        ph, pw = (m - h % m) % m, (m - w % m) % m
        x = (x - self.mean) / self.std
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        skips = []
        for i, d in enumerate(self.downs):
            x = d(x)
            if i < self.depth:
                skips.append(x)
                x = F.max_pool2d(x, 2)
        x = self.drop(x)
        for up, conv, s in zip(self.ups, self.up_convs, reversed(skips)):
            x = conv(torch.cat([up(x), s], 1))
        return self.head(x)[..., :h, :w]


def count_params(model):
    return sum(p.numel() for p in model.parameters())
