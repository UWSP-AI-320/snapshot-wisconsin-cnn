"""CNN models. Owner: Model lead.

One class covers B0, A1 and A2:
  B0: CNN(num_classes, blocks=4)                  channels 32, 64, 128, 256
  A1: CNN(num_classes, blocks=3)                  channels 32, 64, 128
      CNN(num_classes, blocks=6)                  channels 32, 64, 128, 256, 256, 256
  A2: CNN(num_classes, blocks=6, residual=True)   same channels, with skip connections

Block = [3x3 conv, BN, ReLU] x2, then 2x2 max-pool.
Channels double each block and are capped at MAX_CHANNELS (256), so the
6-block model is deeper without becoming much wider. State this in Methods.

Residual block (A2): the block input, passed through a 1x1 conv + BN when
the channel count changes, is added to the output of the second conv+BN,
then ReLU, then max-pool. Everything else is identical to the plain block,
so A2 vs. A1 (6 blocks) isolates the effect of the skip connections.
"""

import torch.nn as nn

from .config import Config

MAX_CHANNELS = 256


def channel_plan(blocks: int, base_channels: int = 32) -> list[int]:
    return [min(base_channels * 2 ** i, MAX_CHANNELS) for i in range(blocks)]


class ConvBlock(nn.Module):
    """[conv3x3, BN, ReLU] x2 -> maxpool 2x2, with optional skip connection."""

    def __init__(self, in_ch: int, out_ch: int, residual: bool = False):
        super().__init__()
        self.residual = residual
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(2)
        if residual and in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch))
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.residual:
            out = out + self.shortcut(x)
        return self.pool(self.relu(out))


class CNN(nn.Module):
    """Stack of ConvBlocks -> global average pool -> dropout -> linear."""

    def __init__(self, num_classes: int, blocks: int = 4, residual: bool = False,
                 base_channels: int = 32, dropout: float = 0.3):
        super().__init__()
        chans = channel_plan(blocks, base_channels)
        layers, in_ch = [], 3
        for out_ch in chans:
            layers.append(ConvBlock(in_ch, out_ch, residual))
            in_ch = out_ch
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(in_ch, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        x = self.pool(self.features(x)).flatten(1)
        return self.classifier(self.dropout(x))


def build_model(cfg: Config, num_classes: int) -> CNN:
    return CNN(num_classes, blocks=cfg.blocks, residual=cfg.residual,
               base_channels=cfg.base_channels, dropout=cfg.dropout)


def count_parameters(model: nn.Module) -> int:
    """Report in the ablation table: deeper models differ in size."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
