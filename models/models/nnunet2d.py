"""A 2D nnU-Net-style architecture for the DIAS ablation study.

This module intentionally contains only the network. Dataset construction,
augmentation, loss, optimizer, scheduler, and trainer remain shared with the
other full-supervision experiments.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvNormNonlin(nn.Module):
    """The convolution--InstanceNorm--LeakyReLU block used by nnU-Net."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_channels, affine=True),
            nn.LeakyReLU(negative_slope=1e-2, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class StackedConvBlocks(nn.Module):
    """Two nnU-Net-style convolution blocks, optionally starting with stride 2."""

    def __init__(self, in_channels, out_channels, first_stride=1):
        super().__init__()
        layers = []
        if first_stride != 1:
            layers.append(
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=3, stride=first_stride,
                    padding=1, bias=False,
                )
            )
            layers.extend([
                nn.InstanceNorm2d(out_channels, affine=True),
                nn.LeakyReLU(negative_slope=1e-2, inplace=True),
                ConvNormNonlin(out_channels, out_channels),
            ])
        else:
            layers.extend([
                ConvNormNonlin(in_channels, out_channels),
                ConvNormNonlin(out_channels, out_channels),
            ])
        self.blocks = nn.Sequential(*layers)

    def forward(self, x):
        return self.blocks(x)


class nnUNet2D(nn.Module):
    """Five-stage 2D nnU-Net-style encoder-decoder for binary DSA segmentation."""

    def __init__(self, in_channels=1, num_classes=2, features=(32, 64, 128, 256, 320)):
        super().__init__()
        self.encoder = nn.ModuleList()
        previous_channels = in_channels
        for stage, channels in enumerate(features):
            self.encoder.append(
                StackedConvBlocks(previous_channels, channels, first_stride=1 if stage == 0 else 2)
            )
            previous_channels = channels

        self.upconvs = nn.ModuleList()
        self.decoder = nn.ModuleList()
        for stage in range(len(features) - 1, 0, -1):
            self.upconvs.append(
                nn.ConvTranspose2d(features[stage], features[stage - 1], kernel_size=2, stride=2)
            )
            self.decoder.append(StackedConvBlocks(features[stage - 1] * 2, features[stage - 1]))

        self.segmentation_head = nn.Conv2d(features[0], num_classes, kernel_size=1)

    def forward(self, x):
        skips = []
        for block in self.encoder:
            x = block(x)
            skips.append(x)

        x = skips.pop()
        for upconv, block in zip(self.upconvs, self.decoder):
            x = upconv(x)
            skip = skips.pop()
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat((skip, x), dim=1))
        return self.segmentation_head(x)
