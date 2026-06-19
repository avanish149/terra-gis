"""
models/deep_learning/unet.py

PyTorch U-Net for pixel-wise land-cover semantic segmentation.
Architecture: encoder-decoder with skip connections, configurable depth.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class DoubleConv(nn.Module):
    """Two consecutive Conv → BN → ReLU blocks (U-Net basic unit)."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    """MaxPool2d then DoubleConv (encoder step)."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.down = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_ch, out_ch, dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(x)


class Up(nn.Module):
    """Bilinear upsample then DoubleConv (decoder step) with skip connection."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = DoubleConv(in_ch, out_ch, dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Pad if spatial dimensions differ due to odd input sizes
        diff_h = skip.size(2) - x.size(2)
        diff_w = skip.size(3) - x.size(3)
        x = F.pad(x, [diff_w // 2, diff_w - diff_w // 2,
                       diff_h // 2, diff_h - diff_h // 2])
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


# ---------------------------------------------------------------------------
# U-Net
# ---------------------------------------------------------------------------

class UNet(nn.Module):
    """
    Configurable U-Net for multi-class semantic segmentation.

    Parameters
    ----------
    in_channels     : number of input bands (e.g. 14 = 10 S2 + 4 indices)
    num_classes     : number of output classes
    encoder_channels: list of feature channels for each encoder depth level
    dropout         : spatial dropout probability applied inside DoubleConv
    """

    def __init__(
        self,
        in_channels: int = 14,
        num_classes: int = 7,
        encoder_channels: list[int] | None = None,
        dropout: float = 0.3,
    ):
        super().__init__()
        if encoder_channels is None:
            encoder_channels = [64, 128, 256, 512]

        depths = encoder_channels                      # e.g. [64, 128, 256, 512]
        bottle  = depths[-1] * 2                       # bottleneck: 1024

        # ── Encoder ──────────────────────────────────────────────────
        self.inc    = DoubleConv(in_channels, depths[0], dropout)
        self.downs  = nn.ModuleList()
        prev = depths[0]
        for d in depths[1:]:
            self.downs.append(Down(prev, d, dropout))
            prev = d
        self.bridge = Down(prev, bottle, dropout)      # bottleneck

        # ── Decoder ──────────────────────────────────────────────────
        self.ups = nn.ModuleList()
        # First up-block combines bottleneck + deepest encoder skip
        up_in = bottle + depths[-1]
        self.ups.append(Up(up_in, depths[-1], dropout))
        for i in range(len(depths) - 2, -1, -1):
            up_in = depths[i + 1] + depths[i]
            self.ups.append(Up(up_in, depths[i], dropout))

        self.out_conv = nn.Conv2d(depths[0], num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        skips = [self.inc(x)]
        for down in self.downs:
            skips.append(down(skips[-1]))
        x = self.bridge(skips[-1])

        # Decoder (reverse order of skips)
        for i, up in enumerate(self.ups):
            x = up(x, skips[-(i + 1)])

        return self.out_conv(x)

    # ------------------------------------------------------------------
    @property
    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_unet(cfg: dict) -> UNet:
    """Construct a UNet from the project config."""
    u_cfg = cfg["unet"]
    model = UNet(
        in_channels     = u_cfg["in_channels"],
        num_classes     = u_cfg["num_classes"],
        encoder_channels= u_cfg["encoder_channels"],
        dropout         = u_cfg["dropout"],
    )
    return model
