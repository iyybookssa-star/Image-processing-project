"""
lightweight_unet.py – A small U-Net architecture for low-light image enhancement.

Architecture overview:
    Encoder: 4 downsampling blocks (Conv → BN → ReLU → Conv → BN → ReLU → MaxPool)
    Bottleneck: 2 convolutions
    Decoder: 4 upsampling blocks (Upsample → Concat skip → Conv → BN → ReLU × 2)
    Output: 1×1 convolution → Sigmoid (pixel values in [0, 1])

Optional channel attention (SE block) in decoder for better feature recalibration.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """Squeeze-and-Excitation channel attention block."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        # Squeeze spatial dimensions (H, W) -> 1x1, then excite channels via bottleneck MLP
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),                              # Global average pooling per channel
            nn.Flatten(),                                         # (B, C, 1, 1) -> (B, C)
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),                                         # Per-channel weights in [0, 1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Broadcast channel attention weights back to (B, C, 1, 1) and rescale features
        scale = self.fc(x).unsqueeze(-1).unsqueeze(-1)
        return x * scale


class ConvBlock(nn.Module):
    """Two successive Conv3×3 → BatchNorm → ReLU layers."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class LightweightUNet(nn.Module):
    """
    Lightweight U-Net for image-to-image translation (low-light → normal).

    Args:
        in_channels:  Number of input channels (3 for RGB).
        out_channels: Number of output channels (3 for RGB).
        base_filters: Number of filters in the first encoder level.
        depth:        Number of encoder/decoder levels.
        use_attention: Whether to use channel attention in the decoder.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_filters: int = 32,
        depth: int = 4,
        use_attention: bool = True,
    ):
        super().__init__()
        self.depth = depth
        self.use_attention = use_attention

        # ---- Encoder ----
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        ch_in = in_channels
        for i in range(depth):
            ch_out = base_filters * (2 ** i)
            self.encoders.append(ConvBlock(ch_in, ch_out))
            self.pools.append(nn.MaxPool2d(2))
            ch_in = ch_out

        # ---- Bottleneck ----
        bottleneck_ch = base_filters * (2 ** depth)
        self.bottleneck = ConvBlock(ch_in, bottleneck_ch)

        # ---- Decoder ----
        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.attentions = nn.ModuleList()
        ch_in = bottleneck_ch
        for i in range(depth - 1, -1, -1):
            ch_out = base_filters * (2 ** i)
            self.upconvs.append(
                nn.ConvTranspose2d(ch_in, ch_out, kernel_size=2, stride=2)
            )
            self.decoders.append(ConvBlock(ch_out * 2, ch_out))  # *2 for skip concat
            if use_attention:
                self.attentions.append(ChannelAttention(ch_out))
            ch_in = ch_out

        # ---- Output head ----
        self.head = nn.Sequential(
            nn.Conv2d(base_filters, out_channels, 1),
            nn.Sigmoid(),  # Output in [0, 1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Encoder path: extract multi-scale features and save skip connections
        skips = []
        for enc, pool in zip(self.encoders, self.pools):
            x = enc(x)
            skips.append(x)      # High-resolution features preserved for decoder
            x = pool(x)          # Halve spatial resolution (H/2, W/2)

        # 2. Bottleneck: capture global illumination context at lowest spatial scale
        x = self.bottleneck(x)

        # 3. Decoder path: upsample, fuse matching encoder skip, refine & apply SE attention
        for i, (upconv, dec) in enumerate(zip(self.upconvs, self.decoders)):
            x = upconv(x)
            skip = skips[-(i + 1)]

            # Align spatial size if input image had odd width or height
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)

            x = torch.cat([x, skip], dim=1)  # Concatenate along channel dimension
            x = dec(x)

            if self.use_attention:
                x = self.attentions[i](x)    # Recalibrate feature channels

        # 4. Project back to 3 RGB channels in [0, 1]
        return self.head(x)

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    model = LightweightUNet(in_channels=3, out_channels=3, base_filters=32, depth=4)
    dummy = torch.randn(1, 3, 256, 256)
    out = model(dummy)
    print(f"Input shape:  {dummy.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Parameters:   {model.count_parameters():,}")

