"""
retinex_net.py – RetinexNet architecture for low-light image enhancement.

Based on the Retinex theory: Image = Reflectance × Illumination
    - DecomNet:  Decomposes an image into reflectance (R) and illumination (I).
    - RelightNet: Adjusts the illumination map to produce a well-lit result.
    - Final output: R_low * I_adjusted

Reference:
    Wei et al., "Deep Retinex Decomposition for Low-Light Enhancement", BMVC 2018.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DecomNet(nn.Module):
    """
    Decomposition Network – splits an image into reflectance and illumination.

    Input:  (B, 3, H, W)  –  RGB image
    Output: reflectance (B, 3, H, W), illumination (B, 1, H, W)
    """

    def __init__(self, num_filters: int = 64, num_layers: int = 5):
        super().__init__()

        layers = []
        # First layer: 3 input channels (RGB) + 1 max-channel = 4
        layers.append(nn.Conv2d(4, num_filters, 3, padding=1))
        layers.append(nn.ReLU(inplace=True))

        # Middle layers
        for _ in range(num_layers - 2):
            layers.append(nn.Conv2d(num_filters, num_filters, 3, padding=1))
            layers.append(nn.ReLU(inplace=True))

        self.feature_extractor = nn.Sequential(*layers)

        # Output heads
        self.reflectance_head = nn.Sequential(
            nn.Conv2d(num_filters, 3, 3, padding=1),
            nn.Sigmoid(),
        )
        self.illumination_head = nn.Sequential(
            nn.Conv2d(num_filters, 1, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, image: torch.Tensor):
        """
        Args:
            image: (B, 3, H, W) tensor in [0, 1].

        Returns:
            reflectance:   (B, 3, H, W) in [0, 1]
            illumination:  (B, 1, H, W) in [0, 1]
        """
        # Concatenate max-channel as a structural prior
        max_channel, _ = torch.max(image, dim=1, keepdim=True)
        x = torch.cat([image, max_channel], dim=1)  # (B, 4, H, W)

        features = self.feature_extractor(x)

        reflectance = self.reflectance_head(features)
        illumination = self.illumination_head(features)

        return reflectance, illumination


class RelightNet(nn.Module):
    """
    Relighting Network – adjusts the illumination map to produce well-lit output.

    Input:  illumination (B, 1, H, W), reflectance (B, 3, H, W)
    Output: adjusted illumination (B, 1, H, W)
    """

    def __init__(self, num_filters: int = 64):
        super().__init__()

        # Multi-scale feature extraction
        self.conv1 = nn.Conv2d(4, num_filters, 3, padding=1)  # 1 illu + 3 reflect
        self.conv2 = nn.Conv2d(num_filters, num_filters, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(num_filters, num_filters, 3, stride=2, padding=1)

        # Deconvolution for upsampling
        self.deconv1 = nn.ConvTranspose2d(num_filters, num_filters, 3, stride=2, padding=1, output_padding=1)
        self.deconv2 = nn.ConvTranspose2d(num_filters, num_filters, 3, stride=2, padding=1, output_padding=1)

        self.fusion = nn.Conv2d(num_filters * 3, num_filters, 1)
        self.output = nn.Sequential(
            nn.Conv2d(num_filters, 1, 3, padding=1),
            nn.Sigmoid(),
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, illumination: torch.Tensor, reflectance: torch.Tensor):
        """
        Args:
            illumination: (B, 1, H, W) from DecomNet.
            reflectance:  (B, 3, H, W) from DecomNet.

        Returns:
            adjusted_illumination: (B, 1, H, W) in [0, 1].
        """
        x = torch.cat([illumination, reflectance], dim=1)  # (B, 4, H, W)

        conv1_out = self.relu(self.conv1(x))
        conv2_out = self.relu(self.conv2(conv1_out))
        conv3_out = self.relu(self.conv3(conv2_out))

        # Upsample back
        up1 = self.relu(self.deconv1(conv3_out))
        # Handle potential size mismatch
        if up1.shape[2:] != conv2_out.shape[2:]:
            up1 = F.interpolate(up1, size=conv2_out.shape[2:], mode="bilinear", align_corners=False)

        up2 = self.relu(self.deconv2(up1))
        if up2.shape[2:] != conv1_out.shape[2:]:
            up2 = F.interpolate(up2, size=conv1_out.shape[2:], mode="bilinear", align_corners=False)

        # Multi-scale fusion
        fused = torch.cat([conv1_out, up2, F.interpolate(up1, size=conv1_out.shape[2:], mode="bilinear", align_corners=False)], dim=1)
        fused = self.relu(self.fusion(fused))

        return self.output(fused)


class RetinexNet(nn.Module):
    """
    Full RetinexNet pipeline: DecomNet + RelightNet.

    Usage:
        model = RetinexNet()
        enhanced = model(low_light_image)

    During training, you also need the decomposition of the normal-light image
    to compute the losses – call decompose() separately.
    """

    def __init__(self, decom_filters: int = 64, relight_filters: int = 64):
        super().__init__()
        self.decom_net = DecomNet(num_filters=decom_filters)
        self.relight_net = RelightNet(num_filters=relight_filters)

    def decompose(self, image: torch.Tensor):
        """Decompose image into reflectance and illumination."""
        return self.decom_net(image)

    def forward(self, low_image: torch.Tensor) -> torch.Tensor:
        """
        End-to-end enhancement: decompose low-light image, relight, reconstruct.

        Args:
            low_image: (B, 3, H, W) low-light image in [0, 1].

        Returns:
            enhanced: (B, 3, H, W) enhanced image in [0, 1].
        """
        # Step 1: Decompose
        R_low, I_low = self.decom_net(low_image)

        # Step 2: Adjust illumination
        I_adjusted = self.relight_net(I_low, R_low)

        # Step 3: Reconstruct: enhanced = R_low * I_adjusted
        enhanced = R_low * I_adjusted

        return torch.clamp(enhanced, 0.0, 1.0)

    def forward_with_decomposition(self, low_image: torch.Tensor):
        """
        Forward pass returning all intermediate results for loss computation.

        Returns:
            enhanced, R_low, I_low, I_adjusted
        """
        R_low, I_low = self.decom_net(low_image)
        I_adjusted = self.relight_net(I_low, R_low)
        enhanced = torch.clamp(R_low * I_adjusted, 0.0, 1.0)
        return enhanced, R_low, I_low, I_adjusted

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    model = RetinexNet()
    dummy = torch.randn(1, 3, 256, 256).clamp(0, 1)
    enhanced = model(dummy)
    print(f"Input shape:  {dummy.shape}")
    print(f"Output shape: {enhanced.shape}")
    print(f"Parameters:   {model.count_parameters():,}")

