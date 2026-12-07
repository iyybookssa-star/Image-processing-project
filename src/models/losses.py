"""
losses.py – Loss functions for training low-light enhancement models.

Provides:
    - L1Loss / MSELoss (reconstruction)
    - SSIMLoss (structural similarity)
    - PerceptualLoss (VGG-based feature matching)
    - SmoothnessLoss (illumination map regularization)
    - CombinedLoss (weighted sum of the above)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


# ---------------------------------------------------------------------------
# SSIM Loss
# ---------------------------------------------------------------------------

def _gaussian_kernel(window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Create a 1D Gaussian kernel."""
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g /= g.sum()
    return g


def _create_window(window_size: int, channels: int) -> torch.Tensor:
    """Create a 2D Gaussian window for SSIM computation."""
    kernel_1d = _gaussian_kernel(window_size)
    kernel_2d = kernel_1d.unsqueeze(1) @ kernel_1d.unsqueeze(0)
    window = kernel_2d.unsqueeze(0).unsqueeze(0).expand(channels, 1, -1, -1).contiguous()
    return window


class SSIMLoss(nn.Module):
    """
    Structural Similarity Index Loss: 1 - SSIM(pred, target).

    Minimizing this loss maximizes SSIM.
    """

    def __init__(self, window_size: int = 11, channels: int = 3):
        super().__init__()
        self.window_size = window_size
        self.channels = channels
        self.register_buffer("window", _create_window(window_size, channels))

    def _ssim(
        self, pred: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        # Stabilization constants from Wang et al. (IEEE TIP 2004) for [0, 1] pixel range
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        # Compute local means using depthwise Gaussian convolution per RGB channel
        mu_pred = F.conv2d(pred, self.window, padding=self.window_size // 2, groups=self.channels)
        mu_target = F.conv2d(target, self.window, padding=self.window_size // 2, groups=self.channels)

        mu_pred_sq = mu_pred ** 2
        mu_target_sq = mu_target ** 2
        mu_cross = mu_pred * mu_target

        # Compute local variances and covariance: Var(X) = E[X^2] - E[X]^2
        sigma_pred_sq = F.conv2d(pred ** 2, self.window, padding=self.window_size // 2, groups=self.channels) - mu_pred_sq
        sigma_target_sq = F.conv2d(target ** 2, self.window, padding=self.window_size // 2, groups=self.channels) - mu_target_sq
        sigma_cross = F.conv2d(pred * target, self.window, padding=self.window_size // 2, groups=self.channels) - mu_cross

        # Combine luminance, contrast, and structure similarity terms
        ssim_map = ((2 * mu_cross + C1) * (2 * sigma_cross + C2)) / (
            (mu_pred_sq + mu_target_sq + C1) * (sigma_pred_sq + sigma_target_sq + C2)
        )

        return ssim_map.mean()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return 1.0 - self._ssim(pred, target)


# ---------------------------------------------------------------------------
# Perceptual Loss (VGG-based)
# ---------------------------------------------------------------------------

class PerceptualLoss(nn.Module):
    """
    VGG-16 perceptual loss: L1 distance in feature space.

    Extracts features from layers relu1_2, relu2_2, relu3_3, relu4_3.
    """

    def __init__(self):
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
        features = vgg.features

        # Feature extraction at specific layers
        self.slice1 = nn.Sequential(*list(features[:4]))    # relu1_2
        self.slice2 = nn.Sequential(*list(features[4:9]))   # relu2_2
        self.slice3 = nn.Sequential(*list(features[9:16]))  # relu3_3
        self.slice4 = nn.Sequential(*list(features[16:23])) # relu4_3

        # Freeze VGG weights
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = 0.0

        # Slice 1
        pred_feat = self.slice1(pred)
        target_feat = self.slice1(target)
        loss += F.l1_loss(pred_feat, target_feat)

        # Slice 2
        pred_feat = self.slice2(pred_feat)
        target_feat = self.slice2(target_feat)
        loss += F.l1_loss(pred_feat, target_feat)

        # Slice 3
        pred_feat = self.slice3(pred_feat)
        target_feat = self.slice3(target_feat)
        loss += F.l1_loss(pred_feat, target_feat)

        # Slice 4
        pred_feat = self.slice4(pred_feat)
        target_feat = self.slice4(target_feat)
        loss += F.l1_loss(pred_feat, target_feat)

        return loss


# ---------------------------------------------------------------------------
# Smoothness Loss (for illumination maps)
# ---------------------------------------------------------------------------

class SmoothnessLoss(nn.Module):
    """
    Total Variation loss on illumination maps to encourage spatial smoothness.

    L_smooth = |∇I_x| * exp(-λ|∇R_x|) + |∇I_y| * exp(-λ|∇R_y|)
    """

    def __init__(self, weight_lambda: float = 10.0):
        super().__init__()
        self.weight_lambda = weight_lambda

    def forward(
        self, illumination: torch.Tensor, reflectance: torch.Tensor
    ) -> torch.Tensor:
        # Gradients of illumination
        i_dx = torch.abs(illumination[:, :, :, :-1] - illumination[:, :, :, 1:])
        i_dy = torch.abs(illumination[:, :, :-1, :] - illumination[:, :, 1:, :])

        # Gradients of reflectance (edge-aware weighting)
        r_dx = torch.abs(reflectance[:, :, :, :-1] - reflectance[:, :, :, 1:])
        r_dy = torch.abs(reflectance[:, :, :-1, :] - reflectance[:, :, 1:, :])

        # Average reflectance gradient across channels
        r_dx = r_dx.mean(dim=1, keepdim=True)
        r_dy = r_dy.mean(dim=1, keepdim=True)

        loss_x = (i_dx * torch.exp(-self.weight_lambda * r_dx)).mean()
        loss_y = (i_dy * torch.exp(-self.weight_lambda * r_dy)).mean()

        return loss_x + loss_y


# ---------------------------------------------------------------------------
# Combined Loss
# ---------------------------------------------------------------------------

class CombinedLoss(nn.Module):
    """
    Weighted combination of reconstruction, SSIM, perceptual, and smoothness losses.

    Args:
        reconstruction: "l1" or "mse".
        recon_weight: Weight for reconstruction loss.
        ssim_weight: Weight for SSIM loss.
        perceptual_weight: Weight for perceptual loss (0 to disable).
        smoothness_weight: Weight for smoothness loss (0 to disable).
    """

    def __init__(
        self,
        reconstruction: str = "l1",
        recon_weight: float = 1.0,
        ssim_weight: float = 0.5,
        perceptual_weight: float = 0.0,
        smoothness_weight: float = 0.0,
    ):
        super().__init__()

        self.recon_weight = recon_weight
        self.ssim_weight = ssim_weight
        self.perceptual_weight = perceptual_weight
        self.smoothness_weight = smoothness_weight

        # Reconstruction
        if reconstruction == "l1":
            self.recon_loss = nn.L1Loss()
        elif reconstruction == "mse":
            self.recon_loss = nn.MSELoss()
        else:
            raise ValueError(f"Unknown reconstruction loss: {reconstruction}")

        # SSIM
        self.ssim_loss = SSIMLoss() if ssim_weight > 0 else None

        # Perceptual
        self.perceptual_loss = PerceptualLoss() if perceptual_weight > 0 else None

        # Smoothness
        self.smoothness_loss = SmoothnessLoss() if smoothness_weight > 0 else None

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        illumination: torch.Tensor = None,
        reflectance: torch.Tensor = None,
    ) -> dict:
        """
        Compute weighted loss.

        Returns:
            dict with "total", "reconstruction", "ssim", "perceptual", "smoothness".
        """
        losses = {}

        # Reconstruction
        losses["reconstruction"] = self.recon_loss(pred, target) * self.recon_weight

        # SSIM
        if self.ssim_loss is not None:
            losses["ssim"] = self.ssim_loss(pred, target) * self.ssim_weight
        else:
            losses["ssim"] = torch.tensor(0.0, device=pred.device)

        # Perceptual
        if self.perceptual_loss is not None:
            losses["perceptual"] = self.perceptual_loss(pred, target) * self.perceptual_weight
        else:
            losses["perceptual"] = torch.tensor(0.0, device=pred.device)

        # Smoothness (requires illumination and reflectance maps)
        if self.smoothness_loss is not None and illumination is not None and reflectance is not None:
            losses["smoothness"] = self.smoothness_loss(illumination, reflectance) * self.smoothness_weight
        else:
            losses["smoothness"] = torch.tensor(0.0, device=pred.device)

        losses["total"] = sum(losses.values())
        return losses

