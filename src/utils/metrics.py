"""
metrics.py – Quantitative evaluation metrics for image enhancement.

Provides:
    - PSNR (Peak Signal-to-Noise Ratio)  – higher is better
    - SSIM (Structural Similarity Index) – higher is better
"""

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from typing import Dict


def compute_psnr(
    pred: np.ndarray, target: np.ndarray, data_range: float = 1.0
) -> float:
    """
    Compute PSNR between predicted and target images.

    Args:
        pred:   Predicted image (H, W, C) in [0, data_range].
        target: Ground truth image (H, W, C) in [0, data_range].
        data_range: Maximum pixel value (1.0 for float, 255 for uint8).

    Returns:
        PSNR value in dB.
    """
    # Clamp both images to valid [0, data_range] bounds before computing MSE/PSNR
    p = np.clip(pred, 0.0, data_range)
    t = np.clip(target, 0.0, data_range)
    err = float(np.mean((p - t) ** 2))
    # Guard against division-by-zero when prediction matches ground truth exactly
    if err == 0.0:
        return 100.0
    val = float(peak_signal_noise_ratio(t, p, data_range=data_range))
    return 100.0 if np.isinf(val) else val


def compute_ssim(
    pred: np.ndarray, target: np.ndarray, data_range: float = 1.0
) -> float:
    """
    Compute SSIM between predicted and target images.

    Args:
        pred:   Predicted image (H, W, C) in [0, data_range].
        target: Ground truth image (H, W, C) in [0, data_range].
        data_range: Maximum pixel value.

    Returns:
        SSIM value in [0, 1].
    """
    # Clamp intensities and select the largest valid odd SSIM window <= 7
    p = np.clip(pred, 0.0, data_range)
    t = np.clip(target, 0.0, data_range)
    min_side = min(t.shape[0], t.shape[1])
    win_size = min(7, min_side)
    if win_size % 2 == 0:
        win_size -= 1
    win_size = max(3, win_size)

    # channel_axis=2 treats the last dimension as RGB channels
    return float(
        structural_similarity(
            t, p, data_range=data_range, channel_axis=2, win_size=win_size
        )
    )


def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """
    Convert a (C, H, W) or (B, C, H, W) torch tensor to (H, W, C) numpy array.
    Handles single images (takes first in batch if batched).
    """
    if tensor.dim() == 4:
        tensor = tensor[0]
    return tensor.detach().cpu().permute(1, 2, 0).numpy()


def compute_metrics(
    pred: torch.Tensor, target: torch.Tensor
) -> Dict[str, float]:
    """
    Compute PSNR and SSIM from torch tensors.

    Args:
        pred:   (C, H, W) or (1, C, H, W) tensor in [0, 1].
        target: (C, H, W) or (1, C, H, W) tensor in [0, 1].

    Returns:
        {"psnr": float, "ssim": float}
    """
    pred_np = tensor_to_numpy(pred)
    target_np = tensor_to_numpy(target)
    return {
        "psnr": compute_psnr(pred_np, target_np, data_range=1.0),
        "ssim": compute_ssim(pred_np, target_np, data_range=1.0),
    }


def compute_metrics_batch(
    preds: torch.Tensor, targets: torch.Tensor
) -> Dict[str, float]:
    """
    Compute average PSNR and SSIM over a batch.

    Args:
        preds:   (B, C, H, W) tensor in [0, 1].
        targets: (B, C, H, W) tensor in [0, 1].

    Returns:
        {"psnr": float, "ssim": float}  – averaged over the batch.
    """
    batch_size = preds.shape[0]
    total_psnr = 0.0
    total_ssim = 0.0

    for i in range(batch_size):
        pred_np = preds[i].detach().cpu().permute(1, 2, 0).numpy()
        target_np = targets[i].detach().cpu().permute(1, 2, 0).numpy()
        total_psnr += compute_psnr(pred_np, target_np, data_range=1.0)
        total_ssim += compute_ssim(pred_np, target_np, data_range=1.0)

    return {
        "psnr": total_psnr / batch_size,
        "ssim": total_ssim / batch_size,
    }

