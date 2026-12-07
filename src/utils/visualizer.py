"""
visualizer.py – Visualization utilities for low-light image enhancement.

Provides:
    - Side-by-side comparison grids (input / methods / ground truth).
    - Training loss and metric curve plots.
    - Metrics summary table export to CSV.
"""

import os
from typing import Dict, List, Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import csv

matplotlib.use("Agg")  # Non-interactive backend for server / script usage


def save_comparison_grid(
    images: Dict[str, np.ndarray],
    save_path: str,
    title: str = "",
    figsize_per_image: float = 4.0,
):
    """
    Save a horizontal comparison grid of named images.

    Args:
        images: OrderedDict-like mapping {label: image_array (H, W, 3) in [0, 1] or uint8}.
        save_path: File path to save the figure (e.g., "results/visual_comparisons/001.png").
        title: Optional super-title for the figure.
        figsize_per_image: Width of each subplot in inches.

    Example:
        save_comparison_grid({
            "Low-Light Input": low_img,
            "Gamma (0.4)": gamma_result,
            "CLAHE": clahe_result,
            "U-Net": unet_result,
            "Ground Truth": gt_img,
        }, save_path="results/visual_comparisons/sample_001.png")
    """
    n = len(images)
    fig, axes = plt.subplots(1, n, figsize=(figsize_per_image * n, figsize_per_image))

    if n == 1:
        axes = [axes]

    for ax, (label, img) in zip(axes, images.items()):
        # Convert uint8 to float if needed
        if img.dtype == np.uint8:
            img = img.astype(np.float32) / 255.0

        ax.imshow(np.clip(img, 0, 1))
        ax.set_title(label, fontsize=12)
        ax.axis("off")

    if title:
        fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Visualizer] Saved comparison grid → {save_path}")


def plot_training_curves(
    history: Dict[str, List[float]],
    save_path: str,
    title: str = "Training Curves",
):
    """
    Plot training loss and metric curves over epochs.

    Args:
        history: Dict with keys like "train_loss", "val_loss", "val_psnr", "val_ssim",
                 each mapping to a list of per-epoch values.
        save_path: File path for the saved figure.
        title: Plot title.

    Example:
        plot_training_curves({
            "train_loss": [...],
            "val_loss": [...],
            "val_psnr": [...],
            "val_ssim": [...],
        }, save_path="results/training_curves.png")
    """
    # Determine how many subplots we need
    loss_keys = [k for k in history if "loss" in k.lower()]
    metric_keys = [k for k in history if k not in loss_keys]

    n_plots = 0
    if loss_keys:
        n_plots += 1
    if "psnr" in " ".join(metric_keys).lower():
        n_plots += 1
    if "ssim" in " ".join(metric_keys).lower():
        n_plots += 1
    n_plots = max(n_plots, 1)

    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 4))
    if n_plots == 1:
        axes = [axes]

    idx = 0

    # Loss subplot
    if loss_keys:
        for key in loss_keys:
            axes[idx].plot(history[key], label=key)
        axes[idx].set_xlabel("Epoch")
        axes[idx].set_ylabel("Loss")
        axes[idx].set_title("Loss")
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)
        idx += 1

    # PSNR subplot
    psnr_keys = [k for k in metric_keys if "psnr" in k.lower()]
    if psnr_keys:
        for key in psnr_keys:
            axes[idx].plot(history[key], label=key, color="green")
        axes[idx].set_xlabel("Epoch")
        axes[idx].set_ylabel("PSNR (dB)")
        axes[idx].set_title("PSNR")
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)
        idx += 1

    # SSIM subplot
    ssim_keys = [k for k in metric_keys if "ssim" in k.lower()]
    if ssim_keys:
        for key in ssim_keys:
            axes[idx].plot(history[key], label=key, color="orange")
        axes[idx].set_xlabel("Epoch")
        axes[idx].set_ylabel("SSIM")
        axes[idx].set_title("SSIM")
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Visualizer] Saved training curves → {save_path}")


def save_metrics_table(
    results: List[Dict],
    save_path: str,
):
    """
    Save benchmark results as a CSV table.

    Args:
        results: List of dicts, each with keys like:
            {"method": "CLAHE", "psnr": 18.5, "ssim": 0.72, "params": "0", "time_ms": 8.2}
        save_path: Output CSV path.

    Example:
        save_metrics_table([
            {"method": "Gamma (0.4)", "psnr": 16.2, "ssim": 0.65, "params": "0", "time_ms": 3.1},
            {"method": "CLAHE",       "psnr": 18.5, "ssim": 0.72, "params": "0", "time_ms": 8.2},
            {"method": "U-Net",       "psnr": 23.1, "ssim": 0.88, "params": "1.2M", "time_ms": 45.0},
        ], save_path="results/metrics_summary.csv")
    """
    if not results:
        print("[Visualizer] Warning: empty results list, nothing to save.")
        return

    fieldnames = list(results[0].keys())
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    with open(save_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"[Visualizer] Saved metrics table → {save_path}")

