"""
train.py – Training script for deep learning low-light enhancement models.

Usage:
    python src/train.py --config configs/train_config.yaml
"""

import os
import sys
import json
import argparse
import time
from typing import Dict, List

import yaml
import torch
import torch.nn as nn
import torch.optim as optim
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import build_dataloaders
from src.models.lightweight_unet import LightweightUNet
from src.models.retinex_net import RetinexNet
from src.models.losses import CombinedLoss
from src.utils.metrics import compute_metrics, compute_metrics_batch
from src.utils.visualizer import plot_training_curves


def build_model(config: dict) -> nn.Module:
    """Instantiate the model specified in config."""
    model_name = config["model"]["name"]

    if model_name == "unet":
        cfg = config["model"]["unet"]
        model = LightweightUNet(
            in_channels=cfg.get("in_channels", 3),
            out_channels=cfg.get("out_channels", 3),
            base_filters=cfg.get("base_filters", 32),
            depth=cfg.get("depth", 4),
            use_attention=cfg.get("use_attention", True),
        )
    elif model_name == "retinexnet":
        cfg = config["model"]["retinexnet"]
        model = RetinexNet(
            decom_filters=cfg.get("decom_channels", 64),
            relight_filters=cfg.get("relight_channels", 64),
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return model


def build_optimizer(model: nn.Module, config: dict) -> optim.Optimizer:
    """Build optimizer from config."""
    train_cfg = config["training"]
    lr = train_cfg.get("learning_rate", 1e-4)
    wd = train_cfg.get("weight_decay", 1e-4)

    if train_cfg.get("optimizer", "adam") == "adamw":
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    else:
        return optim.Adam(model.parameters(), lr=lr, weight_decay=wd)


def build_scheduler(optimizer: optim.Optimizer, config: dict):
    """Build learning rate scheduler from config."""
    train_cfg = config["training"]
    scheduler_type = train_cfg.get("scheduler", "cosine")
    epochs = train_cfg.get("epochs", 200)

    if scheduler_type == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    elif scheduler_type == "step":
        return optim.lr_scheduler.StepLR(
            optimizer,
            step_size=train_cfg.get("step_size", 50),
            gamma=train_cfg.get("gamma", 0.5),
        )
    elif scheduler_type == "plateau":
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=10, factor=0.5
        )
    else:
        return None


def build_loss(config: dict) -> CombinedLoss:
    """Build combined loss function from config."""
    loss_cfg = config["loss"]
    return CombinedLoss(
        reconstruction=loss_cfg.get("reconstruction", "l1"),
        recon_weight=loss_cfg.get("reconstruction_weight", 1.0),
        ssim_weight=loss_cfg.get("ssim_weight", 0.5),
        perceptual_weight=loss_cfg.get("perceptual_weight", 0.1),
        smoothness_weight=loss_cfg.get("smoothness_weight", 0.0),
    )


def train_one_epoch(
    model: nn.Module,
    train_loader,
    criterion: CombinedLoss,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int,
) -> float:
    """Train for one epoch. Returns average loss."""
    model.train()
    total_loss = 0.0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch:03d} [Train]", leave=False)
    for low_imgs, high_imgs, _ in pbar:
        # Move paired batch tensors (B, 3, H, W) to active device (CUDA or CPU)
        low_imgs = low_imgs.to(device)
        high_imgs = high_imgs.to(device)

        optimizer.zero_grad()          # Clear gradients from the previous mini-batch

        preds = model(low_imgs)        # Forward pass: predict enhanced normal-light images
        losses = criterion(preds, high_imgs)
        loss = losses["total"]         # Combined L1 + SSIM (+ optional perceptual) loss

        loss.backward()                # Backpropagate gradients through the network
        optimizer.step()               # Update model weights

        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / len(train_loader)


@torch.no_grad()
def validate(
    model: nn.Module,
    test_loader,
    criterion: CombinedLoss,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate on test set. Returns dict with loss, PSNR, and SSIM."""
    model.eval()
    total_loss = 0.0
    total_psnr = 0.0
    total_ssim = 0.0
    count = 0

    for low_imgs, high_imgs, _ in test_loader:
        low_imgs = low_imgs.to(device)
        high_imgs = high_imgs.to(device)

        preds = model(low_imgs)
        losses = criterion(preds, high_imgs)
        bs = low_imgs.size(0)
        total_loss += losses["total"].item() * bs

        metrics = compute_metrics_batch(preds, high_imgs)
        total_psnr += metrics["psnr"] * bs
        total_ssim += metrics["ssim"] * bs
        count += bs

    n = max(count, 1)
    return {
        "val_loss": total_loss / n,
        "val_psnr": total_psnr / n,
        "val_ssim": total_ssim / n,
    }


def train(config: dict):
    """Full training loop."""
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Using device: {device}")

    # Data
    train_loader, test_loader = build_dataloaders(config)
    print(f"[Train] Train batches: {len(train_loader)}, Test batches: {len(test_loader)}")

    # Model
    model = build_model(config).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Train] Model: {config['model']['name']} | Parameters: {param_count:,}")

    # Loss, Optimizer, Scheduler
    criterion = build_loss(config).to(device)
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)

    # Checkpointing
    ckpt_cfg = config.get("checkpoint", {})
    ckpt_dir = ckpt_cfg.get("save_dir", "results/checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    # TensorBoard
    log_cfg = config.get("logging", {})
    writer = None
    if log_cfg.get("tensorboard", True) and SummaryWriter is not None:
        log_dir = log_cfg.get("log_dir", "results/logs")
        os.makedirs(log_dir, exist_ok=True)
        try:
            writer = SummaryWriter(log_dir=log_dir)
        except Exception:
            writer = None

    # Training history
    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_psnr": [],
        "val_ssim": [],
    }

    best_psnr = 0.0
    epochs = config["training"].get("epochs", 200)
    patience = config["training"].get("early_stopping", {}).get("patience", 20)
    patience_counter = 0

    print(f"[Train] Starting training for {epochs} epochs...")
    print("=" * 70)

    try:
        for epoch in range(1, epochs + 1):
            t0 = time.time()

            # Train
            train_loss = train_one_epoch(
                model, train_loader, criterion, optimizer, device, epoch
            )

            # Validate
            val_metrics = validate(model, test_loader, criterion, device)

            # Scheduler step
            if scheduler is not None:
                if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_metrics["val_loss"])
                else:
                    scheduler.step()

            elapsed = time.time() - t0
            lr = optimizer.param_groups[0]["lr"]

            # Record history
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_metrics["val_loss"])
            history["val_psnr"].append(val_metrics["val_psnr"])
            history["val_ssim"].append(val_metrics["val_ssim"])

            # TensorBoard logging
            if writer is not None:
                writer.add_scalar("Loss/train", train_loss, epoch)
                writer.add_scalar("Loss/val", val_metrics["val_loss"], epoch)
                writer.add_scalar("Metrics/PSNR", val_metrics["val_psnr"], epoch)
                writer.add_scalar("Metrics/SSIM", val_metrics["val_ssim"], epoch)
                writer.add_scalar("LR", lr, epoch)

            # Print epoch summary
            print(
                f"Epoch {epoch:03d}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_metrics['val_loss']:.4f} | "
                f"PSNR: {val_metrics['val_psnr']:.2f} dB | "
                f"SSIM: {val_metrics['val_ssim']:.4f} | "
                f"LR: {lr:.2e} | "
                f"Time: {elapsed:.1f}s"
            )

            # Save best checkpoint
            if val_metrics["val_psnr"] > best_psnr:
                best_psnr = val_metrics["val_psnr"]
                patience_counter = 0
                if ckpt_cfg.get("save_best", True):
                    ckpt_path = os.path.join(ckpt_dir, "best.pt")
                    torch.save(
                        {
                            "epoch": epoch,
                            "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "best_psnr": best_psnr,
                            "config": config,
                        },
                        ckpt_path,
                    )
                    print(f"  ✓ New best PSNR: {best_psnr:.2f} dB → saved to {ckpt_path}")
            else:
                patience_counter += 1

            # Save periodic checkpoint
            save_every = ckpt_cfg.get("save_every", 10)
            if epoch % save_every == 0:
                ckpt_path = os.path.join(ckpt_dir, f"epoch_{epoch:03d}.pt")
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_psnr": best_psnr,
                        "config": config,
                    },
                    ckpt_path,
                )

            # Early stopping
            early_cfg = config["training"].get("early_stopping", {})
            if early_cfg.get("enabled", True) and patience_counter >= patience:
                print(f"\n[Train] Early stopping triggered at epoch {epoch} (patience={patience}).")
                break
    except KeyboardInterrupt:
        print("\n[Train] Training interrupted by user. Saving curves and closing logs...")
    finally:
        print("=" * 70)
        print(f"[Train] Training complete. Best PSNR: {best_psnr:.2f} dB")

        if history["train_loss"]:
            os.makedirs("results", exist_ok=True)
            with open("results/training_history.json", "w") as f:
                json.dump(history, f, indent=2)
            plot_training_curves(history, save_path="results/training_curves.png")

        if writer is not None:
            writer.close()


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train low-light enhancement model")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train_config.yaml",
        help="Path to training config YAML.",
    )
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    train(config)


if __name__ == "__main__":
    main()

