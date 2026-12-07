"""
infer.py – Single-image inference CLI for low-light enhancement.

Usage:
    # Classical method
    python src/infer.py --image path/to/dark.png --method gamma --gamma 0.4

    # Deep learning model
    python src/infer.py --image path/to/dark.png --method unet --checkpoint results/checkpoints/best.pt

    # Save output to specific path
    python src/infer.py --image path/to/dark.png --method clahe --output results/enhanced.png
"""

import os
import sys
import argparse
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.baselines.gamma_correction import GammaCorrection
from src.baselines.histogram_equalization import HistogramEqualization
from src.baselines.clahe import CLAHEEnhancer
from src.models.lightweight_unet import LightweightUNet
from src.models.retinex_net import RetinexNet


def enhance_classical(image_bgr: np.ndarray, method: str, **kwargs) -> np.ndarray:
    """Apply a classical enhancement method."""
    if method == "gamma":
        gamma = kwargs.get("gamma", 0.4)
        return GammaCorrection(gamma=gamma).enhance(image_bgr)
    elif method == "he":
        return HistogramEqualization().enhance(image_bgr)
    elif method == "clahe":
        clip_limit = kwargs.get("clip_limit", 2.0)
        return CLAHEEnhancer(clip_limit=clip_limit).enhance(image_bgr)
    else:
        raise ValueError(f"Unknown classical method: {method}")


def enhance_dl(image_bgr: np.ndarray, method: str, checkpoint_path: str, device: torch.device) -> np.ndarray:
    """Apply a deep learning enhancement model."""
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint.get("config", {})

    # Build model
    if method == "unet":
        cfg = config.get("model", {}).get("unet", {})
        model = LightweightUNet(
            in_channels=cfg.get("in_channels", 3),
            out_channels=cfg.get("out_channels", 3),
            base_filters=cfg.get("base_filters", 32),
            depth=cfg.get("depth", 4),
            use_attention=cfg.get("use_attention", True),
        )
    elif method == "retinexnet":
        cfg = config.get("model", {}).get("retinexnet", {})
        model = RetinexNet(
            decom_filters=cfg.get("decom_channels", 64),
            relight_filters=cfg.get("relight_channels", 64),
        )
    else:
        raise ValueError(f"Unknown DL method: {method}")

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    # Preprocess
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)

    # Inference
    with torch.no_grad():
        pred = model(tensor)

    # Post-process
    pred_np = pred[0].cpu().permute(1, 2, 0).numpy()
    pred_np = np.clip(pred_np * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(pred_np, cv2.COLOR_RGB2BGR)


def main():
    parser = argparse.ArgumentParser(description="Single-image low-light enhancement")
    parser.add_argument("--image", type=str, required=True, help="Path to input low-light image")
    parser.add_argument(
        "--method",
        type=str,
        required=True,
        choices=["gamma", "he", "clahe", "unet", "retinexnet"],
        help="Enhancement method to use",
    )
    parser.add_argument("--output", type=str, default=None, help="Output path (default: auto-generated)")
    parser.add_argument("--checkpoint", type=str, default="results/checkpoints/best.pt")
    parser.add_argument("--gamma", type=float, default=0.4, help="Gamma value (for gamma method)")
    parser.add_argument("--clip_limit", type=float, default=2.0, help="CLAHE clip limit")
    args = parser.parse_args()

    # Load image
    if not os.path.exists(args.image):
        print(f"Error: Image not found: {args.image}")
        sys.exit(1)

    # Unicode-safe load (handles Arabic / non-ASCII paths on Windows)
    image_bgr = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image_bgr is None:
        print(f"Error: Could not read image: {args.image}")
        sys.exit(1)

    print(f"[Infer] Input: {args.image} ({image_bgr.shape[1]}×{image_bgr.shape[0]})")
    print(f"[Infer] Method: {args.method}")

    # Enhance
    t0 = time.time()

    if args.method in ("gamma", "he", "clahe"):
        result = enhance_classical(
            image_bgr, args.method, gamma=args.gamma, clip_limit=args.clip_limit
        )
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[Infer] Device: {device}")
        result = enhance_dl(image_bgr, args.method, args.checkpoint, device)

    elapsed_ms = (time.time() - t0) * 1000
    print(f"[Infer] Inference time: {elapsed_ms:.1f} ms")

    # Save result
    if args.output is None:
        stem, ext = os.path.splitext(os.path.basename(args.image))
        output_dir = "results/visual_comparisons"
        os.makedirs(output_dir, exist_ok=True)
        args.output = os.path.join(output_dir, f"{stem}_{args.method}_enhanced{ext}")

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    ext = os.path.splitext(args.output)[1] or ".png"
    ok, buf = cv2.imencode(ext, result)
    if ok:
        buf.tofile(args.output)
    print(f"[Infer] Saved enhanced image → {args.output}")


if __name__ == "__main__":
    main()

