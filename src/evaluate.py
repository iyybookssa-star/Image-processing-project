"""
evaluate.py – Benchmark all enhancement methods on the LOL test set.

Usage:
    python src/evaluate.py --methods all --config configs/train_config.yaml
    python src/evaluate.py --methods classical --classical_config configs/classical_config.yaml
"""

import os
import sys
import argparse
import time
from collections import OrderedDict

import yaml
import numpy as np
import cv2
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.baselines.gamma_correction import GammaCorrection
from src.baselines.histogram_equalization import HistogramEqualization
from src.baselines.clahe import CLAHEEnhancer
from src.models.lightweight_unet import LightweightUNet
from src.models.retinex_net import RetinexNet
from src.utils.metrics import compute_psnr, compute_ssim
from src.utils.visualizer import save_comparison_grid, save_metrics_table
from src.utils.denoiser import Denoiser


def load_image_pairs(test_dir: str):
    """
    Load paired images from test_dir/low/ and test_dir/high/.

    Returns:
        List of (low_bgr, high_bgr, filename) tuples.
    """
    low_dir = os.path.join(test_dir, "low")
    high_dir = os.path.join(test_dir, "high")

    low_files = sorted(
        [f for f in os.listdir(low_dir) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))]
    )

    pairs = []
    for fname in low_files:
        low_path = os.path.join(low_dir, fname)
        high_path = os.path.join(high_dir, fname)
        if not os.path.exists(high_path):
            # Try matching by stem with different extension
            stem = os.path.splitext(fname)[0]
            matches = [f for f in os.listdir(high_dir) if f.startswith(stem)]
            if matches:
                high_path = os.path.join(high_dir, matches[0])
            else:
                print(f"  [!] No ground truth found for {fname}, skipping.")
                continue

        low_img = cv2.imdecode(np.fromfile(low_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        high_img = cv2.imdecode(np.fromfile(high_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if low_img is not None and high_img is not None:
            pairs.append((low_img, high_img, fname))

    return pairs


def evaluate_unprocessed(pairs):
    """Evaluate raw unprocessed low-light images against ground truth."""
    psnrs, ssims = [], []
    for low_img, high_img, _ in pairs:
        low_rgb = cv2.cvtColor(low_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        high_rgb = cv2.cvtColor(high_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        psnrs.append(compute_psnr(low_rgb, high_rgb))
        ssims.append(compute_ssim(low_rgb, high_rgb))

    result = {
        "method": "Unprocessed",
        "psnr": f"{np.mean(psnrs):.2f}",
        "ssim": f"{np.mean(ssims):.4f}",
        "params": "0",
        "time_ms": "0.0",
    }
    print(
        f"  {'Unprocessed':<20s}  PSNR: {np.mean(psnrs):6.2f} dB  |  "
        f"SSIM: {np.mean(ssims):.4f}  |  Time: 0.0 ms"
    )
    return result


def evaluate_classical(pairs, classical_config: dict):
    """
    Evaluate all classical methods on the test pairs.

    Returns:
        List of result dicts with keys: method, psnr, ssim, time_ms, params.
    """
    methods = OrderedDict()

    # Gamma Correction
    gc_cfg = classical_config.get("gamma_correction", {})
    gamma = gc_cfg.get("gamma", 0.4)
    methods[f"Gamma ({gamma})"] = GammaCorrection(gamma=gamma)

    # Histogram Equalization
    he_cfg = classical_config.get("histogram_equalization", {})
    methods["Histogram Eq."] = HistogramEqualization(color_space=he_cfg.get("color_space", "yuv"))

    # CLAHE
    clahe_cfg = classical_config.get("clahe", {})
    methods["CLAHE"] = CLAHEEnhancer(
        clip_limit=clahe_cfg.get("clip_limit", 2.0),
        tile_grid_size=tuple(clahe_cfg.get("tile_grid_size", [8, 8])),
    )

    results = []

    for method_name, enhancer in methods.items():
        psnrs, ssims, times = [], [], []

        for low_img, high_img, fname in pairs:
            t0 = time.time()
            enhanced = enhancer.enhance(low_img)
            elapsed_ms = (time.time() - t0) * 1000

            # Ensure same size for metric computation
            if enhanced.shape != high_img.shape:
                enhanced = cv2.resize(enhanced, (high_img.shape[1], high_img.shape[0]))

            # Compute metrics on float [0, 1] RGB
            enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            high_rgb = cv2.cvtColor(high_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

            psnrs.append(compute_psnr(enhanced_rgb, high_rgb))
            ssims.append(compute_ssim(enhanced_rgb, high_rgb))
            times.append(elapsed_ms)

        results.append({
            "method": method_name,
            "psnr": f"{np.mean(psnrs):.2f}",
            "ssim": f"{np.mean(ssims):.4f}",
            "params": "0",
            "time_ms": f"{np.mean(times):.1f}",
        })
        print(
            f"  {method_name:<20s}  PSNR: {np.mean(psnrs):6.2f} dB  |  "
            f"SSIM: {np.mean(ssims):.4f}  |  Time: {np.mean(times):.1f} ms"
        )

    return results


def evaluate_dl_model(pairs, model: torch.nn.Module, model_name: str, device: torch.device):
    """
    Evaluate a deep learning model on the test pairs.

    Returns:
        Result dict with keys: method, psnr, ssim, time_ms, params.
    """
    model.eval()
    psnrs, ssims, times = [], [], []

    with torch.no_grad():
        for low_img, high_img, fname in pairs:
            # Preprocess: BGR→RGB, uint8→float, HWC→CHW, add batch dim
            low_rgb = cv2.cvtColor(low_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            high_rgb = cv2.cvtColor(high_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

            low_tensor = torch.from_numpy(low_rgb).permute(2, 0, 1).unsqueeze(0).to(device)

            t0 = time.time()
            pred_tensor = model(low_tensor)
            elapsed_ms = (time.time() - t0) * 1000

            pred_rgb = pred_tensor[0].cpu().permute(1, 2, 0).numpy()

            # Resize prediction if needed
            if pred_rgb.shape[:2] != high_rgb.shape[:2]:
                pred_rgb = cv2.resize(pred_rgb, (high_rgb.shape[1], high_rgb.shape[0]))

            psnrs.append(compute_psnr(pred_rgb, high_rgb))
            ssims.append(compute_ssim(pred_rgb, high_rgb))
            times.append(elapsed_ms)

    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if param_count >= 1_000_000:
        params_str = f"{param_count / 1_000_000:.1f}M"
    elif param_count >= 1_000:
        params_str = f"{param_count / 1_000:.1f}K"
    else:
        params_str = str(param_count)

    result = {
        "method": model_name,
        "psnr": f"{np.mean(psnrs):.2f}",
        "ssim": f"{np.mean(ssims):.4f}",
        "params": params_str,
        "time_ms": f"{np.mean(times):.1f}",
    }
    print(
        f"  {model_name:<20s}  PSNR: {np.mean(psnrs):6.2f} dB  |  "
        f"SSIM: {np.mean(ssims):.4f}  |  Time: {np.mean(times):.1f} ms  |  "
        f"Params: {params_str}"
    )
    return result


def evaluate_ablation(pairs, classical_config: dict, model=None, model_name="UNET", device=None):
    """
    Run quantitative pre-denoising ablation study across classical & DL methods.

    Evaluates No Denoising vs. Bilateral vs. Gaussian vs. NLM pre-denoising
    prior to Gamma, Histogram Eq., CLAHE, and (if loaded) the DL model.
    """
    gc_gamma = classical_config.get("gamma_correction", {}).get("gamma", 0.4)
    he_cs = classical_config.get("histogram_equalization", {}).get("color_space", "yuv")
    clahe_cfg = classical_config.get("clahe", {})
    clahe_cl = clahe_cfg.get("clip_limit", 2.0)
    clahe_grid = tuple(clahe_cfg.get("tile_grid_size", [8, 8]))

    denoisers = OrderedDict([
        ("None", None),
        ("Bilateral", Denoiser("bilateral", **classical_config.get("denoising", {}).get("bilateral", {}))),
        ("Gaussian", Denoiser("gaussian", **classical_config.get("denoising", {}).get("gaussian", {}))),
        ("NLM", Denoiser("nlm", **classical_config.get("denoising", {}).get("nlm", {}))),
    ])

    enhancers = OrderedDict([
        (f"Gamma ({gc_gamma})", GammaCorrection(gamma=gc_gamma).enhance),
        ("Histogram Eq.", HistogramEqualization(color_space=he_cs).enhance),
        ("CLAHE", CLAHEEnhancer(clip_limit=clahe_cl, tile_grid_size=clahe_grid).enhance),
    ])

    if model is not None and device is not None:
        model.eval()

        def run_dl(bgr_img):
            rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
            with torch.no_grad():
                pred = model(t)[0].cpu().permute(1, 2, 0).numpy()
            pred_u8 = np.clip(pred * 255.0, 0, 255).astype(np.uint8)
            return cv2.cvtColor(pred_u8, cv2.COLOR_RGB2BGR)

        enhancers[model_name] = run_dl

    ablation_rows = []
    # Pre-denoise all test inputs once per denoiser for speed
    denoised_sets = {}
    for d_name, denoiser in denoisers.items():
        if denoiser is None:
            denoised_sets[d_name] = [low_img for low_img, _, _ in pairs]
        else:
            denoised_sets[d_name] = [denoiser.denoise(low_img) for low_img, _, _ in pairs]

    for enh_name, enh_fn in enhancers.items():
        for d_name in denoisers.keys():
            psnrs, ssims = [], []
            for idx, (_, high_img, _) in enumerate(pairs):
                inp = denoised_sets[d_name][idx]
                enhanced = enh_fn(inp)
                if enhanced.shape != high_img.shape:
                    enhanced = cv2.resize(enhanced, (high_img.shape[1], high_img.shape[0]))
                enh_rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                high_rgb = cv2.cvtColor(high_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                psnrs.append(compute_psnr(enh_rgb, high_rgb))
                ssims.append(compute_ssim(enh_rgb, high_rgb))

            ablation_rows.append({
                "enhancer": enh_name,
                "pre_denoising": d_name,
                "psnr": f"{np.mean(psnrs):.2f}",
                "ssim": f"{np.mean(ssims):.4f}",
            })
            print(
                f"  {enh_name:<16s} | Pre-Denoise: {d_name:<10s} | "
                f"PSNR: {np.mean(psnrs):6.2f} dB | SSIM: {np.mean(ssims):.4f}"
            )

    # Save visual ablation comparison on the first test sample
    sample_low, sample_high, sample_fname = pairs[0]
    target_enh_name = model_name if model_name in enhancers else "CLAHE"
    target_fn = enhancers[target_enh_name]
    vis_images = OrderedDict([
        ("Low-Light", cv2.cvtColor(sample_low, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0),
    ])
    for d_name in denoisers.keys():
        out_bgr = target_fn(denoised_sets[d_name][0])
        label = f"{target_enh_name}\n(No Denoise)" if d_name == "None" else f"{d_name} +\n{target_enh_name}"
        vis_images[label] = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    vis_images["Ground Truth"] = cv2.cvtColor(sample_high, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    save_comparison_grid(
        vis_images,
        save_path="results/visual_comparisons/ablation_denoise_comparison.png",
        title=f"Pre-Denoising Ablation Study ({target_enh_name}) – Sample: {sample_fname}",
    )

    return ablation_rows


def save_visual_samples(pairs, classical_config, model=None, model_name="Model", device=None, n_samples=5):
    """Save side-by-side visual comparisons for the first n_samples images."""
    gc = GammaCorrection(gamma=classical_config.get("gamma_correction", {}).get("gamma", 0.4))
    he = HistogramEqualization(color_space=classical_config.get("histogram_equalization", {}).get("color_space", "yuv"))
    clahe_cfg = classical_config.get("clahe", {})
    clahe = CLAHEEnhancer(
        clip_limit=clahe_cfg.get("clip_limit", 2.0),
        tile_grid_size=tuple(clahe_cfg.get("tile_grid_size", [8, 8])),
    )

    for i, (low_img, high_img, fname) in enumerate(pairs[:n_samples]):
        images = OrderedDict()

        # Low-light input
        images["Low-Light"] = cv2.cvtColor(low_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # Classical methods
        images["Gamma"] = cv2.cvtColor(gc.enhance(low_img), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        images["Hist. Eq."] = cv2.cvtColor(he.enhance(low_img), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        images["CLAHE"] = cv2.cvtColor(clahe.enhance(low_img), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # DL model
        if model is not None and device is not None:
            model.eval()
            with torch.no_grad():
                low_rgb = cv2.cvtColor(low_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                low_tensor = torch.from_numpy(low_rgb).permute(2, 0, 1).unsqueeze(0).to(device)
                pred = model(low_tensor)[0].cpu().permute(1, 2, 0).numpy()
                images[model_name] = pred

        # Ground truth
        images["Ground Truth"] = cv2.cvtColor(high_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        stem = os.path.splitext(fname)[0]
        save_comparison_grid(
            images,
            save_path=f"results/visual_comparisons/{stem}_comparison.png",
            title=f"Sample: {fname}",
        )


def main():
    parser = argparse.ArgumentParser(description="Evaluate low-light enhancement methods")
    parser.add_argument("--methods", type=str, default="all", choices=["all", "classical", "dl"])
    parser.add_argument("--config", type=str, default="configs/train_config.yaml")
    parser.add_argument("--classical_config", type=str, default="configs/classical_config.yaml")
    parser.add_argument("--checkpoint", type=str, default="results/checkpoints/best.pt")
    parser.add_argument("--test_dir", type=str, default=None)
    parser.add_argument("--n_visual", type=int, default=5, help="Number of visual samples to save")
    parser.add_argument("--ablation", action="store_true", help="Also run pre-denoising ablation study")
    args = parser.parse_args()

    # Load configs
    with open(args.classical_config, "r") as f:
        classical_config = yaml.safe_load(f)

    with open(args.config, "r") as f:
        train_config = yaml.safe_load(f)

    # Determine test directory
    test_dir = args.test_dir or train_config.get("data", {}).get("test_dir", "data/raw/lol_dataset/eval15")

    print(f"[Evaluate] Loading test pairs from: {test_dir}")
    pairs = load_image_pairs(test_dir)
    print(f"[Evaluate] Found {len(pairs)} test image pairs.\n")

    if len(pairs) == 0:
        print("[Evaluate] No images found. Exiting.")
        return

    all_results = []

    # --- Classical Methods ---
    if args.methods in ("all", "classical"):
        print("=" * 60)
        print("Classical Methods")
        print("=" * 60)
        all_results.append(evaluate_unprocessed(pairs))
        classical_results = evaluate_classical(pairs, classical_config)
        all_results.extend(classical_results)
        print()

    # --- Deep Learning Methods ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = None
    model_name = train_config.get("model", {}).get("name", "unet")

    if args.methods in ("all", "dl"):
        print("=" * 60)
        print("Deep Learning Methods")
        print("=" * 60)

        if os.path.exists(args.checkpoint):
            checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
            ckpt_config = checkpoint.get("config", train_config)

            if model_name == "unet":
                cfg = ckpt_config.get("model", {}).get("unet", {})
                model = LightweightUNet(
                    in_channels=cfg.get("in_channels", 3),
                    out_channels=cfg.get("out_channels", 3),
                    base_filters=cfg.get("base_filters", 32),
                    depth=cfg.get("depth", 4),
                    use_attention=cfg.get("use_attention", True),
                )
            elif model_name == "retinexnet":
                cfg = ckpt_config.get("model", {}).get("retinexnet", {})
                model = RetinexNet(
                    decom_filters=cfg.get("decom_channels", 64),
                    relight_filters=cfg.get("relight_channels", 64),
                )

            model.load_state_dict(checkpoint["model_state_dict"])
            model = model.to(device)
            print(f"  Loaded checkpoint: {args.checkpoint} (epoch {checkpoint.get('epoch', '?')})")

            dl_result = evaluate_dl_model(pairs, model, model_name.upper(), device)
            all_results.append(dl_result)
        else:
            print(f"  [!] Checkpoint not found: {args.checkpoint}")
            print("  [!] Skipping DL evaluation. Train a model first with: python src/train.py")
        print()

    # --- Save Results ---
    if all_results:
        save_metrics_table(all_results, save_path="results/metrics_summary.csv")

    # --- Optional Ablation Study ---
    if args.ablation:
        print("=" * 60)
        print("Ablation Study: Pre-Denoising Before Enhancement")
        print("=" * 60)
        ablation_rows = evaluate_ablation(
            pairs,
            classical_config,
            model=model,
            model_name=model_name.upper(),
            device=device,
        )
        save_metrics_table(ablation_rows, save_path="results/ablation_summary.csv")
        print()

    # --- Save Visual Comparisons ---
    print("[Evaluate] Generating visual comparison grids...")
    save_visual_samples(
        pairs,
        classical_config,
        model=model,
        model_name=model_name.upper(),
        device=device,
        n_samples=args.n_visual,
    )

    print("\n[Evaluate] Done! Check results/ directory for outputs.")


if __name__ == "__main__":
    main()

