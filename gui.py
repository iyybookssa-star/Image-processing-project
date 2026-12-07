"""
gui.py – Standalone Desktop GUI for Low-Light Image Enhancement (ARTI 308).

Runs locally without a browser.
Usage:
    python gui.py
"""

import os
import sys
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import cv2
from PIL import Image, ImageTk
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.baselines.gamma_correction import GammaCorrection
from src.baselines.histogram_equalization import HistogramEqualization
from src.baselines.clahe import CLAHEEnhancer
from src.models.lightweight_unet import LightweightUNet


class ImageEnhancementGUI:
    """Tkinter desktop application for uploading and enhancing low-light images."""

    def __init__(self, root):
        self.root = root
        self.root.title("Low-Light Image Enhancer — ARTI 308")
        self.root.geometry("1100x720")
        self.root.configure(bg="#F3F4F6")

        # Image buffers (stored in OpenCV BGR uint8 format) and model state
        self.current_bgr = None
        self.enhanced_bgr = None
        self.unet_model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load trained U-Net weights if available, then build the window layout
        self._load_unet()
        self._build_ui()

    def _load_unet(self):
        """Load the trained Lightweight U-Net checkpoint into memory once at startup."""
        ckpt_path = "results/checkpoints/best.pt"
        if os.path.exists(ckpt_path):
            try:
                ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
                # Rebuild the exact architecture recorded in the checkpoint config
                unet_cfg = ckpt.get("config", {}).get("model", {}).get("unet", {})
                self.unet_model = LightweightUNet(
                    in_channels=unet_cfg.get("in_channels", 3),
                    out_channels=unet_cfg.get("out_channels", 3),
                    base_filters=unet_cfg.get("base_filters", 32),
                    depth=unet_cfg.get("depth", 4),
                    use_attention=unet_cfg.get("use_attention", True),
                ).to(self.device)
                self.unet_model.load_state_dict(ckpt["model_state_dict"])
                self.unet_model.eval()  # Disable dropout/BatchNorm updates for inference
            except Exception as e:
                print(f"Error loading U-Net: {e}")

    def _build_ui(self):
        # Header Frame
        hdr = tk.Frame(self.root, bg="#1E3A8A", height=70)
        hdr.pack(fill=tk.X)
        tk.Label(
            hdr, text="✨ Low-Light Image Enhancement System",
            font=("Segoe UI", 18, "bold"), fg="white", bg="#1E3A8A"
        ).pack(side=tk.LEFT, padx=20, pady=15)

        model_status = "✓ U-Net Ready" if self.unet_model else "⚠ U-Net Checkpoint Missing"
        tk.Label(
            hdr, text=model_status,
            font=("Segoe UI", 10), fg="#93C5FD", bg="#1E3A8A"
        ).pack(side=tk.RIGHT, padx=20)

        # Control Panel
        ctrl = tk.Frame(self.root, bg="#E5E7EB", pady=10)
        ctrl.pack(fill=tk.X, padx=15, pady=10)

        tk.Button(
            ctrl, text="📁 Choose & Upload Image", command=self.load_image,
            bg="#2563EB", fg="white", font=("Segoe UI", 10, "bold"), padx=12, pady=6, relief=tk.FLAT
        ).pack(side=tk.LEFT, padx=10)

        tk.Label(ctrl, text="Method:", font=("Segoe UI", 10, "bold"), bg="#E5E7EB").pack(side=tk.LEFT, padx=5)
        self.method_var = tk.StringVar(value="Lightweight U-Net (Deep Learning)")
        methods = [
            "Lightweight U-Net (Deep Learning)",
            "CLAHE (Adaptive Histogram Equalization)",
            "Histogram Equalization (YUV)",
            "Gamma Correction (0.4)",
        ]
        self.combo = ttk.Combobox(ctrl, textvariable=self.method_var, values=methods, state="readonly", width=38)
        self.combo.pack(side=tk.LEFT, padx=5)

        tk.Button(
            ctrl, text="⚡ Enhance Now", command=self.enhance_image,
            bg="#059669", fg="white", font=("Segoe UI", 10, "bold"), padx=14, pady=6, relief=tk.FLAT
        ).pack(side=tk.LEFT, padx=15)

        self.save_btn = tk.Button(
            ctrl, text="💾 Save Result", command=self.save_result,
            bg="#4B5563", fg="white", font=("Segoe UI", 10, "bold"), padx=12, pady=6, relief=tk.FLAT, state=tk.DISABLED
        )
        self.save_btn.pack(side=tk.RIGHT, padx=15)

        # Display Area
        disp = tk.Frame(self.root, bg="#F3F4F6")
        disp.pack(fill=tk.BOTH, expand=True, padx=15, pady=5)

        # Left: Original Image
        left_f = tk.LabelFrame(disp, text="Original Low-Light Image", font=("Segoe UI", 11, "bold"), bg="#F3F4F6")
        left_f.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        self.lbl_orig = tk.Label(left_f, text="Click 'Choose & Upload Image' to begin", bg="#E5E7EB")
        self.lbl_orig.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Right: Enhanced Image
        right_f = tk.LabelFrame(disp, text="Enhanced Result", font=("Segoe UI", 11, "bold"), bg="#F3F4F6")
        right_f.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)
        self.lbl_enh = tk.Label(right_f, text="Enhanced result will appear here", bg="#E5E7EB")
        self.lbl_enh.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Status Bar
        self.status_var = tk.StringVar(value="Ready. Select an image to enhance.")
        sb = tk.Label(self.root, textvariable=self.status_var, font=("Segoe UI", 9), anchor=tk.W, bg="#E5E7EB", padx=10, pady=4)
        sb.pack(fill=tk.X, side=tk.BOTTOM)

    def load_image(self):
        """Open a file picker and decode the selected low-light image."""
        # Open directly inside demo_photos/ when available for fast live demos
        init_dir = "demo_photos" if os.path.isdir("demo_photos") else "."
        fpath = filedialog.askopenfilename(
            title="Select Low-Light Image",
            initialdir=init_dir,
            filetypes=[("Image Files", "*.png;*.jpg;*.jpeg;*.bmp")]
        )
        if not fpath:
            return

        # Unicode-safe read (handles Arabic / non-ASCII paths on Windows)
        try:
            data = np.fromfile(fpath, dtype=np.uint8)
            self.current_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        except Exception:
            self.current_bgr = None

        if self.current_bgr is None:
            messagebox.showerror("Error", f"Could not read image from {fpath}")
            return

        # Show original image on the left and reset any previous output on the right
        self._display_on_label(self.current_bgr, self.lbl_orig)
        self.enhanced_bgr = None
        self.lbl_enh.config(image="", text="Click 'Enhance Now' to process")
        self.save_btn.config(state=tk.DISABLED)
        self.status_var.set(f"Loaded: {os.path.basename(fpath)} ({self.current_bgr.shape[1]}×{self.current_bgr.shape[0]})")

    def enhance_image(self):
        """Run the selected enhancement method on the loaded image and display it."""
        if self.current_bgr is None:
            messagebox.showwarning("Warning", "Please upload an image first!")
            return

        method = self.method_var.get()
        t0 = time.time()

        if "U-Net" in method:
            if self.unet_model is None:
                messagebox.showerror("Error", "Trained model checkpoint not found at results/checkpoints/best.pt")
                return
            # Convert BGR uint8 -> RGB float32 [0, 1] -> NCHW tensor for PyTorch
            rgb = cv2.cvtColor(self.current_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
            with torch.no_grad():
                out = self.unet_model(t)[0].cpu().permute(1, 2, 0).numpy()
            # Convert model output back to OpenCV BGR uint8 for preview & saving
            out_u8 = np.clip(out * 255.0, 0, 255).astype(np.uint8)
            self.enhanced_bgr = cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR)

        elif "CLAHE" in method:
            self.enhanced_bgr = CLAHEEnhancer(clip_limit=2.0).enhance(self.current_bgr)
        elif "YUV" in method:
            self.enhanced_bgr = HistogramEqualization(color_space="yuv").enhance(self.current_bgr)
        elif "Gamma" in method:
            self.enhanced_bgr = GammaCorrection(gamma=0.4).enhance(self.current_bgr)

        elapsed_ms = (time.time() - t0) * 1000
        self._display_on_label(self.enhanced_bgr, self.lbl_enh)
        self.save_btn.config(state=tk.NORMAL)
        self.status_var.set(f"Enhanced with {method.split('(')[0].strip()} in {elapsed_ms:.1f} ms")

    def save_result(self):
        """Export the enhanced image to disk via a Save As dialog."""
        if self.enhanced_bgr is None:
            return
        fpath = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG Image", "*.png"), ("JPEG Image", "*.jpg")]
        )
        if fpath:
            # Unicode-safe write (handles Arabic / non-ASCII paths on Windows)
            ext = os.path.splitext(fpath)[1] or ".png"
            ok, buf = cv2.imencode(ext, self.enhanced_bgr)
            if ok:
                buf.tofile(fpath)
                messagebox.showinfo("Saved", f"Enhanced image saved successfully:\n{fpath}")
            else:
                messagebox.showerror("Error", f"Could not save image to:\n{fpath}")

    def _display_on_label(self, bgr_img, label_widget):
        """Convert BGR image to a scaled Tkinter PhotoImage and render it in a label."""
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        # Preserve aspect ratio while fitting within a 480x480 preview box
        max_w, max_h = 480, 480
        pil_img.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)

        tk_img = ImageTk.PhotoImage(pil_img)
        label_widget.config(image=tk_img, text="")
        label_widget.image = tk_img  # Keep reference so garbage collector doesn't clear it


if __name__ == "__main__":
    root = tk.Tk()
    app = ImageEnhancementGUI(root)
    root.mainloop()

