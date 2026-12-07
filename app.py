"""
app.py – Interactive Web UI for Low-Light Image Enhancement (ARTI 308).

Usage:
    streamlit run app.py
"""

import os
import sys
import time
from io import BytesIO

import streamlit as st
import numpy as np
import cv2
from PIL import Image
import torch

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.baselines.gamma_correction import GammaCorrection
from src.baselines.histogram_equalization import HistogramEqualization
from src.baselines.clahe import CLAHEEnhancer
from src.models.lightweight_unet import LightweightUNet
from src.utils.denoiser import Denoiser

# -----------------------------------------------------------------------------
# Page Configuration & Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Low-Light Image Enhancer | ARTI 308",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F3F4F6;
        border-radius: 8px;
        padding: 12px;
        text-align: center;
        border-left: 4px solid #3B82F6;
    }
    .metric-val {
        font-size: 1.4rem;
        font-weight: 700;
        color: #1F2937;
    }
    .metric-lbl {
        font-size: 0.85rem;
        color: #6B7280;
    }
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Model Caching
# -----------------------------------------------------------------------------
@st.cache_resource
def load_unet_model(checkpoint_path: str = "results/checkpoints/best.pt"):
    """Load and cache the trained U-Net model on CPU/CUDA."""
    if not os.path.exists(checkpoint_path):
        return None, None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    unet_cfg = checkpoint.get("config", {}).get("model", {}).get("unet", {})

    model = LightweightUNet(
        in_channels=unet_cfg.get("in_channels", 3),
        out_channels=unet_cfg.get("out_channels", 3),
        base_filters=unet_cfg.get("base_filters", 32),
        depth=unet_cfg.get("depth", 4),
        use_attention=unet_cfg.get("use_attention", True),
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, device


# -----------------------------------------------------------------------------
# Main Application Header
# -----------------------------------------------------------------------------
st.markdown('<div class="main-title">✨ Low-Light Image Enhancement System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">ARTI 308: Machine Learning | Compare Deep Learning (Lightweight U-Net) vs. Classical Baselines (CLAHE, HE, Gamma)</div>', unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Sidebar: Settings & Method Selector
# -----------------------------------------------------------------------------
st.sidebar.header("⚙️ Enhancement Settings")

method = st.sidebar.selectbox(
    "Choose Enhancement Algorithm:",
    [
        "Lightweight U-Net (Trained Deep Learning)",
        "CLAHE (Adaptive Histogram Equalization)",
        "Histogram Equalization (YUV Luminance)",
        "Gamma Correction",
        "Compare All Methods (Side-by-Side)",
    ],
    index=0,
)

st.sidebar.markdown("---")

# Method-specific parameters
gamma_val = 0.4
clahe_clip = 2.0
enable_denoise = False
denoise_method = "bilateral"

if method == "Gamma Correction":
    gamma_val = st.sidebar.slider("Gamma Value (γ)", min_value=0.1, max_value=1.0, value=0.4, step=0.05,
                                  help="Values < 1.0 brighten dark regions.")
elif method == "CLAHE (Adaptive Histogram Equalization)":
    clahe_clip = st.sidebar.slider("Clip Limit", min_value=1.0, max_value=5.0, value=2.0, step=0.5,
                                   help="Higher values increase contrast; lower limits prevent noise amplification.")

# Optional Pre-Denoising (Ablation)
with st.sidebar.expander("🛠️ Pre-Denoising Filter (Ablation)", expanded=False):
    enable_denoise = st.checkbox("Enable Pre-Denoising Filter", value=False)
    denoise_method = st.selectbox("Denoising Method", ["bilateral", "nlm", "gaussian"], index=0)

st.sidebar.markdown("---")
st.sidebar.info("💡 **Tip**: The trained U-Net automatically restores colors and suppresses noise simultaneously!")


# -----------------------------------------------------------------------------
# Image Input Section: Upload or Choose Sample
# -----------------------------------------------------------------------------
input_mode = st.radio("Select Image Source:", ["Upload My Own Image", "Pick a Sample from LOL Dataset"], horizontal=True)

input_image_pil = None
source_name = "image.png"

if input_mode == "Upload My Own Image":
    uploaded_file = st.file_uploader("Upload a dark / low-light image (PNG, JPG, JPEG):", type=["png", "jpg", "jpeg", "bmp"])
    if uploaded_file is not None:
        input_image_pil = Image.open(uploaded_file).convert("RGB")
        source_name = uploaded_file.name
else:
    sample_dir = "archive/lol_dataset/eval15/low"
    if os.path.exists(sample_dir):
        sample_files = sorted([f for f in os.listdir(sample_dir) if f.endswith(".png")])
        if sample_files:
            chosen_sample = st.selectbox("Choose a test sample:", sample_files, index=0)
            sample_path = os.path.join(sample_dir, chosen_sample)
            input_image_pil = Image.open(sample_path).convert("RGB")
            source_name = chosen_sample
    else:
        st.warning("Sample directory not found. Please upload your own image.")


# -----------------------------------------------------------------------------
# Enhancement Pipeline Execution
# -----------------------------------------------------------------------------
if input_image_pil is not None:
    # Convert PIL to BGR OpenCV format
    img_np = np.array(input_image_pil)
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    # Optional Pre-Denoising
    if enable_denoise:
        denoiser = Denoiser(method=denoise_method)
        img_bgr = denoiser.denoise(img_bgr)

    # Load U-Net model
    unet_model, device = load_unet_model()

    def run_unet(bgr):
        """Run forward inference with the cached Lightweight U-Net on a BGR image."""
        if unet_model is None:
            return None
        # Convert BGR uint8 [0, 255] -> RGB float32 [0, 1] -> NCHW PyTorch tensor
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.no_grad():
            out = unet_model(tensor)[0].cpu().permute(1, 2, 0).numpy()
        # Convert predicted RGB float32 back to BGR uint8 for display/export
        out_u8 = np.clip(out * 255.0, 0, 255).astype(np.uint8)
        return cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR)

    # Enhance based on chosen method
    t0 = time.time()
    enhanced_bgr = None

    if method == "Gamma Correction":
        enhanced_bgr = GammaCorrection(gamma=gamma_val).enhance(img_bgr)
    elif method == "Histogram Equalization (YUV Luminance)":
        enhanced_bgr = HistogramEqualization(color_space="yuv").enhance(img_bgr)
    elif method == "CLAHE (Adaptive Histogram Equalization)":
        enhanced_bgr = CLAHEEnhancer(clip_limit=clahe_clip).enhance(img_bgr)
    elif method == "Lightweight U-Net (Trained Deep Learning)":
        if unet_model is not None:
            enhanced_bgr = run_unet(img_bgr)
        else:
            st.error("⚠️ Trained checkpoint not found at `results/checkpoints/best.pt`. Please run training first!")
    elif method == "Compare All Methods (Side-by-Side)":
        pass  # Handled separately below

    elapsed_ms = (time.time() - t0) * 1000

    # -------------------------------------------------------------------------
    # Display Results
    # -------------------------------------------------------------------------
    if method != "Compare All Methods (Side-by-Side)":
        if enhanced_bgr is not None:
            enhanced_rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)

            col1, col2 = st.columns(2)
            with col1:
                st.subheader("🌑 Original Low-Light Image")
                st.image(input_image_pil, width="stretch")
                mean_in = np.mean(img_np)
                st.caption(f"Mean Brightness: **{mean_in:.1f} / 255** | Resolution: {input_image_pil.size[0]}×{input_image_pil.size[1]}")

            with col2:
                st.subheader(f"✨ Enhanced Result ({method.split('(')[0].strip()})")
                st.image(enhanced_rgb, width="stretch")
                mean_out = np.mean(enhanced_rgb)
                brightness_gain = mean_out / max(mean_in, 1e-4)
                st.caption(f"Mean Brightness: **{mean_out:.1f} / 255** (**+{brightness_gain:.1f}x gain**) | Latency: **{elapsed_ms:.1f} ms**")

            # Download Button
            enhanced_pil = Image.fromarray(enhanced_rgb)
            buf = BytesIO()
            enhanced_pil.save(buf, format="PNG")
            byte_im = buf.getvalue()

            st.download_button(
                label="⬇️ Download Enhanced Image",
                data=byte_im,
                file_name=f"enhanced_{method.split('(')[0].strip().lower().replace(' ', '_')}_{source_name}",
                mime="image/png",
            )

    else:
        # Side-by-side comparison of ALL methods
        st.subheader("🔍 Comparative Multi-Method Inspection")

        gamma_res = cv2.cvtColor(GammaCorrection(gamma=0.4).enhance(img_bgr), cv2.COLOR_BGR2RGB)
        he_res = cv2.cvtColor(HistogramEqualization(color_space="yuv").enhance(img_bgr), cv2.COLOR_BGR2RGB)
        clahe_res = cv2.cvtColor(CLAHEEnhancer(clip_limit=2.0).enhance(img_bgr), cv2.COLOR_BGR2RGB)
        unet_res = cv2.cvtColor(run_unet(img_bgr), cv2.COLOR_BGR2RGB) if unet_model is not None else None

        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            st.markdown("**Original Low-Light**")
            st.image(input_image_pil, width="stretch")
        with c2:
            st.markdown("**Gamma (0.4)**")
            st.image(gamma_res, width="stretch")
        with c3:
            st.markdown("**Histogram Eq.**")
            st.image(he_res, width="stretch")
        with c4:
            st.markdown("**CLAHE (clip=2.0)**")
            st.image(clahe_res, width="stretch")
        with c5:
            st.markdown("**Lightweight U-Net**")
            if unet_res is not None:
                st.image(unet_res, width="stretch")
            else:
                st.info("Checkpoint not loaded")

else:
    st.info("👆 Please upload an image or select a sample from the LOL dataset above to see real-time enhancement!")

