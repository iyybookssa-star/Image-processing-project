# Low-Light Image Enhancement Using Machine Learning

> **ARTI 308 – Machine Learning (Course Project Documentation)**  
> **Imam Abdulrahman Bin Faisal University (IAU)**  
> College of Computer Science & Information Technology (CCSIT) — Department of Computer Science  
> **Academic Year:** 2026–2027 (Second Semester)

---

## 1. Project Identity & Team

| Field | Details |
| :--- | :--- |
| **Project Title** | Low-Light Image Enhancement Using Machine Learning with Comparative Classical Baseline Analysis |
| **Course** | ARTI 308 – Machine Learning |
| **ML Problem Category** | Supervised **Image-to-Image Regression** (continuous RGB intensity prediction in $[0, 1]$) |
| **Primary Dataset** | LOL (Low-Light) Paired Dataset — 485 training pairs + 15 test pairs (Kaggle / BMVC 2018) |
| **External Unseen Test Set** | LIME Benchmark Samples (6 real-world unseen low-light images for live demo & generalization) |
| **Group Leader** | **Ibrahim Yousef Alyahya** (`2240002989`) |

### Project Group (5 Members)

| No. | Student Name | Student ID | Role & Responsibilities |
| :---: | :--- | :---: | :--- |
| **1** | **Ibrahim Yousef Alyahya** *(Leader)* | `2240002989` | Project management, system architecture, PyTorch training loop, TensorBoard logging & checkpointing |
| **2** | **Kadhem Saleh Alhadab** | `2240006941` | Dataset ingestion (`LOLDataset`), exploratory data analysis, synchronized paired augmentations |
| **3** | **Habeeb Riyadh Alfardan** | `2240007191` | Classical baselines implementation & tuning (Gamma Correction, Histogram Equalization, CLAHE) |
| **4** | **Mohammed Rubayyi Alabdrabulridha** | `2240002910` | Deep learning architectures (`LightweightUNet` with SE attention, `RetinexNet`) & compound loss design |
| **5** | **Ali Mohammed Alrubh** | `2240001145` | Quantitative evaluation (PSNR/SSIM), pre-denoising ablation study, visual comparisons & interactive UIs |

---

## 2. ARTI 308 Deliverables & Milestone Tracker (15% of Course Grade)

| Deliverable | Deadline | Weight | Status | Artifact / Supporting Files |
| :--- | :---: | :---: | :---: | :--- |
| **Project Selection Document** | Week 3 | — | Done | 3 topics compared (Low-Light Enhancement vs. Pneumonia X-Ray vs. Plant Leaf Disease) |
| **Project Proposal** | Week 5 | 5 pts | Done | Approved topic, motivation, literature review, team roles & dataset plan |
| **Preliminary Report Submission** | Week 11 | 5 pts | Ready | [`Low_Light_Image_Enhancement_Project_Report.docx`](./Low_Light_Image_Enhancement_Project_Report.docx), classical baselines & initial U-Net pipeline |
| **Final Report + Data & Supporting Materials** | Week 13 | — | Ready | Full `.docx` report, code (`src/`), 4 executed notebooks (`notebooks/`), CSV tables, figures & reference list |
| **Final Project Presentation** | Week 13+ | 5 pts | Ready | Live demo via [`app.py`](./app.py) / [`gui.py`](./gui.py) + curated [`demo_photos/`](./demo_photos/) & [`demo_photos/unseen_external/`](./demo_photos/unseen_external/) |

> **Submission Reminders (per ARTI 308 Guidelines):**
> - Submit softcopy deliverables on **Blackboard** on time (late penalty: 1 grade/day, maximum 3 days).
> - **Attach the plagiarism report at the back page** of every submitted report document.
> - Include reference papers and supporting materials with the final Week 13 submission.

---

## 3. Problem Motivation & Topic Selection Summary

During brainstorming, the team evaluated three candidate topics:
1. **Low-Light Image Enhancement (Selected):** Clear real-world impact (nighttime surveillance, traffic monitoring, autonomous driving, downstream face/object/license-plate detection), objective paired ground truth (PSNR/SSIM), manageable dataset size, and a direct comparison between classical image processing and machine learning.
2. **Pneumonia Detection from Chest X-Rays:** Heavily saturated in literature; high clinical sensitivity to false negatives.
3. **Plant Leaf Disease Detection (PlantVillage):** Controlled plain backgrounds make the classification task artificially easy and less representative of field conditions.

### Why Low-Light Enhancement Matters
Under low illumination, camera sensors receive few photons—forcing either long exposure (motion blur) or high ISO gain (heavy electronic noise, low contrast, and color shifts). Enhancing dark imagery improves both human visibility and downstream computer vision accuracy (e.g., object detection on dark scenes as shown by ExDark [4] and LoLI-Street [3]).

---

## 4. Datasets & Exploratory Data Analysis

### Primary Dataset: LOL (`archive/lol_dataset/`)
- **Source:** Wei et al. [1] (available via Kaggle).
- **Split:** `our485/` (**485 training pairs**) and `eval15/` (**15 held-out test pairs**), each split into `low/` and `high/` directories.
- **Resolution:** Uniform **600 × 400** pixels across all 500 pairs.
- **Illumination Gap (Verified EDA):**
  - Low-light training images mean grayscale intensity: **15.0 / 255**
  - Normal-light ground truth mean grayscale intensity: **116.4 / 255**
  - Brightness ratio: **7.8×** darker inputs with pixel histograms compressed near zero.

### Synchronized Paired Augmentations (`src/transforms.py`)
To prevent overfitting on 485 training pairs, `PairedRandomCropAndFlip` applies identical random transforms to both `(low, high)` pairs:
- Random **256 × 256** spatial patch crop
- Random horizontal flip ($p = 0.5$) & vertical flip ($p = 0.5$)
- Random orthogonal rotation ($90^\circ, 180^\circ, 270^\circ$, $p = 0.5$)

### External Unseen Demo Set (`demo_photos/unseen_external/`)
Six real-world unpaired low-light images from the public **LIME** benchmark (`lime_lamp.png`, `lime_paint.png`, `lime_robot.png`, `lime_building.png`, `lime_street.png`, `lime_cars.png`) that the model never saw during training or testing, used to demonstrate cross-scene generalization.

---

## 5. Methodology & System Architecture

```mermaid
flowchart LR
    A["Low-Light Input\n(LOL / User Upload)"] --> B["Optional Pre-Denoising\n(Bilateral / Gaussian / NLM)"]
    B --> C1["Classical Baselines\nGamma | HE (YUV) | CLAHE (LAB)"]
    B --> C2["Deep Learning Model\nLightweight U-Net + SE Attention"]
    C1 --> D["Evaluation & Visuals\nPSNR, SSIM, Latency, Ablation"]
    C2 --> D
    C2 --> E["Interactive Deployment\nStreamlit Web UI & Tkinter GUI"]
```

### 5.1 Classical Baselines (`src/baselines/`)
1. **Gamma Correction (`gamma_correction.py`):** Power-law intensity curve $I_{\text{out}} = 255 \cdot (I_{\text{in}} / 255)^{\gamma}$ with $\gamma = 0.4$ accelerated via a 256-entry Look-Up Table (LUT).
2. **Global Histogram Equalization (`histogram_equalization.py`):** Converts BGR to **YUV** and equalizes only the luminance (**Y**) channel to preserve color balance.
3. **CLAHE (`clahe.py`):** Applies Contrast Limited Adaptive Histogram Equalization (`clip_limit = 2.0`, `tile_grid_size = 8×8`) on the **L** channel in **LAB** color space.

### 5.2 Deep Learning Architecture (`src/models/lightweight_unet.py`)
A custom **Lightweight U-Net with Squeeze-and-Excitation (SE) Channel Attention** [6]:
- **Encoder (4 levels):** Dual $3\times 3$ Conv–BatchNorm–ReLU blocks + $2\times 2$ MaxPool (`3 → 32 → 64 → 128 → 256` channels).
- **Bottleneck:** Dual $3\times 3$ Conv–BatchNorm–ReLU at `512` channels.
- **Decoder (4 levels):** $2\times 2$ Transposed Convolution + encoder skip concatenation + ConvBlock + **SE Channel Attention** (adaptive channel recalibration).
- **Output Head:** $1\times 1$ Conv + Sigmoid activation constraining predictions to $[0, 1]$.
- **Trainable Parameters:** `7,773,987` (~7.8M).
- *(Reference architecture `RetinexNet` [1] is also implemented in `src/models/retinex_net.py` for future multi-stage Retinex decomposition experiments.)*

### 5.3 Compound Loss Function & Training Setup (`src/models/losses.py`, `src/train.py`)
$$\mathcal{L}_{\text{total}} = 1.0 \cdot \mathcal{L}_1(Y_{\text{pred}}, Y_{\text{gt}}) + 0.5 \cdot \bigl(1 - \text{SSIM}(Y_{\text{pred}}, Y_{\text{gt}})\bigr)$$

- **Optimizer:** Adam (`lr = 1e-4`, `weight_decay = 1e-4`) with Cosine Annealing scheduler.
- **Batch Size:** `4` (256 × 256 patches), early stopping (`patience = 20`), automatic best checkpoint saving (`results/checkpoints/best.pt`), and TensorBoard logging (`results/logs/`).

---

## 6. Experimental Results

### 6.1 Training Progression (6 Epochs — Saved Best Checkpoint)

| Epoch | Train Loss | Val Loss | Val PSNR (dB) ↑ | Val SSIM ↑ |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 0.3500 | 0.3618 | 13.68 | 0.6311 |
| 2 | 0.2824 | 0.2953 | 15.38 | 0.7136 |
| 3 | 0.2622 | 0.2831 | 15.79 | 0.7245 |
| 4 | 0.2476 | 0.2549 | 17.08 | 0.7438 |
| 5 | 0.2370 | 0.2760 | 16.14 | 0.7250 |
| **6 (Best)** | **0.2210** | **0.2171** | **18.79** | **0.7763** |

*Plot saved at [`results/training_curves.png`](./results/training_curves.png).*

### 6.2 Quantitative Benchmark on LOL Test Set (`eval15`, 15 Pairs)

| Category | Method | PSNR (dB) ↑ | SSIM ↑ | Parameters | Latency (CPU) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| Baseline | Original (Unprocessed) | 7.77 | 0.1914 | 0 | 0.0 ms |
| Classical | CLAHE (LAB, `clip = 2.0`) | 9.13 | 0.3565 | 0 | 9.1 ms |
| Classical | Histogram Equalization (YUV) | 14.23 | 0.4247 | 0 | 1.8 ms |
| Classical | Gamma Correction ($\gamma = 0.4$) | 14.53 | 0.6196 | 0 | 0.4 ms |
| **Deep Learning** | **Lightweight U-Net (Ours, Epoch 6)** | **18.79** | **0.7763** | **7.8M** | **~657 ms** |

**Key Takeaway:** Lightweight U-Net outperforms the strongest classical baseline (Gamma Correction) by **+4.26 dB PSNR** and **+0.1567 SSIM**, and improves over unprocessed low-light images by **+11.02 dB PSNR** and **+0.5849 SSIM**.

### 6.3 Pre-Denoising Ablation Study (`results/ablation_summary.csv`)

Evaluating Bilateral, Gaussian, and Non-Local Means (NLM) denoising **before** enhancement across all 15 test pairs:

| Enhancer | Pre-Denoising | PSNR (dB) ↑ | SSIM ↑ | Observation |
| :--- | :---: | :---: | :---: | :--- |
| Gamma (0.4) | None | 14.53 | 0.6196 | Baseline |
| Gamma (0.4) | Bilateral | 14.43 | 0.6045 | Slight drop |
| Gamma (0.4) | **Gaussian** | **14.54** | **0.6550** | **+0.0354 SSIM gain** |
| Gamma (0.4) | NLM | 14.39 | 0.6278 | Slight SSIM gain |
| Histogram Eq. | None | 14.23 | 0.4247 | Heavy noise amplification |
| Histogram Eq. | Bilateral | 14.20 | 0.5531 | +0.1284 SSIM gain |
| Histogram Eq. | Gaussian | 14.32 | 0.5647 | +0.1400 SSIM gain |
| Histogram Eq. | **NLM** | 14.05 | **0.6102** | **+0.1855 SSIM gain** |
| CLAHE | **None** | **9.13** | **0.3565** | Best for CLAHE |
| CLAHE | Bilateral | 8.88 | 0.3049 | Blurs local gradients |
| CLAHE | Gaussian | 8.97 | 0.3328 | Slight drop |
| CLAHE | NLM | 8.84 | 0.3110 | Slight drop |
| **UNET** | **None** | **18.78** | **0.7760** | **Best overall (learned denoising)** |
| UNET | Bilateral | 17.83 | 0.6702 | Distribution shift / over-smoothing |
| UNET | Gaussian | 18.25 | 0.7296 | Slight texture loss |
| UNET | NLM | 18.41 | 0.7042 | Slight texture loss |

**Ablation Conclusion:** Pre-denoising is highly effective before classical global equalization (boosting Histogram Eq. SSIM by **+0.1855** with NLM), whereas the end-to-end trained U-Net performs best directly on raw low-light inputs because it learns joint denoising and relighting internally.

### 6.4 Limitations & Generalization Discussion
- **Indoor Domain Bias:** Because LOL contains primarily indoor scenes (`600 × 400`), applying the indoor-trained U-Net to heavily compressed outdoor night photos with clipped pure-black skies (`RGB = 0`) can cause the model to lift dark skies into grey/purple tones.
- **Future Work:** Train for more epochs on GPU (50–200 epochs), benchmark `RetinexNet`, evaluate cross-domain generalization on **LoLI-Street** [3] and **ExDark** [4], and export to ONNX/TensorRT for real-time edge inference.

---

## 7. Repository Map

```text
Image project/
├── archive/lol_dataset/               # LOL paired dataset (our485 train / eval15 test)
├── configs/
│   ├── classical_config.yaml          # Classical baseline & denoising hyperparameters
│   └── train_config.yaml              # Deep learning model, loss & training settings
├── src/
│   ├── baselines/                     # gamma_correction.py, histogram_equalization.py, clahe.py
│   ├── models/                        # lightweight_unet.py, retinex_net.py, losses.py
│   ├── utils/                         # metrics.py, denoiser.py, visualizer.py
│   ├── dataset.py                     # LOLDataset, UnpairedDataset & DataLoader builder
│   ├── transforms.py                  # Synchronized paired augmentations
│   ├── train.py                       # Training pipeline with TensorBoard & checkpointing
│   ├── evaluate.py                    # Benchmark + pre-denoising ablation script
│   └── infer.py                       # Single-image CLI inference tool
├── notebooks/
│   ├── 01_eda_and_data_inspection.ipynb
│   ├── 02_classical_methods_tuning.ipynb
│   ├── 03_model_training_and_curves.ipynb
│   └── 04_benchmark_and_visualizations.ipynb
├── demo_photos/                       # Top 6 held-out LOL test photos + ground_truth/
│   └── unseen_external/               # 6 unseen external LIME real-world test photos
├── results/
│   ├── checkpoints/best.pt            # Trained Lightweight U-Net weights (Epoch 6)
│   ├── visual_comparisons/            # Side-by-side benchmark & ablation PNG grids
│   ├── metrics_summary.csv            # Main quantitative benchmark results
│   ├── ablation_summary.csv           # Pre-denoising ablation quantitative table
│   ├── training_history.json          # Saved per-epoch training history
│   └── training_curves.png            # Loss, PSNR & SSIM training curves
├── app.py                             # Interactive Streamlit Web UI
├── gui.py                             # Native Windows Tkinter Desktop GUI
├── generate_report.py                 # Automated .docx academic report generator
├── Low_Light_Image_Enhancement_Project_Report.docx
├── PROJECT.md                         # This comprehensive project document
├── README.md                          # Quick-start repository guide
└── requirements.txt                   # Python dependencies
```

---

## 8. How to Run & Demo Guide

### Install Dependencies
```powershell
python -m pip install -r requirements.txt
```

### Live Demo Option A — Streamlit Web App (Recommended)
```powershell
streamlit run app.py
```
- Upload any photo from `demo_photos/` (held-out LOL test set) or `demo_photos/unseen_external/` (100% unseen LIME photos).
- Switch between **Lightweight U-Net**, **CLAHE**, **Histogram Equalization**, **Gamma Correction**, or **Compare All Methods (Side-by-Side)**.
- Toggle the optional **Pre-Denoising Filter** in the sidebar to demonstrate the ablation study live.

### Live Demo Option B — Standalone Desktop GUI
```powershell
python gui.py
```
- Opens directly into `demo_photos/`, supports full Unicode/Arabic Windows paths, displays instant before/after comparisons, and saves enhanced PNG/JPG outputs.

### Reproducing All Benchmarks, Ablation & Report
```powershell
# 1. Run full evaluation + pre-denoising ablation study
python src/evaluate.py --methods all --ablation

# 2. Train model from scratch (optional — checkpoint already saved at results/checkpoints/best.pt)
python src/train.py --config configs/train_config.yaml

# 3. Enhance a single image from CLI
python src/infer.py --image "demo_photos/demo_1_669.png" --method unet --checkpoint "results/checkpoints/best.pt"

# 4. Regenerate the .docx report
python generate_report.py
```

---

## 9. References

1. C. Wei, W. Wang, W. Yang, and J. Liu, *"Deep Retinex Decomposition for Low-Light Enhancement,"* in Proc. British Machine Vision Conference (BMVC), 2018.
2. *"Low-Light Image and Video Enhancement: A Comprehensive Survey and Beyond,"* arXiv:2212.10772.
3. *"LoLI-Street: Benchmarking Low-Light Image Enhancement and Beyond,"* in Proc. Asian Conference on Computer Vision (ACCV), 2024.
4. Y. P. Loh and C. S. Chan, *"Getting to Know Low-light Images with The Exclusively Dark Dataset,"* Computer Vision and Image Understanding, 2019.
5. Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli, *"Image Quality Assessment: From Error Visibility to Structural Similarity,"* IEEE Transactions on Image Processing, vol. 13, no. 4, pp. 600–612, 2004.
6. J. Hu, L. Shen, and G. Sun, *"Squeeze-and-Excitation Networks,"* in Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2018.
7. X. Guo, Y. Li, and H. Ling, *"LIME: Low-Light Image Enhancement via Illumination Map Estimation,"* IEEE Transactions on Image Processing, vol. 26, no. 2, pp. 982–993, 2017.
