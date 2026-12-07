# Low-Light Image Enhancement

**ARTI 308: Machine Learning — Course Project**  
*Imam Abdulrahman Bin Faisal University — College of Computer Sciences and Information Technology*

## Project Overview
This project implements and benchmarks **classical image enhancement methods** (Gamma Correction, Histogram Equalization, CLAHE) against a **lightweight deep learning model** (Lightweight U-Net with Squeeze-and-Excitation channel attention) on the **LOL (Low-Light) dataset**, along with a quantitative **pre-denoising ablation study** (Bilateral, Gaussian, Non-Local Means) and interactive **Web & Desktop UIs**.

### Team Members
| No. | Name | Student ID | Role |
| :---: | :--- | :---: | :--- |
| 1 | Ibrahim Yousef Alyahya | 2240002989 | Project Lead & ML Training Pipeline |
| 2 | Kadhem Saleh Alhadab | 2240006941 | Data Engineering & Augmentations |
| 3 | Habeeb Riyadh Alfardan | 2240007191 | Classical Baselines (Gamma, HE, CLAHE) |
| 4 | Mohammed Rubayyi Alabdrabulridha | 2240002910 | Model Architecture (Lightweight U-Net) |
| 5 | Ali Mohammed Alrubh | 2240001145 | Evaluation Metrics, Ablation & Visualization |

---

## Benchmark Results (LOL `eval15` Test Set)

| Method | Category | PSNR (dB) ↑ | SSIM ↑ | Parameters | Latency (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Original (Unprocessed) | Baseline | 7.77 | 0.1914 | 0 | 0.0 ms |
| CLAHE (clip = 2.0) | Classical | 9.13 | 0.3565 | 0 | 9.1 ms |
| Histogram Equalization (YUV) | Classical | 14.23 | 0.4247 | 0 | 1.8 ms |
| Gamma Correction ($\gamma$ = 0.4) | Classical | 14.53 | 0.6196 | 0 | 0.4 ms |
| **Lightweight U-Net (Ours, Epoch 6)** | **Deep Learning** | **18.79** | **0.7763** | **7.8M** | **~657 ms** |

---

## Project Structure

```text
Image project/
├── archive/lol_dataset/          # LOL dataset: our485 (485 train) & eval15 (15 test)
├── configs/
│   ├── classical_config.yaml     # Gamma, HE, CLAHE & denoising hyperparameters
│   └── train_config.yaml         # U-Net / RetinexNet training configuration
├── src/
│   ├── baselines/                # gamma_correction.py, histogram_equalization.py, clahe.py
│   ├── models/                   # lightweight_unet.py, retinex_net.py, losses.py
│   ├── utils/                    # metrics.py, visualizer.py, denoiser.py
│   ├── dataset.py                # LOLDataset & DataLoader builder
│   ├── transforms.py             # Synchronized paired augmentations
│   ├── train.py                  # Training loop with checkpointing & TensorBoard
│   ├── evaluate.py               # Benchmark & pre-denoising ablation script
│   └── infer.py                  # Single-image inference CLI
├── notebooks/                    # 4 executed Jupyter notebooks (EDA, tuning, curves, benchmark)
├── results/
│   ├── checkpoints/best.pt       # Saved best Lightweight U-Net weights
│   ├── visual_comparisons/       # Side-by-side benchmark & ablation comparison figures
│   ├── metrics_summary.csv       # Quantitative benchmark table
│   ├── ablation_summary.csv      # Quantitative pre-denoising ablation table
│   └── training_curves.png       # Loss, PSNR, and SSIM training curves
├── app.py                        # Interactive Streamlit Web UI
├── gui.py                        # Native Tkinter Desktop GUI
├── generate_report.py            # Script to regenerate the .docx project report
├── Low_Light_Image_Enhancement_Project_Report.docx
├── requirements.txt
└── README.md
```

---

## Setup

```powershell
# 1. (Optional) Create & activate virtual environment
python -m venv venv
venv\Scripts\activate

# 2. Install dependencies
python -m pip install -r requirements.txt
```

---

## Usage

### Launch Interactive Web UI (Recommended)
```powershell
streamlit run app.py
```

### Launch Native Desktop GUI
```powershell
python gui.py
```

### Run Full Benchmark + Pre-Denoising Ablation Study
```powershell
python src/evaluate.py --methods all --ablation
```

### Run Classical Baselines Only
```powershell
python src/evaluate.py --methods classical --classical_config configs/classical_config.yaml
```

### Train Deep Learning Model
```powershell
python src/train.py --config configs/train_config.yaml
```

### Single-Image CLI Inference
```powershell
python src/infer.py --image "archive/lol_dataset/eval15/low/1.png" --method unet --checkpoint "results/checkpoints/best.pt"
```

### Regenerate Project Report (`.docx`)
```powershell
python generate_report.py
```

---

## Documentation
- **Full Technical & Academic Documentation:** [`docs/DOCUMENTATION.md`](./docs/DOCUMENTATION.md)
- **Course Project Summary & Milestone Tracker:** [`PROJECT.md`](./PROJECT.md)
- **Formatted Submission Report:** [`Low_Light_Image_Enhancement_Project_Report.docx`](./Low_Light_Image_Enhancement_Project_Report.docx)

## License
Academic use only — ARTI 308 Course Project.
