# SoPro-AD

Official implementation of **SoPro-AD: Spherical Soft-Prototype Proportions and Quantile-Contrast Scoring for Logical Anomaly Detection** (Ruiming Zhu and Xingmou Liu).

## Overview

**SoPro-AD** is a training-free, zero-extra-backbone plug-in framework built on top of frozen single-stream EfficientAD / PUAD models. Without auxiliary segmentation networks, manual masks, or extra vision foundation models, it reuses only the native `56×56` distillation error maps and Student features from the existing forward pass:

1. **Quantile-Contrast Scoring (QCS)**: Moves linear quantile normalization and local/global branch fusion to the native `56×56` feature resolution (cutting normalized pixels by `95.2%` with lossless pixel-level AU-sPRO) and replaces the single-pixel maximum with the image-level contrast score `q_0.999(M_56) - q_0.50(M_56)`.
2. **Spherical Soft-Prototype Proportion (SSPP)**: Strips feature magnitude via `ℓ2`-normalization, learns `K = 32` unit direction prototypes on normal training images via spherical `K`-means++, averages temperature-scaled (`T = 30`) cosine soft assignments over all `3,136` spatial locations into a translation-invariant proportion vector `p`, and computes its anomaly score via Ledoit–Wolf shrinkage covariance and Mahalanobis distance.
3. **Validation Calibration & Fusion**: Standardizes each branch on normal validation images only and fuses them with a single category-shared weight `w = 0.20`.

## Main Results on MVTec LOCO AD

| Variant | Logical AUROC (%) | Structural AUROC (%) | Mean AUROC (%) | T4 FP16 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: |
| PUAD (orig) | 93.74 | 95.91 | 94.83 | 19.05 |
| + 56×56 norm | 93.70 | **95.93** | 94.81 | **18.88** |
| + QCS | 94.18 | 95.55 | 94.86 | 19.01 |
| **+ SSPP (SoPro-AD)** | **94.98** | 95.37 | **95.17** | 19.11 |

## Repository Structure

```text
SoPro-AD/
├── sopro_ad/
│   ├── __init__.py          # Public API exports
│   └── core.py              # QCS, SSPP (spherical K-means++, Ledoit-Wolf Mahalanobis), & validation fusion
├── evaluate_mvtec_loco.py   # End-to-end MVTec LOCO AD evaluation & ablation runner
├── benchmark_latency.py     # FP16 inference latency benchmark
├── requirements.txt         # Python dependencies
└── LICENSE                  # MIT License
```

## Installation

1. Install PyTorch matching your CUDA toolkit (tested with Python 3.10+, PyTorch 2.8.0+cu128):
   ```bash
   pip install -r requirements.txt
   ```
2. Clone the official [PUAD](https://github.com/suga93/PUAD) repository and download the official pretrained EfficientAD / PUAD weights for MVTec LOCO AD.
3. Download the [MVTec LOCO AD](https://www.mvtec.com/company/research/datasets/mvtec-loco) dataset.

## Usage

### Reproduce MVTec LOCO AD Evaluation & Ablations

```bash
python evaluate_mvtec_loco.py \
  --data-root /path/to/MVTec_LOCO \
  --models-dir /path/to/mvtec_loco_ad_models \
  --puad-repo /path/to/PUAD \
  --size m \
  --K 32 \
  --T 30.0 \
  --w 0.20 \
  --output-dir outputs
```

To compare prototype weighting strategies (`direction`, `norm`, `fg_gated`):

```bash
python evaluate_mvtec_loco.py \
  --data-root /path/to/MVTec_LOCO \
  --models-dir /path/to/mvtec_loco_ad_models \
  --puad-repo /path/to/PUAD \
  --mode norm
```

### Benchmark Inference Latency (FP16)

```bash
python benchmark_latency.py --K 32 --T 30.0 --device cuda
```

## License

Released under the [MIT License](LICENSE).
