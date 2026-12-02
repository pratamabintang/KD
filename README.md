# Region-Level Sufficiency in Efficient Landslide Detection: Knowledge Distillation Meets Model Optimization

[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE) [![Reproducible Research](https://img.shields.io/badge/reproducibility-complete-blue.svg)](#replication-guide)

Modular TensorFlow/Keras implementation accompanying the paper *"Region-Level Sufficiency in Efficient Landslide Detection: Knowledge Distillation Meets Model Optimization"*.

- Teacher model: Full-capacity 5-level Plain U-Net (`[64, 128, 256, 512, 1024]`, 26.68M parameters, 25.43 GFLOPs) on 3-band optical RGB (`B4, B3, B2`)
- Student model: Compact Plain U-Net (`f=32`, `[32, 32, 64, 64, 128]`, 0.530M parameters before pruning → 0.194M parameters after HRank pruning)
- Compression pipeline: Online FitNets encoder hints (`1×1` training-only adapters) + binary DIST relational output distillation + topology-aware 14-unit HRank structured filter pruning
- Dataset: [Landslide4Sense](https://www.iarai.ac.at/landslide4sense/) (3-band Sentinel-2 RGB `B4, B3, B2`, [archive](https://drive.google.com/file/d/1NoEna8RcN3fpmA-OoDfj1saUvWS7Udzk/view?usp=drive_link))
- Authors: Abyasa Saifaji, Ananda Bintang Pratama*, and Christiano Bryan Budiman (Department of Informatics, Universitas Diponegoro)
- Year: 2026

## Project summary

Automated landslide mapping on unmanned aerial vehicles (UAVs) and embedded field stations requires compact models that preserve reliable scar localization under strict memory and compute budgets. This repository provides the full training, distillation, structured pruning, recovery fine-tuning, dual-family evaluation, Kaggle replication scripts, and 300 DPI paper figure generation pipeline used to isolate and test the interaction between online multi-level knowledge distillation (KD) and HRank filter pruning under region-level sufficiency metrics.

## Pipeline overview

1. **Stage 1 — Teacher training:** Train the full-capacity `[64, 128, 256, 512, 1024]` Plain U-Net teacher on optical RGB patches (`B4, B3, B2`) under soft Dice loss (`train.py`).
2. **Stage 2 — Online multi-level KD:** Train a compact `f=32` student online under the frozen teacher using soft Dice supervision, five `1×1` FitNets encoder hints (MSE), and output-level binary DIST (`train_kd.py`), alongside an undistilled direct baseline (`train.py`).
3. **Stage 3 — HRank structured pruning & recovery:** Rank filters across all 14 prunable units by sample-averaged activation matrix rank, slice skip-coupled encoder/decoder channels (mitigated `0.25` bottleneck rate, `0.50` elsewhere), and fine-tune the thinned network (`prune_student.py`).
4. **Dual-family evaluation:** Score every checkpoint with Family 1 region-level sufficiency metrics (`Tolerant IoU @ τ=0.5`, `Centroid Hit`, `Dilated Recall @ α=0.1`, and `Empty-Patch FP Rate`, stratified by small/medium/large scar extent) alongside Family 2 pixel-overlap metrics and analytical deployment cost (`Params`, `FLOPs`, `FP32 Weight Size`).

## Main results

Test-set performance on Landslide4Sense optical RGB patches (mean ± standard deviation across seeds `42, 43, 44`; teacher fixed at seed `42`):

| Model | Tolerant IoU (`τ=0.5`) | Centroid Hit | Dilated Recall (`α=0.1`) | Empty-Patch FP | Micro IoU | Params (M) | FLOPs (G) | Weight Size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Teacher | `33.71%` | `22.85%` | `76.01%` | `58.94%` | `37.02%` | `26.68` | `25.43` | `101.76` |
| Student (Direct) | `31.71 ± 1.77%` | `24.22 ± 1.88%` | `69.86 ± 6.05%` | `43.35 ± 2.01%` | `35.07 ± 1.66%` | `0.530` | `1.701` | `2.02` |
| Student (KD) | `33.96 ± 0.94%` | `26.53 ± 1.59%` | `71.40 ± 2.51%` | `48.92 ± 4.10%` | `37.83 ± 0.61%` | `0.530` | `1.701` | `2.02` |
| Student (Direct + Pruned) | `28.90 ± 1.70%` | `26.03 ± 3.08%` | `68.82 ± 6.42%` | `43.47 ± 14.38%` | `35.56 ± 1.59%` | `0.194` | `0.442` | `0.74` |
| Student (KD + Pruned) | `32.65 ± 0.43%` | `28.53 ± 2.63%` | `69.96 ± 2.80%` | `46.89 ± 5.77%` | `37.60 ± 0.51%` | `0.194` | `0.442` | `0.74` |

HRank bottleneck and recovery ablation (`Seed 42`, `Mitigated 0.25` vs. `Uniform 0.50` bottleneck rate):

| Bottleneck Rate | Recovery Objective | Tolerant IoU (`τ=0.5`) | Centroid Hit | Dilated Recall (`α=0.1`) | Micro IoU | Params (M) | FLOPs (G) |
|---|---|---:|---:|---:|---:|---:|---:|
| Uniform (`0.50`) | Task-only (soft Dice) | `31.46%` | `28.46%` | `64.56%` | `35.37%` | `0.133` | `0.433` |
| Uniform (`0.50`) | Multi-level KD | `32.40%` | `27.34%` | `71.43%` | `38.39%` | `0.133` | `0.433` |
| Mitigated (`0.25`) | Task-only (soft Dice) | `23.41%` | `32.21%` | `52.65%` | `32.70%` | `0.194` | `0.442` |
| Mitigated (`0.25`) | Multi-level KD | `32.40%` | `28.65%` | `71.39%` | `38.02%` | `0.194` | `0.442` |

## Repository contents

```text
.
├── configs/
│   ├── train_unet_teacher.yaml         # Full-capacity [64..1024] Plain U-Net teacher config
│   ├── train_unet_student.yaml         # Compact f=32 Plain U-Net direct baseline config
│   ├── train_unet_kd.yaml              # Online FitNets + binary DIST distillation config
│   └── prune_unet.yaml                 # 14-unit HRank pruning + recovery fine-tuning config
├── figures/                            # 300 DPI paper figures (fig3_1..fig4_3) + sample log
├── kaggle/
│   ├── kernel_unet/                    # Stage 1–2 teacher & student baselines on Kaggle
│   ├── kernel_unet_exp/                # 2×2+1 matrix (Direct+Pruned & KD+Pruned, seed 42)
│   ├── kernel_unet_multiseed/          # Multi-seed replication (seeds 43, 44)
│   ├── kernel_unet_ablation/           # Table 4.4 KD & Table 4.5 HRank ablation sweeps
│   └── kernel_unet_figures/            # Dataset overlay & prediction figure generator
├── uag/
│   ├── __init__.py
│   ├── config.py                       # Unified CLI / YAML argument parser
│   ├── kd.py                           # Online FitNets + binary DIST trainer
│   ├── losses.py                       # Soft Dice, FitNets feature loss, and binary DIST loss
│   ├── metrics.py                      # Dataset-level (micro) pixel metrics
│   ├── region_metrics.py               # Region-level sufficiency suite & FLOPs/params estimator
│   ├── utils.py                        # Seeding, JSON I/O, plotting, environment logging
│   ├── data/
│   │   ├── __init__.py
│   │   └── landslide4sense.py          # Landslide4Sense HDF5 dataset & augmentation pipeline
│   ├── models/
│   │   ├── __init__.py
│   │   ├── attention_unet.py           # Shared convolutional block helpers
│   │   ├── dual_branch.py              # Model factory registration module
│   │   └── unet.py                     # Parameterizable 14-unit Plain U-Net architecture
│   └── pruning/
│       ├── __init__.py
│       └── hrank.py                    # SVD rank scoring & topology-aware U-Net channel slicing
├── generate_paper_figures.ipynb        # Notebook reproducing all paper architecture & result plots
├── prune_student.py                    # Stage 3 HRank structured pruning & recovery CLI
├── test.py                             # Split evaluation CLI (pixel + region sufficiency)
├── train.py                            # Teacher and direct student training CLI
├── train_kd.py                         # Online multi-level KD training CLI
├── CITATION.cff                        # Standardized citation metadata
├── LICENSE                             # MIT License
└── requirements.txt                    # Python dependencies
```

## Getting started

### 1. Setup

#### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

#### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Train the teacher and direct baseline

```bash
python train.py --config configs/train_unet_teacher.yaml --data-root datasets/landslide4senses --eval-test
python train.py --config configs/train_unet_student.yaml --data-root datasets/landslide4senses --eval-test
```

### 3. Train the distilled student (FitNets + binary DIST)

```bash
python train_kd.py --config configs/train_unet_kd.yaml \
  --teacher-run-dir runs/unet_teacher_rgb_64_1024 \
  --data-root datasets/landslide4senses --eval-test
```

### 4. Apply HRank structured pruning and recovery fine-tuning

```bash
# Prune & recover the distilled student (mitigated 0.25 bottleneck, 0.50 elsewhere)
python prune_student.py --config configs/prune_unet.yaml \
  --student-run-dir runs/unet_student_kd_rgb_f32 \
  --teacher-run-dir runs/unet_teacher_rgb_64_1024 \
  --data-root datasets/landslide4senses --eval-test

# Prune & recover the direct baseline without distillation
python prune_student.py --config configs/prune_unet.yaml \
  --student-run-dir runs/unet_student_direct_rgb_f32 \
  --teacher-run-dir "" \
  --data-root datasets/landslide4senses --eval-test
```

### 5. Evaluate saved checkpoints

```bash
python test.py --run-dir runs/unet_student_kd_pruned_rgb_f32 \
  --data-root datasets/landslide4senses --split test
```

## Replication guide

- **Seed replication:** Pass `--seed 42`, `43`, or `44` to `train.py`, `train_kd.py`, and `prune_student.py`. Every run records `config.json`, `environment.json`, `test_metrics.json`, and `region_metrics.json`.
- **Kaggle scripts:** Standalone scripts in `kaggle/` reproduce the teacher/student baselines (`kernel_unet/`), the `2×2+1` factorial matrix (`kernel_unet_exp/`), multi-seed runs (`kernel_unet_multiseed/`), component and bottleneck ablations (`kernel_unet_ablation/`), and dataset overlay figures (`kernel_unet_figures/`).
- **Paper figures:** Architecture, interaction, and Pareto figures are pre-generated in `figures/` (`300 DPI`) and reproducible via `generate_paper_figures.ipynb`.

## Data layout

The dataset is sourced from the official [Landslide4Sense benchmark](https://www.iarai.ac.at/landslide4sense/) (Ghorbanzadeh et al., 2022, [DOI](https://doi.org/10.1109/TGRS.2022.3215209)). You can download the exact preprocessed HDF5 archive used by the replication scripts from [Google Drive](https://drive.google.com/file/d/1NoEna8RcN3fpmA-OoDfj1saUvWS7Udzk/view?usp=drive_link):

```bash
gdown --fuzzy "https://drive.google.com/file/d/1NoEna8RcN3fpmA-OoDfj1saUvWS7Udzk/view?usp=drive_link" -O dataset.zip
```

After extraction, the training and evaluation scripts expect the Landslide4Sense HDF5 directory structure below:

```text
datasets/landslide4senses/
├── images/
│   ├── train/image_<k>.h5      # key 'img', shape (128, 128, 14)
│   ├── val/image_<k>.h5        # or validation/
│   └── test/image_<k>.h5
├── annotations/
│   ├── train/mask_<k>.h5       # key 'mask', shape (128, 128)
│   ├── val/mask_<k>.h5         # or validation/
│   └── test/mask_<k>.h5
└── blacklist.txt               # optional excluded sample indices
```

By default, all paper configurations select optical RGB bands `--bands 3,2,1` (Sentinel-2 B4, B3, B2) and apply Landslide4Sense dataset-wide channel standardization (`--norm l4s`).

## References

- O. Ghorbanzadeh, Y. Xu, P. Ghamisi, M. K. Kopp, and D. P. Kreil, *"Landslide4Sense: Reference benchmark data and deep learning models for landslide detection,"* IEEE Transactions on Geoscience and Remote Sensing, vol. 60, pp. 1–17, 2022.
- O. Ronneberger, P. Fischer, and T. Brox, *"U-Net: Convolutional networks for biomedical image segmentation,"* MICCAI, pp. 234–241, 2015.
- A. Romero, N. Ballas, S. E. Kahou, A. Chassang, C. Gatta, and Y. Bengio, *"FitNets: Hints for thin deep nets,"* ICLR, 2015.
- T. Huang, S. You, F. Wang, C. Qian, and C. Xu, *"Knowledge distillation from a stronger teacher,"* NeurIPS, vol. 35, 2022.
- M. Lin et al., *"HRank: Filter pruning using high-rank feature map,"* CVPR, 2020.

## Citation

Please cite this repository if you use our code or evaluation protocol in your research:

```bibtex
@software{saifaji2026kd,
  title  = {Region-Level Sufficiency in Efficient Landslide Detection: Knowledge Distillation Meets Model Optimization},
  author = {Saifaji, Abyasa and Pratama, Ananda Bintang and Budiman, Christiano Bryan},
  year   = {2026},
  url    = {https://github.com/pratamabintang/KD}
}
```
