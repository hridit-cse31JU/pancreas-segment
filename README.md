# Standard 2D U-Net for MSD Task07 Pancreas Segmentation

A clean, modular, reproducible PyTorch baseline for **3-class pancreatic CT segmentation** on the **Medical Segmentation Decathlon (MSD) Task07 Pancreas** dataset:

- **Class 0**: Background
- **Class 1**: Pancreas
- **Class 2**: Pancreatic mass (tumor)

This repository is structured for **local development in VS Code**, **version control via GitHub**, and **GPU training on Kaggle**.

---

## 1. Project Architecture

```text
pancreas-segment/
├── configs/
│   └── default.yaml           # All dataset, model, training, and evaluation settings
├── data/
│   ├── __init__.py
│   ├── preprocessing.py       # Canonical RAS loading, HU clipping, Z-score norm, 2D augs
│   ├── splitting.py           # Stratified patient-level 70/15/15 split (splits.json)
│   └── dataset.py             # Lazy-loading 2D slice Dataset with bounded LRU cache
├── models/
│   ├── __init__.py
│   └── unet.py                # Conventional 2D U-Net (7,759,587 params at base=32)
├── training/
│   ├── __init__.py
│   ├── losses.py              # Multiclass CE + Foreground Soft Dice (classes 1 & 2)
│   ├── metrics.py             # Patient-level Dice, IoU, Precision, Recall, HD95 (mm)
│   ├── checkpoint.py          # Full-state checkpointing for Kaggle session resume
│   └── trainer.py             # Training/val loop, AMP, LR scheduler, early stopping
├── evaluation/
│   ├── __init__.py
│   └── evaluate.py            # 2D-to-3D reconstruction, NIfTI export, metrics & overlays
├── scripts/
│   ├── inspect_dataset.py     # Dataset audit, label/slice stats, sample PNG overlays
│   ├── create_splits.py       # Generate and verify splits.json
│   ├── train.py               # Train or resume training
│   └── evaluate.py            # Evaluate checkpoint on internal held-out split
├── tests/
│   ├── __init__.py
│   ├── test_unet.py           # Standard 2D U-Net architecture unit tests
│   └── test_pipeline.py       # End-to-end synthetic NIfTI pipeline tests
├── requirements.txt           # Platform-friendly dependencies (PyTorch installed per platform)
├── .gitignore                 # Excludes NIfTI scans, archives, checkpoints, and outputs
└── README.md
```

---

## 2. Dataset Structure (MSD Task07 Pancreas)

Expected directory layout under your dataset root:

```text
Task07_Pancreas/
├── imagesTr/      # Labelled 3D CT volumes (.nii.gz)
├── labelsTr/      # Ground-truth 3D masks (.nii.gz), labels {0, 1, 2}
├── imagesTs/      # Official 139 unlabelled test volumes (NOT used for supervised eval)
└── dataset.json
```

> **Note:** Official `imagesTs/` scans do not have public ground-truth labels. All quantitative evaluation uses an internal **patient-level 70% / 15% / 15% split** carved out of `imagesTr`/`labelsTr`.

---

## 3. Required Python Libraries & Local Setup

### Local Setup (CPU / VS Code)

1. Install Python dependencies (PyTorch is intentionally omitted from `requirements.txt` so Kaggle keeps its preinstalled CUDA PyTorch build):

```bash
pip install -r requirements.txt
```

2. Install PyTorch appropriate for your local machine (for CPU-only local laptops):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

3. Run the verification tests (uses small synthetic NIfTI files; does **not** require the full MSD dataset):

```bash
python -m pytest -v
```

---

## 4. Dataset Path Configuration

Never hardcode local paths in code. You can specify the dataset location in three ways (highest priority first):

1. **CLI flag**: `--data-root /path/to/Task07_Pancreas`
2. **Environment variable**: `MSD_DATA_ROOT=/path/to/Task07_Pancreas`
3. **YAML config**: `paths.data_root` in `configs/default.yaml`

---

## 5. Pipeline Usage

### A. Inspect Dataset

Audits matched/missing image-mask pairs, dimensions, voxel spacing, intensity distributions, label values, tumor-positive patient counts, slice distributions (pancreas, mass, both, neither), and generates PNG overlays:

```bash
python scripts/inspect_dataset.py --config configs/default.yaml --data-root /path/to/Task07_Pancreas --output-dir ./outputs/inspection
```

### B. Patient-Level Splitting

Creates a reproducible, mass-stratified 70/15/15 split at the **patient level** (never leaking slices from the same patient across splits) and writes `splits.json`:

```bash
python scripts/create_splits.py --config configs/default.yaml --data-root /path/to/Task07_Pancreas --output-dir ./outputs/baseline_unet
```

### C. Training & Validation

- **Preprocessing**: Reorients CT and mask to canonical RAS, extracts 2D axial slices along the superior-inferior axis, preserves native spatial resolution by default, clips CT intensities to `[-200, 300]` HU (experimental initial setting configurable in `configs/default.yaml`), and applies per-volume Z-score normalization.
- **Augmentation (train only)**: Synchronized lossless flips and 90-degree rotations (no interpolation on masks). Validation and test sets have no random augmentation.
- **Loss**: Configurable `CrossEntropyLoss + ForegroundSoftDiceLoss` (Dice computed over classes `1` and `2` only).
- **Model selection**: Selects `best_model.pth` by **validation pancreatic mass Dice on ground-truth-positive validation patients**. Reports false positives on tumor-negative validation patients separately.
- **Hardware support**: Automatically uses CUDA + AMP mixed precision when available, and falls back to CPU locally.

```bash
python scripts/train.py --config configs/default.yaml --data-root /path/to/Task07_Pancreas --output-dir ./outputs/baseline_unet
```

### D. Resuming After Disconnect

Every epoch saves `last_checkpoint.pth` containing model weights, optimizer state, scheduler state, AMP scaler state, epoch, best metric, seed, and config. To resume:

```bash
python scripts/train.py --config configs/default.yaml --data-root /path/to/Task07_Pancreas --output-dir ./outputs/baseline_unet --resume ./outputs/baseline_unet/last_checkpoint.pth
```

### E. 3D Patient-Level Evaluation

Reconstructs full 3D predicted volumes slice-by-slice in original order, exports NIfTI predictions preserving spatial geometry, saves qualitative CT/GT/prediction overlays, and computes volumetric Dice, IoU, Precision, Recall, and HD95 (mm) separately for tumor-positive and tumor-negative patients:

```bash
python scripts/evaluate.py --config configs/default.yaml --data-root /path/to/Task07_Pancreas --checkpoint ./outputs/baseline_unet/best_model.pth --output-dir ./outputs/baseline_unet --split test
```

---

## 6. Running on Kaggle (NVIDIA GPU)

1. Attach the MSD Task07 Pancreas Kaggle dataset to your notebook (mounted read-only under `/kaggle/input/...`).
2. Save all outputs, `splits.json`, logs, and checkpoints under `/kaggle/working/` (input directories are read-only, and `/kaggle/working/` persists for notebook output download or Save Version).
3. **Never put GitHub tokens, API keys, or credentials inside notebooks or source files.**

Example Kaggle notebook cells:

```python
!git clone YOUR_GITHUB_REPOSITORY_URL
%cd pancreas-segment
!pip install -r requirements.txt
```

```python
!python scripts/inspect_dataset.py --data-root /kaggle/input/YOUR_DATASET_PATH --output-dir /kaggle/working/inspection
```

```python
!python scripts/create_splits.py --config configs/default.yaml --data-root /kaggle/input/YOUR_DATASET_PATH --output-dir /kaggle/working/results
```

```python
!python scripts/train.py --config configs/default.yaml --data-root /kaggle/input/YOUR_DATASET_PATH --output-dir /kaggle/working/results
```

To resume an interrupted Kaggle session (assuming `last_checkpoint.pth` and `splits.json` are restored to `/kaggle/working/results` or attached from a previous Kaggle notebook output):

```python
!python scripts/train.py --config configs/default.yaml --data-root /kaggle/input/YOUR_DATASET_PATH --output-dir /kaggle/working/results --resume /kaggle/working/results/last_checkpoint.pth
```

Evaluate the best checkpoint on the held-out internal test split:

```python
!python scripts/evaluate.py --config configs/default.yaml --data-root /kaggle/input/YOUR_DATASET_PATH --checkpoint /kaggle/working/results/best_model.pth --output-dir /kaggle/working/results --split test
```

---

## 7. GitHub Workflow

1. Check status before committing to ensure no `.nii.gz`, `.tar`, `.pth`, or output artifacts are staged (protected by `.gitignore`):

```bash
git status
```

2. Commit and push code/configs cleanly:

```bash
git add .
git commit -m "Implement standard 2D U-Net baseline pipeline"
git push origin main
```
