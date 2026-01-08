# Multi-Task Segmentation Model (DeepGlobe Land Cover + xBD Damage) — Architecture & Training Plan

This document defines the **single multi-task model** that learns from two datasets with different inputs and labels:

- **DeepGlobe land cover**: input **3-ch RGB**, output **7 classes** (with `ignore_index=6` for Unknown/Void)
- **xBD building damage**: input **6-ch (pre+post RGB)**, output **5 classes** (0..4)

We use:
- **Task-specific stems (input adapters)**
- **One shared encoder (the multi-task "core")**
- **Task-specific decoders/heads**

---

## 1) Data Sources & Splits (metadata-driven)

**Single source of truth:** metadata CSVs (no folder scanning)
- DeepGlobe: `data/metadata/master_registry.csv` with column `split ∈ {train, valid, test}`
- xBD: `data/metadata/xbd_master_registry.csv` with columns like `tier`, `file_path`, `mask_path`, `pixel_distribution`, …

**Split logic (as implemented):**
- DeepGlobe: `train/valid/test` from `master_registry.csv`
- xBD:
  - **train:** `tier3`
  - **val:** `hold`
  - (tier1 excluded for training in this plan)

---

## 2) Normalization (per dataset, from train split only)

Normalization stats file:
- `data/metadata/normalization_stats.json`
- Stored means/stds are computed from:
  - DeepGlobe **train** tiles (3 channels)
  - xBD **tier3** tiles (6 channels), and also `pre` (0–2) + `post` (3–5)

**DeepGlobe (RGB)**
- mean: `[0.4080886, 0.3789035, 0.2812553]`
- std:  `[0.1470957, 0.1147420, 0.1049465]`

**xBD (6-ch, pre+post)**
- mean: `[0.3482405, 0.3528559, 0.2668018, 0.3392102, 0.3440990, 0.2609190]`
- std:  `[0.1845983, 0.1475668, 0.1368302, 0.1719202, 0.1415707, 0.1300348]`

Used in:
- `src/data/transforms/transforms.py` via Albumentations `Normalize(...)`

---

## 3) Transforms / Augmentations (task-safe)

Transforms are **mask-safe** (avoid interpolation artifacts):
- Geometry: `HorizontalFlip`, `VerticalFlip`, `RandomRotate90`
- No arbitrary angle rotations for masks.
- xBD: augmentations are **paired** automatically because input is one 6-channel tensor (pre+post concatenated).

DeepGlobe train:
- mild `RandomBrightnessContrast`, `GaussNoise`
xBD train:
- conservative `RandomBrightnessContrast`

Validation:
- only normalization + `ToTensorV2`

---

## 4) xBD Sampling Strategy (imbalance handling)

xBD is highly imbalanced (background/no-damage dominates).
We handle imbalance *before losses* using a **WeightedRandomSampler** driven by metadata `pixel_distribution`:

- If `major/destroyed` pixels exist → weight = **6.0**
- Else if any damage pixels exist → weight = **3.0**
- Else → weight = **1.0**

Optional extreme-background filter exists (keep probability default 0.15).

Implementation:
- `src/data/sampling.py` (`create_xbd_weighted_sampler`, `get_xbd_sampler`)
- Filtered to **train tiers = ['tier3']**.

---

## 5) Metrics & Evaluation Targets

Metrics are computed via confusion-matrix accumulation (stable across batches):

### DeepGlobe (Land Cover)
- per-class IoU
- **mIoU** (excluding ignore_index=6)
- **Dice macro** (excluding ignore_index=6)
- pixel accuracy

### xBD (Damage)
- per-class IoU/Dice
- macro IoU/Dice
- explicit reporting for:
  - **Major (class 3)**
  - **Destroyed (class 4)**

Implementation:
- `src/utils/metrics.py`

---

## 6) Smoke Test (data pipeline sanity)

Script:
- `src/data/smoke_test_dataloading.py`

Checks:
- sample loading from metadata splits
- transforms applied
- shapes/dtypes:
  - DeepGlobe: image `[3,512,512]`, mask `[512,512]`
  - xBD: image `[6,512,512]`, mask `[512,512]`
- class ID ranges:
  - DeepGlobe: 0..6
  - xBD: 0..4

---

# 7) Model Architecture (Multi-Task, One Network)

## High-Level Diagram


