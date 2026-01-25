# Project Report: Multi-Task Satellite Segmentation

This document provides a comprehensive overview of the multi-task satellite segmentation
project, covering all modules from data preprocessing through training to inference.
It documents the folder structure, each file, and every function inside those files,
including how they relate to each other and whether they are active or unused.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Architecture Summary](#architecture-summary)
3. [Preprocessing Overview](#preprocessing-overview-end-to-end-flow)
4. [Data Loading, Splits, and Transforms](#data-loading-splits-and-transforms)
5. [Sampling and Imbalance Handling](#sampling-and-imbalance-handling)
6. [Models and Architecture](#models-and-architecture)
7. [Loss Functions and Training Objectives](#loss-functions-and-training-objectives)
8. [Training Engine and Methodology](#training-engine-and-methodology)
9. [Inference Module](#inference-module)
10. [Metrics, Plotting, and Utilities](#metrics-plotting-and-inference-utilities)
11. [Training and Evaluation Entry Points](#training-and-evaluation-entry-points)
12. [Smoke Tests and Diagnostics](#smoke-tests-and-diagnostics)
13. [Analysis and Exploration](#analysis-and-exploration-offline)
14. [Configuration Files](#configuration-files)
15. [Active vs. Unused Summary](#global-active-vs-redundant)

---

## Project Overview

This project implements a **multi-task semantic segmentation system** for satellite imagery
using deep learning. It handles two distinct but related tasks:

### Task A: DeepGlobe Land Cover Segmentation
- **Input**: Single RGB satellite image (512×512×3)
- **Output**: 7-class semantic segmentation mask
- **Classes**: Urban, Agriculture, Rangeland, Forest, Water, Barren, Unknown
- **Use Case**: Land use classification for urban planning, agriculture monitoring, environmental assessment

### Task B: xBD Building Damage Assessment
- **Input**: Pre-disaster + Post-disaster image pair (512×512×6 concatenated)
- **Output**: 5-class damage segmentation mask
- **Classes**: Background, No Damage, Minor Damage, Major Damage, Destroyed
- **Use Case**: Disaster response, damage assessment for insurance, humanitarian aid planning

### Key Design Principles

1. **Multi-Task Learning**: Both tasks share an encoder and decoder, allowing knowledge
   transfer between land cover understanding and building damage assessment.

2. **Curriculum Learning**: Training uses a two-stage approach:
   - **Stage A (Warmup)**: DeepGlobe-only training to stabilize the shared backbone
   - **Stage B (Multi-task)**: Alternating batches from both datasets

3. **Class Imbalance Handling**: Multiple strategies address the severe class imbalance:
   - Weighted cross-entropy loss
   - Focal loss for hard examples
   - Bucket sampling for xBD
   - Density-aware rare class sampling
   - Online Hard Example Mining (OHEM)

---

## Architecture Summary

```
┌─────────────────────────────────────────────────────────────────────┐
│                    Multi-Task Segmentation Model                     │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  Task A (DeepGlobe)              Task B (xBD)                       │
│  [B, 3, 512, 512]                [B, 6, 512, 512]                   │
│        │                               │                             │
│        ▼                               ▼                             │
│  ┌─────────────┐               ┌─────────────┐                      │
│  │   StemA     │               │   StemB     │                      │
│  │  3ch → 64ch │               │  6ch → 64ch │                      │
│  └──────┬──────┘               └──────┬──────┘                      │
│         │                              │                             │
│         └──────────────┬───────────────┘                            │
│                        ▼                                             │
│              ┌─────────────────┐                                    │
│              │ Shared Encoder  │                                    │
│              │   (ResNet50)    │                                    │
│              │  64ch → Multi-  │                                    │
│              │  scale features │                                    │
│              └────────┬────────┘                                    │
│                       ▼                                              │
│              ┌─────────────────┐                                    │
│              │ Shared Decoder  │                                    │
│              │  (UNet / FPN)   │                                    │
│              │  → 64ch output  │                                    │
│              └────────┬────────┘                                    │
│                       │                                              │
│         ┌─────────────┴─────────────┐                               │
│         ▼                           ▼                               │
│  ┌─────────────┐             ┌─────────────┐                        │
│  │   HeadA     │             │   HeadB     │                        │
│  │ 64ch → 7ch  │             │ 64ch → 5ch  │                        │
│  └─────────────┘             └─────────────┘                        │
│         │                           │                               │
│         ▼                           ▼                               │
│  [B, 7, 512, 512]            [B, 5, 512, 512]                      │
│  Land Cover Logits           Damage Logits                          │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Preprocessing Overview (End-to-End Flow)

There are two dataset pipelines:

- **DeepGlobe (land cover)**: raw RGB images + RGB masks → tiled 512×512 patches
  in `data/processed/deepglobe/...` and a metadata registry in `data/metadata/`.

- **xBD (building damage)**: raw pre/post images + post JSON → rasterized mask,
  concatenated 6-channel images → tiled patches in `data/processed/xbd/...` and
  a metadata registry in `data/metadata/xbd_master_registry.csv`.

The preprocessing system is split into two layers:

- **Low-level preprocessing functions** in `src/data/preprocessing/` that do
  conversions, tiling, rasterization, and patch saving.

- **Batch processing scripts** in `src/data/processing/` that walk datasets,
  sometimes use multiprocessing, and build registry CSVs.

These scripts are **active for offline data preparation** and are **not called
by the training runtime**. They are "active" in the sense that they are still
the canonical way to create the processed dataset.

### Folder-by-Folder (Preprocessing Scope)

#### `src/data/preprocessing/`
Contains the core preprocessing functions used by batch scripts. These modules
are **active** because they are imported by the processing scripts in
`src/data/processing/`.

**Analogy**: Preprocessing Modules contain the "recipe" for how to handle one item
(e.g., "Take this image, chop it into 512×512 squares").

#### `src/data/processing/`
Contains batch scripts that run full dataset preprocessing. These are
**active** for offline data generation and are invoked manually.

**Analogy**: Batch Scripts are the "factory managers" that take that recipe and
apply it to every file in your dataset folder, handling parallel execution and
progress tracking.

#### `data/raw/`
Holds the raw datasets. Not code, but required input for preprocessing. The
scripts read from:
- `data/raw/DeepGlobe Dataset/`
- `data/raw/xBD Dataset/xbd/`

#### `data/processed/`
Output directory created by preprocessing scripts. Not code, but it is the
primary output consumed by the training pipeline.

#### `data/metadata/`
Contains CSV registries created by preprocessing. These registries are read by
data loaders and split logic later in the pipeline.

**Purpose**: Metadata/registries act as a catalog or index for your dataset,
storing essential details like file paths, class distributions, and split
assignments in a single CSV file. They allow the training code to quickly look
up and filter training examples without having to physically scan thousands of
image files on the disk every time.

### File-by-File Details (Preprocessing)

#### `src/data/preprocessing/__init__.py`
**Purpose**: Marks preprocessing as a module.
**Functions**: None.
**Status**: Active (module marker only).

#### `src/data/preprocessing/preprocess_deepglobe.py`
**Purpose**: Convert DeepGlobe RGB masks to class IDs, tile images/masks into
512×512 patches, and save them to disk.
**Status**: Active (used by `process_deepglobe_dataset.py`).

**Functions and Status**

| Function | Role | Used By | Status |
|----------|------|---------|--------|
| `DEEPGLOBE_COLOR_MAP` / `DEEPGLOBE_CLASS_NAMES` | Human-readable class metadata | Not referenced in code | Present but unused (useful for visualization) |
| `_build_deepglobe_lut()` | Builds 256³ lookup table for RGB→class ID conversion | `_get_deepglobe_lut()` | Active (internal helper) |
| `_get_deepglobe_lut()` | Lazy initializer for the LUT | `convert_deepglobe_rgb_to_class_ids()` | Active (internal helper) |
| `convert_deepglobe_rgb_to_class_ids(mask_rgb)` | Converts RGB mask to class IDs via LUT | `process_deepglobe_image_pair()` | Active (core conversion step) |
| `validate_deepglobe_mask(mask_class_ids)` | Validates that mask contains only class IDs 0-6 | Not called elsewhere | Not referenced (manual utility) |
| `extract_sliding_window_patches(image, mask, ...)` | Sliding window extraction of 512×512 patches | `process_deepglobe_image_pair()` | Active (core tiling step) |
| `process_deepglobe_image_pair(...)` | Orchestrates full preprocessing for a single image+mask pair | `process_deepglobe_dataset()` | Active (primary API) |
| `find_deepglobe_image_pairs(data_dir, split)` | Discovers DeepGlobe image/mask pairs for a split | `process_deepglobe_dataset.find_all_image_mask_pairs()` | Active |

**Pipeline Flow**:
`process_deepglobe_dataset.py` → `process_deepglobe_image_pair()` → LUT helpers → extract patches → save

#### `src/data/preprocessing/preprocess_xbd.py`
**Purpose**: Parse xBD JSON annotations, rasterize damage masks, and tile 6-channel
pre/post images into 512×512 patches.
**Status**: Active (used by `process_xbd_dataset.py`).

**Functions and Status**

| Function | Role | Used By | Status |
|----------|------|---------|--------|
| `parse_wkt_polygon(wkt_string)` | Parses WKT polygon strings into integer pixel coordinates | `parse_xbd_json()` | Active |
| `parse_xbd_json(json_path)` | Extracts building polygons and damage labels from JSON | `rasterize_xbd_mask()` | Active |
| `rasterize_xbd_mask(json_path, image_shape)` | Converts building polygons into a 5-class mask | `process_xbd_image_pair()` | Active |
| `find_xbd_image_pairs(data_dir, tier)` | Finds matching pre/post images and post JSON per tier | Multiple callers | Active |
| `prepare_xbd_image_pair(pre_image, post_image, mode)` | Concatenates pre+post images into 6 channels | `process_xbd_image_pair()` | Active |
| `extract_sliding_window_patches_xbd(...)` | Sliding window extraction for xBD 1024×1024 images | `process_xbd_image_pair()` | Active |
| `process_xbd_image_pair(...)` | End-to-end preprocessing for one xBD pre/post pair | `process_single_image_pair()` | Active |

**Pipeline Flow**:
`process_xbd_dataset.py` → `process_single_image_pair()` → `process_xbd_image_pair()` → JSON parsing → rasterization → concatenation → tiling → save

#### `src/data/processing/process_deepglobe_dataset.py`
**Purpose**: Batch script that walks all DeepGlobe splits, generates patches,
and writes `data/metadata/master_registry.csv`.
**Status**: Active for offline preprocessing.

**Functions**:
- `find_all_image_mask_pairs()`: Wrapper for `find_deepglobe_image_pairs()` (redundant but harmless)
- `create_master_registry()`: Builds the DeepGlobe master registry CSV rows
- `process_deepglobe_dataset()`: End-to-end driver for DeepGlobe preprocessing

#### `src/data/processing/process_xbd_dataset.py`
**Purpose**: Multiprocessing script for xBD tiers (tier1, tier3, hold, test), generating
patches and `data/metadata/xbd_master_registry.csv`.
**Status**: Active for offline preprocessing.

**Functions**:
- `find_all_xbd_image_pairs()`: Wrapper for `find_xbd_image_pairs()`
- `get_disaster_info()`: Extracts disaster metadata (type, name, sensor)
- `process_single_image_pair()`: Worker function for multiprocessing
- `create_master_registry()`: Builds the xBD registry rows
- `process_xbd_dataset()`: End-to-end driver for xBD preprocessing

**xBD Test-Tier Processing**: Now handled by `process_xbd_dataset()` via
`tiers=['test']` and `append_to_existing=True`.

---

## Data Loading, Splits, and Transforms

This section explains how the **processed tiles** are turned into **training
batches** and how **augmentation/normalization** is applied.

### `src/data/indexing/splits.py`
**Purpose**: Central split logic driven by metadata CSVs.
**Status**: Active (used by `create_dataloaders()` and test scripts).

**Key Functions**

| Function | Role | Status |
|----------|------|--------|
| `normalize_path(path_str, project_root)` | Converts old absolute paths from CSVs into valid paths | Active |
| `normalize_dataframe_paths(df, project_root)` | Normalizes `file_path` and `mask_path` columns | Active |
| `load_deepglobe_metadata(metadata_path)` | Loads DeepGlobe registry and filters to `dataset_origin == DeepGlobe` | Active |
| `load_xbd_metadata(metadata_path)` | Loads xBD registry and normalizes paths | Active |
| `get_deepglobe_split(split_name, metadata_path)` | Returns a split DataFrame using the `split` column | Active (critical) |
| `get_xbd_split(split_name, metadata_path)` | Maps `train -> tier3`, `val -> hold`, `test -> test` | Active |
| `verify_file_paths(df, ...)` | Sanity checks (optional) | Manual utility |

### `src/data/dataset.py`
**Purpose**: PyTorch datasets that read **processed tiles** and return `(image, mask, idx)`.
**Status**: Active (used by `create_dataloaders()`).

**Key Classes**

| Class | Input | Description | Safety Features |
|-------|-------|-------------|-----------------|
| `DeepGlobeDataset` | 3-channel RGB tiles + 1-channel class masks | Uses DeepGlobe train/val transforms | Clips invalid mask values to [0..6], handles NaN/Inf |
| `XBDDataset` | 6-channel `.npz` tiles + mask PNGs | Uses xBD train/val transforms | Validates shape, clamps invalid values, fixes NaN/Inf |

### `src/data/dataloaders.py`
**Purpose**: Build DataLoaders for DeepGlobe and xBD with sampling strategies.
**Status**: Active (used by `main.py` and smoke tests).

**Key Functions**

| Function | Role | Status |
|----------|------|--------|
| `worker_init_fn(worker_id, seed)` | Ensures deterministic data shuffling across workers | Active |
| `collate_with_indices(batch)` | Collates `(image, mask, idx)` tuples for OHEM | Active |
| `create_dataloaders(...)` | Builds datasets, applies sampling, returns 4 loaders | Active |
| `create_alternating_iterators(...)` | Alternating iterator for 1:1 task mixing | Available utility |

**Connections**: This file connects **metadata** → **datasets** → **sampling** → **training batches**.

### `src/data/transforms/transforms.py`
**Purpose**: Data augmentation + normalization pipelines using Albumentations.
**Status**: Active.

**Transform Pipeline**

```
┌─────────────────────────────────────────────────────────────────┐
│                    Transform Pipeline                            │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  TRAINING TRANSFORMS (with augmentation):                       │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ 1. Geometric Augmentations (mask-safe):                  │   │
│  │    - HorizontalFlip (p=0.5)                              │   │
│  │    - VerticalFlip (p=0.5)                                │   │
│  │    - RandomRotate90 (p=0.5)                              │   │
│  ├──────────────────────────────────────────────────────────┤   │
│  │ 2. Photometric Augmentations (image-only):               │   │
│  │    - RandomBrightnessContrast (±10%, p=0.2)              │   │
│  │    - GaussNoise (p=0.1)                                  │   │
│  ├──────────────────────────────────────────────────────────┤   │
│  │ 3. Normalization:                                        │   │
│  │    - Convert uint8 [0,255] → float32 [0,1]               │   │
│  │    - Apply channel-wise (x - mean) / std                 │   │
│  ├──────────────────────────────────────────────────────────┤   │
│  │ 4. Tensor Conversion:                                    │   │
│  │    - ToTensorV2(): [H,W,C] → [C,H,W]                     │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
│  VALIDATION TRANSFORMS (no augmentation):                       │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ Only normalization + tensor conversion                   │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

**Key Functions**:
- `load_normalization_stats()`: Loads `data/metadata/normalization_stats.json`
- `get_deepglobe_train_transforms()` / `get_deepglobe_val_transforms()`
- `get_xbd_train_transforms()` / `get_xbd_val_transforms()`
- `get_train_transforms(task)` / `get_val_transforms(task)`: Convenience wrappers

### `src/data/stats/compute_norm_stats.py`
**Purpose**: Compute per-channel mean/std for DeepGlobe and xBD.
**Status**: Active **manual** utility (run once after preprocessing).

**Why normalization matters**: The computed mean/std values are used in `A.Normalize`
to mathematically center and scale pixel values (subtract mean, divide by std) so
the model receives consistent, zero-centered inputs for faster and more stable training.

---

## Sampling and Imbalance Handling

The project uses multiple sophisticated sampling strategies to handle severe class
imbalance (e.g., 96% background in xBD, rare "Destroyed" class at 0.19%).

### `src/data/sampling/bucket_sampler.py`
**Purpose**: Smart batch sampler for xBD (empty/building/damage buckets).
**Status**: Active (used in `create_dataloaders()`).

**Bucket Ratios**:
| Bucket | Ratio | Description |
|--------|-------|-------------|
| Empty | 10% | Tiles with no buildings |
| Building | 60% | Tiles with intact buildings |
| Damage | 30% | Tiles with damaged buildings |
| Destroyed Boost | 50% | Within damage bucket, boost "destroyed" tiles |

### `src/data/sampling/ohem_sampler.py`
**Purpose**: Online Hard Example Mining for batch selection.
**Status**: Active when `ohem.enabled` is true in config.

**Key Class**: `OHEMBatchSampler`
- **Temperature**: 1.0 (linear preference for hard examples)
- **Warmup**: 100 batches (uniform sampling before OHEM starts)
- **Mechanism**: Tracks per-sample loss history, preferentially samples high-loss examples

### `src/data/sampling/rare_class_sampler.py`
**Purpose**: Density-aware sampling for rare classes.
**Status**: Active when `rare_sampling.enabled` is true.

**How It Works**:

1. **Density-Awareness**: Instead of binary "has rare class" check, calculates the
   exact *percentage* of rare class pixels in each tile.

2. **Dynamic Weighting (Bucketing)**:
   - Compares rare pixel percentage against configurable density buckets
   - Assigns weight multipliers (e.g., 1.0x for background, 6.0x for high-density rare)
   - A tile with weight 6.0 is **6 times more likely** to be selected

3. **Probability Blending** (default mix):
   - **100% Rare-focused sampling**: Focus on class imbalance and rare class density

### `src/data/sampling/sampling.py`
**Purpose**: Core utility functions for pixel distribution parsing and legacy sampling logic.
**Status**: Mixed (some utilities active, some legacy).

**Active Utilities**:
- `parse_pixel_distribution(str)`: Converts stringified dictionary from metadata CSV
- `get_xbd_bucket(dist)`: Categorizes tiles into Empty/Building/Damage buckets

**Legacy** (not used): `create_xbd_weighted_sampler()`, `get_xbd_sampler()`

---

## Models and Architecture

### `src/models/model.py`
**Purpose**: Multi-task model combining shared encoder/decoder with two task heads.
**Status**: Active (used in `main.py`, `test.py`, inference).

**Key Class**: `MultiTaskSegmentationModel`

```python
class MultiTaskSegmentationModel(nn.Module):
    """
    DeepGlobe path: StemA → Encoder → Decoder → HeadA (7 classes)
    xBD path: StemB → Encoder → Decoder → HeadB (5 classes)

    Configurable:
    - encoder_type: 'resnet50' (default) or 'efficientnet_b4'
    - decoder_type: 'unet' (default) or 'fpn'
    """
```

### `src/models/stems.py`
**Purpose**: Input adapters for different channel inputs.
**Status**: Active.

| Stem | Input → Output | Description |
|------|----------------|-------------|
| `StemA` | 3ch → 64ch | For DeepGlobe RGB images |
| `StemB` | 6ch → 64ch | For xBD pre+post concatenated images |

### `src/models/encoder.py`
**Purpose**: Encoders for feature extraction.
**Status**: Active.

| Encoder | Description |
|---------|-------------|
| `EncoderResNet50` | Default backbone, ImageNet-pretrained |
| `EncoderEfficientNetB4` | Optional (requires `timm`), projected to ResNet-compatible channels |
| `create_encoder(...)` | Factory selector |

### `src/models/decoders.py`
**Purpose**: Decoder + heads for segmentation.
**Status**: Active.

| Component | Description |
|-----------|-------------|
| `UNetResNet50Decoder` | U-Net style with GroupNorm, skip connections |
| `FPNDecoder` | Feature Pyramid Network decoder |
| `SegHead` | Generic 1×1 conv head |
| `HeadA` | 64ch → 7ch for DeepGlobe |
| `HeadB` | 64ch → 5ch for xBD |

---

## Loss Functions and Training Objectives

### `src/losses/losses.py`
**Purpose**: All loss implementations and a factory to build them from config.
**Status**: Active.

**Core Losses**

| Loss | Description | Use Case |
|------|-------------|----------|
| `SoftDiceLoss` | Optimizes Dice coefficient directly | Handles class imbalance by focusing on overlap |
| `FocalLoss` | Down-weights easy examples, focuses on hard negatives | Extreme class imbalance |
| `DeepGlobeLoss` | Weighted CE + Dice, ignores "unknown" class (ID 6) | Land cover segmentation |
| `XBDLoss` | Weighted CE + Dice + Focal | Building damage assessment |

**Advanced Losses**

| Loss | Description |
|------|-------------|
| `UnifiedFocalLoss` | Generalized Focal Loss with per-class gamma/delta |
| `TopKDiceLoss` | Dice loss on top-K% hardest pixels only |
| `LovaszSoftmaxLoss` | Directly optimizes IoU/Jaccard index |
| `AdvancedLoss` | Combination of UnifiedFocal + TopKDice + Lovász |
| `UncertaintyWeightedMTL` | Learns task weights via homoscedastic uncertainty |

**Factory Function**: `create_loss_function(...)` driven by config.

### `src/losses/lovasz.py`
**Purpose**: Lovász-Softmax and Lovász-Hinge for IoU-aligned training.
**Status**: Active.

**Why Lovász?**: A surrogate loss that directly optimizes the Jaccard index (IoU),
which is the primary evaluation metric, rather than just pixel-wise accuracy.

---

## Training Engine and Methodology

### `src/engine/trainer.py`
**Purpose**: Full training loop, validation, and checkpointing.
**Status**: Active (called by `main.py`).

**Key Functions**

| Function | Description |
|----------|-------------|
| `train_one_epoch_dg_only(...)` | Stage-A warmup (DeepGlobe only) |
| `train_one_epoch(...)` | Stage-B alternating batches (DG ↔ xBD) |
| `validate(...)` | Validation for both tasks with sanity checks |
| `train_multi_task(...)` | Orchestrates curriculum, logging, checkpoints, early stopping |

**Training Methodology**

```
┌─────────────────────────────────────────────────────────────────┐
│                    Training Pipeline                             │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  STAGE A (Curriculum Warmup):                                   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ • DeepGlobe-only training for N epochs                   │   │
│  │ • Purpose: Stabilize encoder/decoder on simpler task     │   │
│  │ • Loss: CE + Dice (stable, no advanced losses)           │   │
│  └──────────────────────────────────────────────────────────┘   │
│                         ↓                                        │
│  STAGE B (Multi-task):                                          │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ • Alternating batches: DG → xBD → DG → xBD → ...         │   │
│  │ • Uncertainty-weighted task losses (learned weights)     │   │
│  │ • Can use advanced losses (Lovász, TopKDice, Focal)      │   │
│  │ • OHEM and rare sampling active                          │   │
│  └──────────────────────────────────────────────────────────┘   │
│                         ↓                                        │
│  COMBINED SCORE:                                                │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ score = 0.5 × DG_mIoU + 0.5 × xBD_IoU_macro              │   │
│  │ Used for: Early stopping, LR scheduling, best checkpoint │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

**Checkpoint Management**

| Class | Description |
|-------|-------------|
| `CheckpointManager` | Saves `latest.pth` per epoch |
| `StepCheckpointManager` | Saves mid-epoch checkpoints for power-outage recovery |

### `src/utils/training_utils.py`
**Purpose**: Optimizers, schedulers, early stopping, GPU config.
**Status**: Active.

**Highlights**:
- `WarmupScheduler`: Wraps a scheduler with linear LR warmup
- `create_optimizer(...)`, `create_scheduler(...)`, `create_early_stopping(...)`

---

## Inference Module

The inference module provides a production-ready interface for running predictions
on new images using trained model checkpoints.

### Location
`src/inference/`

### `src/inference/__init__.py`
**Purpose**: Module exports for easy importing.
**Status**: Active.

**Exports**:
- `SegmentationInference`: Main inference class
- `save_colored_mask`: Utility to save colored masks
- `create_inference_engine`: Factory function

### `src/inference/inference.py`
**Purpose**: Complete inference engine for both tasks with validation, normalization,
and visualization.
**Status**: Active.

#### Constants

```python
# Input specifications
EXPECTED_TILE_SIZE = 512
DEEPGLOBE_CHANNELS = 3
XBD_CHANNELS = 6  # Pre (3) + Post (3) concatenated

# DeepGlobe classes (7 classes)
DEEPGLOBE_CLASSES = {
    0: "Urban", 1: "Agriculture", 2: "Rangeland",
    3: "Forest", 4: "Water", 5: "Barren", 6: "Unknown"
}

# xBD damage classes (5 classes)
XBD_CLASSES = {
    0: "Background", 1: "No Damage", 2: "Minor Damage",
    3: "Major Damage", 4: "Destroyed"
}
```

#### Exception Classes

| Exception | Description |
|-----------|-------------|
| `InferenceValidationError` | Base class for validation errors |
| `ImageSizeError` | Raised when image is not 512×512 |
| `ImageChannelError` | Raised when channel count is wrong |
| `CheckpointError` | Raised when checkpoint loading fails |

#### `SegmentationInference` Class

**Initialization Parameters**:
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `checkpoint_path` | str/Path/None | None | Path to model checkpoint |
| `device` | str/None | None | Device ('cuda', 'cpu', or auto-detect) |
| `encoder_type` | str | 'resnet50' | Encoder architecture |
| `decoder_type` | str | 'unet' | Decoder architecture |
| `tile_size` | int | 512 | Expected input tile size |

**Key Methods**

| Method | Description |
|--------|-------------|
| `predict(task, image_path, post_image_path, ...)` | Unified prediction for both tasks with auto-save |
| `predict_land_cover(image, return_probabilities)` | Task A: Single image → land cover mask |
| `predict_damage(pre_image, post_image, return_probabilities)` | Task B: Pre/post pair → damage mask |
| `get_class_names(task)` | Get class name mapping |
| `get_class_colors(task)` | Get class color mapping |
| `compute_class_statistics(mask, task)` | Compute per-class pixel statistics |

**Internal Methods**

| Method | Description |
|--------|-------------|
| `_setup_output_directories()` | Creates `src/inference/outputs/{deepglobe,xbd}/` |
| `_load_normalization_stats()` | Loads stats from `data/metadata/normalization_stats.json` |
| `_initialize_model(checkpoint_path)` | Loads model and checkpoint |
| `_validate_image_size(image, image_name)` | Validates 512×512 dimensions |
| `_validate_channels(image, expected, name)` | Validates channel count |
| `_load_image(image_input)` | Loads from path or validates numpy array |
| `_normalize_image(image, task)` | Applies per-channel normalization |
| `_class_mask_to_colored(mask, color_map)` | Converts class mask to RGB visualization |

**Input Flexibility**

The inference module supports multiple input formats:

| Format | Task A (DeepGlobe) | Task B (xBD) |
|--------|-------------------|--------------|
| PNG/JPG file path | Single RGB image | Pre + Post images |
| `.npz` file | Not applicable | Concatenated 6-channel image |
| NumPy array | (H, W, 3) uint8 | Two (H, W, 3) arrays |

#### Usage Examples

```python
from src.inference import SegmentationInference

# Initialize with trained checkpoint
engine = SegmentationInference(checkpoint_path="checkpoints/best_model.pth")

# Task A: DeepGlobe Land Cover
# Using unified predict() method (auto-saves to outputs/deepglobe/)
mask, colored = engine.predict("a", "satellite_image.png")

# Or use specific method
mask, colored = engine.predict_land_cover("satellite_image.png")

# Task B: xBD Damage Assessment
# Using separate pre/post images
mask, colored = engine.predict("b", "pre_disaster.png", "post_disaster.png")

# Using .npz file with concatenated image
mask, colored = engine.predict("b", "tile_001.npz")

# Or use specific method
mask, colored = engine.predict_damage("pre.png", "post.png")

# Get probabilities for uncertainty analysis
mask, colored, probs = engine.predict_land_cover(image, return_probabilities=True)

# Compute statistics
stats = engine.compute_class_statistics(mask, "deepglobe")
# Returns: {"Urban": {"class_id": 0, "pixel_count": 1234, "percentage": 0.47}, ...}
```

#### Convenience Functions

| Function | Description |
|----------|-------------|
| `create_inference_engine(checkpoint_path, device)` | Factory function |
| `save_colored_mask(mask, output_path)` | Save colored mask to file |
| `create_legend_image(task, cell_size)` | Create color legend image |

#### Output Directory Structure

```
src/inference/outputs/
├── deepglobe/          # Land cover mask outputs
│   ├── image1_landcover_mask.png
│   └── ...
└── xbd/                # Damage assessment outputs
    ├── pre_post_damage_mask.png
    └── ...
```

---

## Metrics, Plotting, and Inference Utilities

### `src/utils/metrics.py`
**Purpose**: Stable metrics via confusion matrix accumulation.
**Status**: Active (used in `trainer.py` and `test.py`).

**Key Metrics**:
- Per-class IoU (Intersection over Union)
- Mean IoU (mIoU)
- Per-class Dice coefficient
- Accuracy

### `src/utils/plotting.py`
**Purpose**: Generates plots from TensorBoard logs.
**Status**: Active (used at end of `main.py`).

### `src/utils/tta.py`
**Purpose**: Test-time augmentation (TTA) inference.
**Status**: Implemented but **not wired into training/validation** by default.

**Available Augmentations**:
- Identity (original)
- Horizontal flip
- Vertical flip
- 90°, 180°, 270° rotations

### `src/utils/logger.py`
**Purpose**: TensorBoard + optional WandB logging.
**Status**: Active when logging is enabled.

### `src/utils/gpu_utils.py`
**Purpose**: GPU detection and memory-based batch size configuration.
**Status**: Active.

---

## Training and Evaluation Entry Points

### `main.py`
**Purpose**: Production training entry point with CLI, resume, and plotting.
**Status**: Active (primary training script).

**Key Behaviors**:
- Handles curriculum learning, advanced losses, OHEM, uncertainty MTL
- Auto-detects GPU and adjusts batch size
- Supports resuming from `latest.pth` or step checkpoint
- Generates plots and exports results after training

### `test.py`
**Purpose**: Evaluation on test splits with metrics and visualizations.
**Status**: Active (manual usage).

**Features**:
- Auto-loads config from checkpoint dir if available
- Computes metrics for both tasks
- Saves JSON + text report + plots + optional visualizations

---

## Smoke Tests and Diagnostics

### `src/engine/smoke_test.py`
**Purpose**: End-to-end smoke tests (dataloaders, model, losses, metrics, one epoch).
**Status**: Active (manual).

**Tests Included**:
1. DataLoader creation and iteration
2. Model forward pass for both tasks
3. Loss computation
4. Metric accumulation
5. One training epoch simulation

### `src/data/smoke_test_dataloading.py`
**Purpose**: Verifies data loading + transforms only (no model).
**Status**: Active (manual).

---

## Analysis and Exploration (Offline)

### `src/analysis/deepglobe_exploration.py`
**Purpose**: Dataset statistics and visualizations for DeepGlobe.
**Status**: Manual / offline analysis.

### `src/analysis/xbd_exploration.py`
**Purpose**: Dataset statistics and visualizations for xBD.
**Status**: Manual / offline analysis.

### `src/analysis/visualization_utils.py`
**Purpose**: Shared plotting utilities for analysis scripts.
**Status**: Active when analysis scripts run.

---

## Configuration Files

### `configs/base_config.py`
**Purpose**: Python dict config used by `main.py` and utilities.
**Status**: Active (primary runtime config).

### `configs/base_config.yaml`
**Purpose**: YAML version used by stats scripts.
**Status**: Active (manual utilities).
**Note**: Should stay aligned with `base_config.py`.

**Key Configuration Sections**:

| Section | Description |
|---------|-------------|
| Data Configuration | Tile size (512), channel counts |
| Task Configuration | Number of classes per task |
| Training Configuration | Batch sizes, task mixing strategy |
| Loss Configuration | Loss types, weights, Focal/Dice parameters |
| Advanced Losses | UnifiedFocal, TopKDice, Lovász settings |
| Uncertainty MTL | Automatic task weight learning |
| GPU Auto-Configuration | Memory-based batch size selection |
| Model Configuration | Encoder/decoder type selection |
| Curriculum Training | Warmup epochs, stage transitions |
| Optimizer/Scheduler | AdamW, cosine annealing, warmup |
| Early Stopping | Patience, monitored metric |
| Sampling | Bucket sampler, OHEM, rare class sampling |

---

## Global Active vs. Redundant

### Actively Used in Training/Evaluation
- `main.py`, `src/engine/trainer.py`, `src/data/dataloaders.py`, `src/data/dataset.py`
- `src/models/*`, `src/losses/*`, `src/utils/metrics.py`, `src/utils/logger.py`
- `src/data/transforms/transforms.py`, `src/data/indexing/splits.py`
- `src/inference/inference.py` (for production inference)

### Manual / Offline Scripts
- `src/data/stats/*`, `src/analysis/*`, `src/engine/smoke_test.py`
- `src/data/smoke_test_dataloading.py`, `test.py`

### Redundant or Legacy
- `create_xbd_weighted_sampler()` and `get_xbd_sampler()` in `sampling.py` (legacy sampler path)
- `OHEMPixelSampler` (implemented but not wired into loss pipeline)
- `src/utils/tta.py` (implemented, not used by default)
- `tests/deepglobe_preprocessing/test_deepglobe_preprocessing.py` (outdated imports)

### Currently Unused but Retained
- `validate_deepglobe_mask()` in `preprocess_deepglobe.py` (manual utility)
- `DEEPGLOBE_COLOR_MAP` and `DEEPGLOBE_CLASS_NAMES` (constants kept for clarity)

---

## Quick Reference: File Locations

| Component | Location |
|-----------|----------|
| Main training script | `main.py` |
| Evaluation script | `test.py` |
| Model definition | `src/models/model.py` |
| Loss functions | `src/losses/losses.py` |
| Training loop | `src/engine/trainer.py` |
| **Inference module** | `src/inference/inference.py` |
| Data transforms | `src/data/transforms/transforms.py` |
| Dataset classes | `src/data/dataset.py` |
| Split logic | `src/data/indexing/splits.py` |
| Normalization stats | `data/metadata/normalization_stats.json` |
| Config (Python) | `configs/base_config.py` |
| Config (YAML) | `configs/base_config.yaml` |

---

*Last updated: January 2026*
