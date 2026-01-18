# Data Processing Documentation

## Overview

This document describes the complete data processing pipeline for the multi-task satellite segmentation project, covering both DeepGlobe (land cover) and xBD (building damage) datasets.

---

## Table of Contents

1. [Dataset Overview](#dataset-overview)
2. [Folder Structure](#folder-structure)
3. [File Formats](#file-formats)
4. [Processing Pipeline](#processing-pipeline)
5. [Key Functions and Files](#key-functions-and-files)
6. [Dataset Splits and Usage](#dataset-splits-and-usage)
7. [Data Loading](#data-loading)

---

## Dataset Overview

### DeepGlobe Dataset
- **Task**: Land Cover Classification (7 classes)
- **Input**: 2448×2448 RGB satellite images
- **Output**: 512×512 patches with semantic masks
- **Classes**: Urban, Agriculture, Range, Forest, Water, Barren, Unknown/Void

### xBD Dataset
- **Task**: Building Damage Assessment (5 classes)
- **Input**: 1024×1024 Pre/Post disaster RGB image pairs
- **Output**: 512×512 patches with damage masks
- **Classes**: Background, No Damage, Minor Damage, Major Damage, Destroyed

---

## Folder Structure

### Raw Data (`data/raw/`)

```
data/raw/
├── DeepGlobe/
│   └── [Original dataset structure]
└── xBD Dataset/
    └── xbd/
        ├── tier1/          # Excluded from training
        │   ├── images/     # Pre/post disaster images
        │   ├── labels/     # JSON annotations
        │   └── masks/      # Pre-generated masks
        ├── tier3/          # Training split
        ├── hold/           # Validation split
        └── test/           # Test split
```

### Processed Data (`data/processed/`)

```
data/processed/
├── deepglobe/
│   └── train/              # Original processed (legacy)
│       └── {image_id}/
│           ├── images/
│           └── masks/
│
├── deepglobe_v2/           # Version 2 processed (current)
│   ├── train/
│   │   ├── images/         # 512×512 RGB PNG images
│   │   └── masks/          # 512×512 single-channel PNG masks
│   ├── valid/
│   │   ├── images/
│   │   └── masks/
│   └── test/
│       ├── images/
│       └── masks/
│
└── xbd/
    ├── tier3/              # Training split
    │   └── {disaster}_{id}/
    │       ├── images/
    │       │   ├── {name}_patch_{y}_{x}.npz        # 6-channel image
    │       │   └── {name}_patch_{y}_{x}_post.png   # Visualization
    │       └── masks/
    │           └── {name}_patch_{y}_{x}.png        # Single-channel mask
    │
    ├── hold/               # Validation split (same structure as tier3)
    ├── tier1/              # Excluded from training (same structure)
    └── test/               # Test split (same structure)
```

### Metadata (`data/metadata/`)

```
data/metadata/
├── master_registry.csv         # Combined DeepGlobe + xBD metadata
└── xbd_master_registry.csv     # xBD-only metadata
```

**Metadata Columns:**

**Common Columns (both datasets):**
- `file_path`: Absolute path to image file
- `mask_path`: Absolute path to mask file
- `dataset_origin`: "DeepGlobe" or "xBD"
- `task_type`: "Land_Cover" or "Damage"
- `image_id`: Base image identifier
- `patch_coords`: Patch coordinates (e.g., "0_0", "484_512")
- `pixel_distribution`: Class distribution dictionary (e.g., `{0: 256005, 1: 6139}`)

**DeepGlobe-Specific Columns:**
- `split`: Dataset split (train, valid, test)
- `unknown_ratio`: Ratio of Unknown/Void pixels in patch

**xBD-Specific Columns:**
- `tier`: Dataset tier (tier1, tier3, hold, test)
- `disaster_type`: Disaster type (volcano, wind, fire, flood, etc.)
- `disaster`: Disaster name (e.g., "guatemala-volcano")
- `damage_classes_present`: List of damage classes in patch (e.g., `[1]` or `[2, 4]`)

---

## File Formats

### DeepGlobe Files

| File Type | Format | Channels | Purpose |
|-----------|--------|----------|---------|
| **Images** | PNG | 3 (RGB) | Model input |
| **Masks** | PNG | 1 (uint8) | Ground truth (class IDs 0-6) |

### xBD Files

| File Type | Format | Channels | Purpose |
|-----------|--------|----------|---------|
| **Images** | `.npz` | 6 (Pre+Post RGB) | Model input (6-channel concatenated) |
| **Visualization** | `_post.png` | 3 (RGB) | Human viewing (post-disaster only) |
| **Masks** | PNG | 1 (uint8) | Ground truth (class IDs 0-4) |

**Why `.npz` for xBD images?**
- PNG format supports max 4 channels (RGBA)
- xBD needs 6 channels (pre-disaster RGB + post-disaster RGB)
- `.npz` (NumPy compressed) preserves all 6 channels efficiently

---

## Processing Pipeline

### DeepGlobe Processing

**Input**: 2448×2448 RGB images + RGB masks  
**Output**: 512×512 patches

**Steps:**
1. **Color Mapping**: Convert RGB mask colors to class IDs (0-6)
2. **Sliding Window Tiling**: Extract 512×512 patches with 484-pixel stride (~6% overlap)
3. **Filtering**: Remove tiles with >90% "Unknown" class pixels
4. **Saving**: Save as PNG (images) and PNG (masks)

**Key Function**: `process_deepglobe_image_pair()` in `src/data/preprocessing/preprocess_deepglobe.py`

### xBD Processing

**Input**: 1024×1024 Pre/Post disaster RGB pairs + JSON annotations  
**Output**: 512×512 patches

**Steps:**
1. **Mask Rasterization**: Parse JSON polygons → rasterize to 1024×1024 mask (class IDs 0-4)
2. **Image Concatenation**: Concatenate pre+post RGB → 6-channel image (1024×1024×6)
3. **Sliding Window Tiling**: Extract 512×512 patches with 484-pixel stride (~6% overlap)
4. **Saving**:
   - Images: Save as `.npz` (6-channel) + `_post.png` (visualization)
   - Masks: Save as PNG (single-channel, class IDs 0-4)

**Key Function**: `process_xbd_image_pair()` in `src/data/preprocessing/preprocess_xbd.py`

---

## Key Functions and Files

### Preprocessing Functions (`src/data/preprocessing/`)

#### `preprocess_deepglobe.py`
- **`rgb_to_class_id()`**: Convert RGB mask colors to class IDs
- **`extract_sliding_window_patches()`**: Extract patches from DeepGlobe images
- **`process_deepglobe_image_pair()`**: Complete pipeline for one image pair

#### `preprocess_xbd.py`
- **`parse_wkt_polygon()`**: Parse WKT polygon strings to pixel coordinates
- **`rasterize_xbd_mask()`**: Convert JSON annotations to raster mask
- **`prepare_xbd_image_pair()`**: Concatenate pre/post images (6-channel)
- **`extract_sliding_window_patches_xbd()`**: Extract patches from xBD images
- **`process_xbd_image_pair()`**: Complete pipeline for one image pair
- **`find_xbd_image_pairs()`**: Find all pre/post image pairs in a tier

### Batch Processing Scripts (`src/data/processing/`)

#### `process_deepglobe_dataset.py`
- **Main script**: Processes entire DeepGlobe dataset
- **Features**: Multiprocessing, progress bars, metadata generation
- **Usage**: `py src/data/processing/process_deepglobe_dataset.py`

#### `process_xbd_dataset.py`
- **Main script**: Processes xBD dataset (tier1, tier3, hold)
- **Features**: Multiprocessing, tier-based processing, metadata generation
- **Usage**: `py src/data/processing/process_xbd_dataset.py`

#### `process_xbd_test_split.py`
- **Purpose**: Process only xBD test split and append to existing metadata
- **Features**: Appends without regenerating other splits
- **Usage**: `py src/data/processing/process_xbd_test_split.py`

### Dataset Indexing (`src/data/indexing/`)

#### `splits.py`
- **`load_deepglobe_metadata()`**: Load DeepGlobe metadata CSV
- **`load_xbd_metadata()`**: Load xBD metadata CSV
- **`get_deepglobe_split()`**: Get DeepGlobe split (train/valid/test)
- **`get_xbd_split()`**: Get xBD split (train/val/test) with tier mapping
- **`print_split_summary()`**: Print dataset split statistics

**Split Mappings:**
- DeepGlobe: Direct mapping (`train` → `train`, `valid` → `valid`, `test` → `test`)
- xBD: Tier-based mapping (`train` → `tier3`, `val` → `hold`, `test` → `test`)

### Dataset Classes (`src/data/dataset.py`)

#### `DeepGlobeDataset`
- **Purpose**: PyTorch Dataset for DeepGlobe land cover
- **Input**: Metadata DataFrame
- **Output**: `(image, mask, idx)` tuple
- **Image Format**: 3-channel RGB PNG
- **Mask Format**: Single-channel PNG (class IDs 0-6)

#### `XBDDataset`
- **Purpose**: PyTorch Dataset for xBD building damage
- **Input**: Metadata DataFrame
- **Output**: `(image, mask, idx)` tuple
- **Image Format**: 6-channel `.npz` (pre+post RGB)
- **Mask Format**: Single-channel PNG (class IDs 0-4)

### DataLoader Creation (`src/data/dataloaders.py`)

#### `create_dataloaders()`
- **Purpose**: Create PyTorch DataLoaders for both datasets
- **Features**:
  - Automatic batch size based on GPU memory
  - OHEM sampler integration (optional)
  - Custom collate function for index tracking
  - Bucket sampling for xBD (damage-aware)
- **Returns**: `dg_train`, `dg_val`, `xbd_train`, `xbd_val` DataLoaders

### Sampling Strategies (`src/data/sampling/`)

#### `bucket_sampler.py`
- **Purpose**: Damage-aware sampling for xBD
- **Buckets**: Empty, Building, Damage (with Destroyed boost)
- **Usage**: Ensures balanced damage class representation

#### `ohem_sampler.py`
- **Purpose**: Online Hard Example Mining
- **Features**: Tracks per-sample loss, samples hard examples more frequently
- **Usage**: Optional, enabled via config flag

---

## Dataset Splits and Usage

### DeepGlobe Splits

| Split | Samples | Usage | Location |
|-------|----------|-------|----------|
| **train** | 14,050 | Training | `deepglobe_v2/train/` |
| **valid** | 3,000 | Validation | `deepglobe_v2/valid/` |
| **test** | 3,025 | Testing | `deepglobe_v2/test/` |

**Total**: 20,075 samples

### xBD Splits

| Split | Tier | Samples | Usage | Location |
|-------|------|---------|-------|----------|
| **train** | tier3 | 57,321 | Training | `xbd/tier3/` |
| **val** | hold | 8,397 | Validation | `xbd/hold/` |
| **test** | test | 8,397 | Testing | `xbd/test/` |
| - | tier1 | 25,191 | Excluded | `xbd/tier1/` |

**Total Processed**: 99,306 patches

**Note**: xBD uses tier-based organization:
- `tier3` = Training (largest, most diverse)
- `hold` = Validation (held-out for validation)
- `test` = Test (final evaluation)
- `tier1` = Excluded (not used in training)

---

## Data Loading

### Loading Splits

```python
from src.data.indexing.splits import get_deepglobe_split, get_xbd_split

# Load DeepGlobe splits
dg_train_df = get_deepglobe_split('train')
dg_val_df = get_deepglobe_split('valid')
dg_test_df = get_deepglobe_split('test')

# Load xBD splits
xbd_train_df = get_xbd_split('train')  # Maps to tier3
xbd_val_df = get_xbd_split('val')      # Maps to hold
xbd_test_df = get_xbd_split('test')    # Maps to test
```

### Creating Datasets

```python
from src.data.dataset import DeepGlobeDataset, XBDDataset

# DeepGlobe datasets
dg_train_dataset = DeepGlobeDataset(dg_train_df, split='train')
dg_val_dataset = DeepGlobeDataset(dg_val_df, split='valid')

# xBD datasets
xbd_train_dataset = XBDDataset(xbd_train_df, split='train')
xbd_val_dataset = XBDDataset(xbd_val_df, split='val')
```

### Creating DataLoaders

```python
from src.data.dataloaders import create_dataloaders

dataloaders = create_dataloaders(
    dg_train_df=dg_train_df,
    dg_val_df=dg_val_df,
    xbd_train_df=xbd_train_df,
    xbd_val_df=xbd_val_df,
    batch_size=2,
    num_workers=4,
    ohem_config={'enabled': False}
)

dg_train = dataloaders['dg_train']
dg_val = dataloaders['dg_val']
xbd_train = dataloaders['xbd_train']
xbd_val = dataloaders['xbd_val']
```

---

## Processing Parameters

### DeepGlobe
- **Patch Size**: 512×512 pixels
- **Stride**: 484 pixels (~6% overlap)
- **Input Size**: 2448×2448
- **Patches per Image**: ~25 patches (5×5 grid)
- **Filtering**: Remove tiles with >90% Unknown pixels

### xBD
- **Patch Size**: 512×512 pixels
- **Stride**: 484 pixels (~6% overlap)
- **Input Size**: 1024×1024
- **Patches per Image**: 9 patches (3×3 grid)
- **Image Mode**: Concatenate (6-channel: pre+post RGB)

---

## Processing Commands

### Process DeepGlobe Dataset
```bash
py src/data/processing/process_deepglobe_dataset.py
```

### Process xBD Dataset (All Tiers)
```bash
py src/data/processing/process_xbd_dataset.py
```

### Process xBD Test Split Only
```bash
py src/data/processing/process_xbd_test_split.py
```

---

## Class Mappings

### DeepGlobe Classes

| Class ID | Color (RGB) | Name |
|----------|-------------|------|
| 0 | (0, 255, 255) | Urban |
| 1 | (255, 255, 0) | Agriculture |
| 2 | (255, 0, 255) | Range |
| 3 | (0, 255, 0) | Forest |
| 4 | (0, 0, 255) | Water |
| 5 | (255, 255, 255) | Barren |
| 6 | (0, 0, 0) | Unknown/Void (ignore_index) |

### xBD Classes

| Class ID | Name | Description |
|----------|------|-------------|
| 0 | Background | No building |
| 1 | No Damage | Building intact |
| 2 | Minor Damage | Slight damage |
| 3 | Major Damage | Significant damage |
| 4 | Destroyed | Building destroyed |

---

## Metadata Structure

### Master Registry CSV Format

**DeepGlobe Metadata (`master_registry.csv`):**
- `file_path`: Absolute path to image file
- `mask_path`: Absolute path to mask file
- `dataset_origin`: "DeepGlobe"
- `task_type`: "Land_Cover"
- `split`: Split identifier (train, valid, test)
- `image_id`: Base image identifier
- `patch_coords`: Patch coordinates (e.g., "0_0", "484_512")
- `unknown_ratio`: Ratio of Unknown/Void pixels in patch
- `pixel_distribution`: Class distribution dict (e.g., `{1: 262127, 6: 17}`)

**xBD Metadata (`xbd_master_registry.csv`):**
- `file_path`: Absolute path to image file
- `mask_path`: Absolute path to mask file
- `dataset_origin`: "xBD"
- `task_type`: "Damage"
- `tier`: Tier identifier (tier1, tier3, hold, test)
- `disaster_type`: Disaster type (volcano, wind, fire, flood, etc.)
- `disaster`: Disaster name (e.g., "guatemala-volcano")
- `image_id`: Base image identifier
- `patch_coords`: Patch coordinates (e.g., "0_0", "484_512")
- `pixel_distribution`: Class distribution dict (e.g., `{0: 256005, 1: 6139}`)
- `damage_classes_present`: List of damage classes in patch (e.g., `[1]` or `[2, 4]`)

---

## Key Processing Features

### 1. Multiprocessing
- All processing scripts use multiprocessing for parallel execution
- Default: Uses all CPU cores (`num_workers=None`)
- Significantly speeds up processing large datasets

### 2. Metadata-Driven
- All splits are defined in metadata CSV files
- No folder scanning during training
- Single source of truth for dataset organization

### 3. Sliding Window Tiling
- Overlapping patches ensure edge coverage
- Stride of 484 pixels provides ~6% overlap
- Handles large input images efficiently

### 4. Damage-Aware Sampling (xBD)
- Bucket sampling ensures balanced damage class representation
- Prioritizes samples with damage (especially Destroyed class)
- Handles class imbalance automatically

### 5. OHEM Support
- Optional Online Hard Example Mining
- Tracks per-sample loss history
- Samples hard examples more frequently
- Adaptive probability updates (every 25-100 batches)

---

## File Naming Conventions

### DeepGlobe
```
{image_id}_sat_patch_{y}_{x}.png    # Images
{image_id}_mask_patch_{y}_{x}.png  # Masks
```

### xBD
```
{disaster}_{id}_patch_{y}_{x}.npz           # 6-channel images
{disaster}_{id}_patch_{y}_{x}_post.png     # Visualization
{disaster}_{id}_patch_{y}_{x}.png           # Masks
```

---

## Processing Statistics

### DeepGlobe v2
- **Train**: 14,050 patches
- **Valid**: 3,000 patches
- **Test**: 3,025 patches
- **Total**: 20,075 patches

### xBD
- **tier3 (train)**: 57,321 patches
- **hold (val)**: 8,397 patches
- **test**: 8,397 patches
- **tier1 (excluded)**: 25,191 patches
- **Total**: 99,306 patches

---

## Notes

1. **DeepGlobe v2**: Current version uses `deepglobe_v2/` structure with separate `images/` and `masks/` folders
2. **xBD 6-Channel**: Images stored as `.npz` to preserve all 6 channels (PNG max is 4 channels)
3. **Metadata Single Source**: All dataset organization comes from metadata CSVs, not folder structure
4. **Parallel Processing**: All processing scripts use multiprocessing for speed
5. **Test Split**: xBD test split was processed separately and appended to existing metadata

---

## Related Documentation

- `PREPROCESSING_SPECIFICATIONS.md`: Detailed preprocessing specifications
- `XBD_TEST_SPLIT_PROCESSING_REPORT.md`: Test split processing report
- `ENHANCEMENT_STATUS_REPORT.md`: Feature integration status
