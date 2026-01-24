# Project Report (Preprocessing Section)

starts with the preprocessing subsystem as requested. It documents
the preprocessing folders, each file, and every function inside those files,
including how they relate to each other and whether they are active or unused.
Later sections can extend this report to the rest of the project.

## Preprocessing Overview (End-to-End Flow)

There are two dataset pipelines:
- **DeepGlobe (land cover)**: raw RGB images + RGB masks → tiled 512×512 patches
  in `data/processed/deepglobe/...` and a metadata registry in `data/metadata/`.
- **xBD (building damage)**: raw pre/post images + post JSON → rasterized mask,
  concatenated 6‑channel images → tiled patches in `data/processed/xbd/...` and
  a metadata registry in `data/metadata/xbd_master_registry.csv`.

The preprocessing system is split into two layers:
- **Low-level preprocessing functions** in `src/data/preprocessing/` that do
  conversions, tiling, rasterization, and patch saving.
- **Batch processing scripts** in `src/data/processing/` that walk datasets,
  sometimes use multiprocessing, and build registry CSVs.

These scripts are **active for offline data preparation** and are **not called
by the training runtime**. They are “active” in the sense that they are still
the canonical way to create the processed dataset.

## Folder-by-Folder (Preprocessing Scope)

### `src/data/preprocessing/`
Contains the core preprocessing functions used by batch scripts. These modules
are **active** because they are imported by the processing scripts in
`src/data/processing/`.
Preprocessing Modules (src/data/preprocessing/): Contain the "recipe" for how to handle one item (e.g., "Take this image, chop it into 512x512 squares").
Batch Scripts (src/data/processing/): Are the "factory managers" that take that recipe and apply it to every file in your dataset folder, handling parallel execution and progress tracking.

### `src/data/processing/`
Contains batch scripts that run full dataset preprocessing. These are
**active** for offline data generation and are invoked manually.
Batch Scripts (src/data/processing/): Are the "factory managers" that take that recipe and apply it to every file in your dataset folder, handling parallel execution and progress tracking.

### `data/raw/`
Holds the raw datasets. Not code, but required input for preprocessing. The
scripts read from:
- `data/raw/DeepGlobe Dataset/`
- `data/raw/xBD Dataset/xbd/`

### `data/processed/`
Output directory created by preprocessing scripts. Not code, but it is the
primary output consumed by the training pipeline.

### `data/metadata/`
Contains CSV registries created by preprocessing. These registries are read by
data loaders and split logic later in the pipeline.
Metadata/registries act as a catalog or index for your dataset, storing essential details like file paths, class distributions, and split assignments in a single CSV file. They allow the training code to quickly look up and filter training examples without having to physically scan thousands of image files on the disk every time.

## File-by-File Details (Preprocessing)

### `src/data/preprocessing/__init__.py`
**Purpose**: Marks preprocessing as a module.  
**Functions**: None.  
**Status**: Active (module marker only).

### `src/data/preprocessing/preprocess_deepglobe.py`
**Purpose**: Convert DeepGlobe RGB masks to class IDs, tile images/masks into
512×512 patches, and save them to disk.  
**Status**: Active (used by `process_deepglobe_dataset.py`).

**Functions and Status**
0. `DEEPGLOBE_COLOR_MAP` / `DEEPGLOBE_CLASS_NAMES`  
   - **Role**: Human‑readable class metadata for DeepGlobe masks.  
   - **Used by**: Not referenced inside preprocessing logic.  
   - **Status**: Present but **unused** in code paths (useful for visualization or analysis).

1. ` _build_deepglobe_lut()`  
   - **Role**: Builds a 256³ lookup table for RGB→class ID conversion.  
   - **Used by**: `_get_deepglobe_lut()` only.  
   - **Status**: Active (internal helper).

2. `_get_deepglobe_lut()`  
   - **Role**: Lazy initializer for the LUT.  
   - **Used by**: `convert_deepglobe_rgb_to_class_ids()`.  
   - **Status**: Active (internal helper).

3. `convert_deepglobe_rgb_to_class_ids(mask_rgb)`  
   - **Role**: Converts RGB mask to class IDs via LUT.  
   - **Used by**: `process_deepglobe_image_pair()`.  
   - **Status**: Active (core conversion step).

4. `validate_deepglobe_mask(mask_class_ids)`  
   - **Role**: Validates that mask contains only class IDs 0‑6.  
   - **Used by**: Not called elsewhere in repo.  
   - **Status**: **Not referenced** outside this file. It is a utility that can
     still be used manually; not deprecated, but currently unused in code.

5. `extract_sliding_window_patches(image, mask, ...)`  
   - **Role**: Sliding window extraction of 512×512 patches with optional
     filtering of “Unknown” pixels.  
   - **Used by**: `process_deepglobe_image_pair()`.  
   - **Status**: Active (core tiling step).

6. `process_deepglobe_image_pair(image_path, mask_rgb_path, output_dir, ...)`  
   - **Role**: Orchestrates full preprocessing for a single image+mask pair:
     load → convert mask → tile → filter → save patches.  
   - **Used by**: `process_deepglobe_dataset.process_deepglobe_dataset()` (called directly in loop).  
   - **Status**: Active (primary DeepGlobe preprocessing API).

7. `find_deepglobe_image_pairs(data_dir, split)`
   - **Role**: Discovers DeepGlobe image/mask pairs for a split.
   - **Used by**: `process_deepglobe_dataset.find_all_image_mask_pairs()`.
   - **Status**: Active (dataset discovery step).

**Relations**  
`process_deepglobe_dataset.py` calls `process_deepglobe_image_pair()` to do the
per‑image work. Inside that function, the LUT helpers and tiling helpers are
invoked in a strict pipeline: LUT → convert mask → extract patches → save.

### `src/data/preprocessing/preprocess_xbd.py`
**Purpose**: Parse xBD JSON annotations, rasterize damage masks, and tile 6‑ch
pre/post images into 512×512 patches.  
**Status**: Active (used by `process_xbd_dataset.py` and indirectly by
`process_xbd_test_split.py`).

**Functions and Status**
1. `parse_wkt_polygon(wkt_string)`  
   - **Role**: Parses WKT polygon strings into integer pixel coordinates.  
   - **Used by**: `parse_xbd_json()`.  
   - **Status**: Active (internal helper).

2. `parse_xbd_json(json_path)`  
   - **Role**: Extracts building polygons and damage labels from JSON.  
   - **Used by**: `rasterize_xbd_mask()`.  
   - **Status**: Active (internal helper).

3. `rasterize_xbd_mask(json_path, image_shape=(1024, 1024))`  
   - **Role**: Converts building polygons into a 5‑class mask.  
   - **Used by**: `process_xbd_image_pair()`.  
   - **Status**: Active (core conversion step).

4. `find_xbd_image_pairs(data_dir, tier="tier1")`  
   - **Role**: Finds matching pre/post images and post JSON per tier.  
   - **Used by**: `process_xbd_dataset.find_all_xbd_image_pairs()` and
     `process_xbd_test_split.process_xbd_test_split()`.  
   - **Status**: Active (dataset discovery step).

5. `prepare_xbd_image_pair(pre_image, post_image, mode="concatenate")`  
   - **Role**: Concatenates pre+post images into 6 channels (or returns a
     tuple in siamese mode).  
   - **Used by**: `process_xbd_image_pair()`.  
   - **Status**: Active (core input assembly step).

6. `extract_sliding_window_patches_xbd(image, mask, ...)`  
   - **Role**: Sliding window extraction for xBD 1024×1024 images.  
   - **Used by**: `process_xbd_image_pair()`.  
   - **Status**: Active (core tiling step).

7. `process_xbd_image_pair(pre_image_path, post_image_path, post_json_path, ...)`  
   - **Role**: End‑to‑end preprocessing for one xBD pre/post pair:
     load → rasterize mask → concatenate → tile → save patches.  
   - **Used by**: `process_xbd_dataset.process_single_image_pair()`.  
   - **Status**: Active (primary xBD preprocessing API).

**Relations**  
`process_xbd_dataset.py` drives the batch run. It calls `process_xbd_image_pair()`,
which in turn calls the JSON parsing → rasterization → concatenation → tiling
helpers in order.

### `src/data/processing/__init__.py`
**Purpose**: Marks processing scripts as a module.  
**Functions**: None.  
**Status**: Active (module marker only).

### `src/data/processing/process_deepglobe_dataset.py`
**Purpose**: Batch script that walks all DeepGlobe splits, generates patches,
and writes `data/metadata/master_registry.csv`.  
**Status**: Active for offline preprocessing.

**Functions and Status**
1. `find_all_image_mask_pairs(data_dir, split)`  
   - **Role**: Discovers DeepGlobe image/mask pairs for a split.  
   - **Used by**: `process_deepglobe_dataset()`.  
   - **Status**: Active but **redundant wrapper** (directly calls `find_deepglobe_image_pairs`).

2. `create_master_registry(all_results, output_dir)`  
   - **Role**: Builds the DeepGlobe master registry CSV rows.  
   - **Used by**: `process_deepglobe_dataset()`.  
   - **Status**: Active.

3. `process_deepglobe_dataset(data_dir, output_base, ...)`  
   - **Role**: End‑to‑end driver for DeepGlobe preprocessing.  
   - **Used by**: Script entry point (`__main__`); manual execution.  
   - **Status**: Active (batch driver).

**Relations**  
`process_deepglobe_dataset()` → `process_deepglobe_image_pair()`
(from `preprocess_deepglobe.py`). Registry creation uses the metadata produced
by `process_deepglobe_image_pair()`.

### `src/data/processing/process_xbd_dataset.py`
**Purpose**: Multiprocessing script for xBD tiers (tier1, tier3, hold), generating
patches and `data/metadata/xbd_master_registry.csv`.  
**Status**: Active for offline preprocessing.

**Functions and Status**
1. `find_all_xbd_image_pairs(data_dir, tier)`  
   - **Role**: Wrapper for `find_xbd_image_pairs()` from preprocessing module.  
   - **Used by**: `process_xbd_dataset()`.  
   - **Status**: Active.

2. `get_disaster_info(json_path)`  
   - **Role**: Extracts disaster metadata (type, name, sensor).  
   - **Used by**: `process_single_image_pair()`.  
   - **Status**: Active.

3. `process_single_image_pair(pre_image_path, post_image_path, post_json_path, ...)`  
   - **Role**: Worker function calling `process_xbd_image_pair()` and aggregating
     per‑pair stats.  
   - **Used by**: `process_xbd_dataset()` via multiprocessing.  
   - **Status**: Active.

4. `create_master_registry(all_results, output_dir)`  
   - **Role**: Builds the xBD registry rows from results.  
   - **Used by**: `process_xbd_dataset()` and `process_xbd_test_split()`.  
   - **Status**: Active.

5. `process_xbd_dataset(data_dir, output_base, ...)`  
   - **Role**: End‑to‑end driver for xBD preprocessing for selected tiers.  
   - **Used by**: Script entry point (`__main__`); manual execution.  
   - **Status**: Active (batch driver).

**Relations**  
`process_xbd_dataset()` → `process_single_image_pair()` → `process_xbd_image_pair()`
(from `preprocess_xbd.py`). The registry creation uses metadata from the
preprocessing stage and is re‑used by the test split script.

### xBD Test‑Tier Processing (now inside `process_xbd_dataset.py`)
**Purpose**: Test‑tier processing is now handled by `process_xbd_dataset()` via
`tiers=['test']` and `append_to_existing=True`.  
**Status**: Active (built into the main xBD processing script).

**How to use**  
Call:
`process_xbd_dataset(data_dir, output_base, tiers=['test'], append_to_existing=True)`
to process only the test tier and append it to the existing registry.

## Active vs. Unused (Preprocessing Scope)

**Active (used directly in preprocessing pipelines)**
- All functions in `process_deepglobe_dataset.py`, `process_xbd_dataset.py`,
  and `process_xbd_test_split.py`.
- Core helpers in `preprocess_deepglobe.py` and `preprocess_xbd.py`.

**Currently Unused / Redundant in Preprocessing**
- `validate_deepglobe_mask()` in `preprocess_deepglobe.py` is not referenced
  elsewhere. It is a manual utility and is currently unused.
- `DEEPGLOBE_COLOR_MAP` and `DEEPGLOBE_CLASS_NAMES` in `preprocess_deepglobe.py`
  are not referenced inside preprocessing logic (constants kept for clarity).
- `find_all_image_mask_pairs()` in `process_deepglobe_dataset.py` is a thin
  wrapper around `find_deepglobe_image_pairs()` (redundant but harmless).

---

## Data Loading, Splits, and Transforms (Beginner-Friendly)

This section explains how the **processed tiles** are turned into **training
batches** and how **augmentation/normalization** is applied.

### `src/data/indexing/splits.py`
**Purpose**: Central split logic driven by metadata CSVs.  
**Status**: Active (used by `create_dataloaders()` and test scripts).

**Key Functions**
1. `normalize_path(path_str, project_root=None)`  
   - **Role**: Converts old absolute paths from CSVs into valid paths under the current project root.  
   - **Used by**: `normalize_dataframe_paths()`.  
   - **Status**: Active.

2. `normalize_dataframe_paths(df, project_root=None)`  
   - **Role**: Normalizes `file_path` and `mask_path` columns for portability.  
   - **Used by**: `load_deepglobe_metadata()`, `load_xbd_metadata()`.  
   - **Status**: Active.

3. `load_deepglobe_metadata(metadata_path=None)`  
   - **Role**: Loads DeepGlobe registry and filters to `dataset_origin == DeepGlobe`.  
   - **Used by**: `get_deepglobe_split()`.  
   - **Status**: Active.

4. `load_xbd_metadata(metadata_path=None)`  
   - **Role**: Loads xBD registry and normalizes paths.  
   - **Used by**: `get_xbd_split()`.  
   - **Status**: Active.

5. `get_deepglobe_split(split_name, metadata_path=None)`  
   - **Role**: Returns a split DataFrame using the `split` column (`train/valid/test`).  
   - **Extra checks**: Validates split names, sanity‑checks paths, and errors if validation is empty.  
   - **Status**: Active (critical for training).

6. `get_xbd_split(split_name, metadata_path=None)`  
   - **Role**: Maps `train -> tier3`, `val -> hold`, `test -> test` and returns that tier.  
   - **Status**: Active.

7. `verify_file_paths(df, ...)`, `print_split_summary(...)`, `check_xbd_overlap(...)`, `get_all_splits_summary(...)`  
   - **Role**: Sanity checks and reporting (optional).  
   - **Status**: Active but **manual** (used when this script is run directly).

**Relations**  
`create_dataloaders()` (in `dataloaders.py`) depends on this file to retrieve splits and ensure valid paths.

### `src/data/dataset.py`
**Purpose**: PyTorch datasets that read **processed tiles** and return `(image, mask, idx)`.  
**Status**: Active (used by `create_dataloaders()`).

**Key Classes**
1. `DeepGlobeDataset`  
   - **Role**: Loads 3‑channel RGB tiles and 1‑channel class masks.  
   - **Transforms**: Uses DeepGlobe train/val transforms by default.  
   - **Safety**: Clips invalid mask values into [0..6] and handles NaN/Inf.  
   - **Status**: Active.

2. `XBDDataset`  
   - **Role**: Loads 6‑channel `.npz` tiles (pre+post) and mask PNGs.  
   - **Transforms**: Uses xBD train/val transforms by default.  
   - **Safety**: Validates shape, clamps invalid values, fixes NaN/Inf.  
   - **Status**: Active.

**Relations**  
Both dataset classes are consumed by `create_dataloaders()` and by `test.py` when evaluating.

### `src/data/dataloaders.py`
**Purpose**: Build DataLoaders for DeepGlobe and xBD with sampling strategies.  
**Status**: Active (used by `main.py` training and smoke tests).

**Key Functions**
1. `worker_init_fn(worker_id, seed)`  
   - **Role**: Ensures deterministic data shuffling across workers.  
   - **Status**: Active when `seed` is provided.

2. `collate_with_indices(batch)`  
   - **Role**: Collates `(image, mask, idx)` tuples to keep indices for OHEM.  
   - **Status**: Active in training loaders.

3. `create_dataloaders(...)`  
   - **Role**: Loads metadata splits, builds datasets, applies sampling logic, and returns 4 loaders.  
   - **Sampling**: Uses xBD bucket sampling by default; OHEM and rare sampling can override.  
   - **Safety**: Hard‑fails if DeepGlobe validation is empty.  
   - **Status**: Active.

4. `create_alternating_iterators(dg_train, xbd_train)`  
   - **Role**: Alternating iterator for 1:1 task mixing.  
   - **Status**: Available utility; training uses its own alternating loop in `trainer.py`.

**Relations**  
This file connects **metadata** → **datasets** → **sampling** → **training batches**.  
It relies on `sampling/*`, `dataset.py`, and `indexing/splits.py`.

### `src/data/transforms/transforms.py` and `src/data/transforms/__init__.py`
**Purpose**: Data augmentation + normalization pipelines using Albumentations.  
**Status**: Active.

**Key Functions**
- `load_normalization_stats()` loads `data/metadata/normalization_stats.json`.  
- `get_deepglobe_train_transforms()` / `get_deepglobe_val_transforms()`  
  - Geometric flips + mild photometric noise for training; only normalization for val.  
- `get_xbd_train_transforms()` / `get_xbd_val_transforms()`  
  - Similar logic but for 6‑channel inputs, ensuring consistent transforms across pre/post channels.  
- `get_train_transforms(task)` / `get_val_transforms(task)`  
  - Convenience wrappers by task name.

**Relations**  
Called by dataset classes and by smoke‑test scripts.  
Normalization stats are computed by the stats scripts below.

### `src/data/stats/compute_norm_stats.py`
**Purpose**: Compute per‑channel mean/std for DeepGlobe and xBD.  
**Status**: Active **manual** utility (run once after preprocessing).

**Key Functions**
- `compute_deepglobe_stats(...)`, `compute_xbd_stats(...)`: read metadata and images.  
- `main()`: writes `normalization_stats.json`.
They are used in A.Normalize within the transform pipeline to mathematically center and scale pixel values (subtract mean, divide by std) so the model receives consistent, zero-centered inputs for faster and more stable training.

### `src/data/stats/verify_norm_stats.py`
**Purpose**: Sanity‑check normalization stats.  
**Status**: Active **manual** utility.
It verifies the results by loading the JSON file and asserting that the stored mean and standard deviation arrays have the correct shape and number of channels (3 for DeepGlobe, 6 for xBD).

---

## Sampling and Imbalance Handling

### `src/data/sampling/bucket_sampler.py`
**Purpose**: Smart batch sampler for xBD (empty/building/damage buckets).  
**Status**: Active (used in `create_dataloaders()`).

**Key Class**
- `BucketBatchSampler`: Enforces per-batch ratios:
  - **Empty**: 10%
  - **Building**: 60%
  - **Damage**: 30%
  - **Destroyed Boost**: 50% (increases probability of picking 'destroyed' tiles within the damage bucket). Inside the Damage Bucket

### `src/data/sampling/ohem_sampler.py`
**Purpose**: Online Hard Example Mining for batch selection.  
**Status**: Active when `ohem.enabled` is true.

**Key Classes**
- `OHEMBatchSampler`: Tracks loss history and samples hard batches.
  - **Temperature**: 1.0 (linear preference for hard examples).
  - **Warmup**: 100 batches (uniform sampling before OHEM starts).
  - **Update Frequency**: Adaptive (25-100 batches depending on dataset size).
- `OHEMPixelSampler`: pixel-level OHEM utility (not wired into training; kept as standalone).

### `src/data/sampling/rare_class_sampler.py`
**Purpose**: Density-aware sampling for rare classes.  
**Status**: Active when `rare_sampling.enabled` is true.

**Key Concepts & Mechanism**
- **Density-Awareness**: Instead of a binary "has rare class" check, the sampler reads the exact pixel counts from the metadata. It calculates the *percentage* of the tile covered by rare classes (e.g., "Tile A is 0.5% water, Tile B is 45% water"/"Range"/"Barren").
- **Dynamic Weighting (Bucketing)**:
  1. The rare pixel percentage is compared against configurable "density buckets" (e.g., Bucket 1: 0-5%, Bucket 2: 5-20%, Bucket 3: >20%).
  2. Each bucket has a specific weight multiplier (e.g., 2.0x, 4.0x, 6.0x).
  3. **Result & Mechanism**: 
     - These weights are normalized into a probability distribution (where all probabilities sum to 1.0).
     - A tile with a weight of **6.0** (Bucket 3) is mathematically **6 times more likely** to be selected by the `WeightedRandomSampler` than a background tile (weight 1.0).
     - Over an epoch, this ensures the model sees "high information" tiles (e.g., 45% rare class) significantly more often than "low information" tiles (0.5% rare class), combating class imbalance.

**Key Functions (Implementation)**
- `compute_density_weights(...)`: **(Implements the "Density-Awareness" concept)**
  - Iterates over all tiles and calculates the percentage of rare pixels (as described in "Key Concepts" above).
  - Assigns weights based on configurable "density buckets" (e.g., 0-1%, 1-10%, >10%).
  - **Weights**: Typically range from **1.0** (background) to **6.0** (high density rare class).
- `blend_probabilities(...)`: **(Combines Density + OHEM strategies)**
  - Takes the density weights calculated above and blends them with OHEM probabilities (and uniform random probabilities).
  - **Default Mix**: 
    - **50% Rare** (from `compute_density_weights`): Focus on class imbalance.
    - **30% OHEM**: Focus on hard examples (high loss).
    - **20% Random**: Maintains dataset diversity and stability.
- `WeightedBatchSampler`: Uses the final blended probabilities to randomly select batch indices with replacement.

### `src/data/sampling/sampling.py`
**Purpose**: Core utility functions for pixel distribution parsing and legacy sampling logic.
**Status**: Mixed (some utilities active, some legacy).

**Active Utilities**
- `parse_pixel_distribution(str)`: Converts stringified dictionary from metadata CSV (e.g., `"{0: 100, 1: 50}"`) back into a Python dictionary. Used by all samplers.
- `get_xbd_bucket(dist)`: Categorizes a tile into **Empty**, **Building**, or **Damage** buckets based on its pixel content.
  - **Rule**: If any damage pixels exist -> **Damage**. Else if any building pixels -> **Building**. Else -> **Empty**.
  - **Destroyed Flag**: Also checks if "destroyed" class pixels are present for the boost logic.

**Legacy (not used in current training pipeline)**
- `create_xbd_weighted_sampler(...)` and `get_xbd_sampler(...)`: Older implementations of weighted sampling, now superseded by `BucketBatchSampler` and `rare_class_sampler.py`. Kept for backward compatibility or reference.

---

## Models and Architecture

### `src/models/model.py`
**Purpose**: Multi‑task model combining shared encoder/decoder with two task heads.  
**Status**: Active (used in `main.py`, `test.py`, smoke tests).

**Key Class**
- `MultiTaskSegmentationModel`  
  - DeepGlobe path: StemA → Encoder → Decoder → HeadA (7 classes).  
  - xBD path: StemB → Encoder → Decoder → HeadB (5 classes).

### `src/models/stems.py`
**Purpose**: Input adapters for 3‑channel vs 6‑channel inputs.  
**Status**: Active.

### `src/models/encoder.py`
**Purpose**: Encoders for feature extraction.  
**Status**: Active.

**Encoders**
- `EncoderResNet50`: default backbone, ImageNet‑pretrained.  
- `EncoderEfficientNetB4`: optional (requires `timm`), projected to ResNet‑compatible channels.  
- `create_encoder(...)`: factory selector.

### `src/models/decoders.py`
**Purpose**: Decoder + heads for segmentation.  
**Status**: Active.

**Key Components**
- `UNetResNet50Decoder`: U‑Net style with GroupNorm.  
- `FPNDecoder`: Feature Pyramid Network decoder.  
- `SegHead`, `HeadA`, `HeadB`: final 1×1 conv heads.  
- `safe_group_norm_groups(...)`: helper to avoid invalid GroupNorm configs.

**Relations**  
`MultiTaskSegmentationModel` composes stems + encoder + decoder + heads.

---

## Loss Functions and Training Objectives

### `src/losses/losses.py`
**Purpose**: All loss implementations and a factory to build them from config.  
**Status**: Active.

**Core Losses**
- `SoftDiceLoss`: Optimizes the Dice coefficient directly, dealing well with class imbalance by focusing on the overlap between predicted and ground truth regions.
- `FocalLoss`: Down-weights easy examples and focuses training on hard negatives, effectively handling extreme class imbalance (e.g., small buildings vs vast background).
- `DeepGlobeLoss`: A composite loss (Weighted CrossEntropy + Dice) that combines pixel-wise accuracy with region-based overlap, ignoring the "unknown" class (ID 6).
- `XBDLoss`: A composite loss (Weighted CrossEntropy + Dice + Focal) tailored for building damage, using Focal loss to specifically target hard-to-classify damage levels.
- `compute_dg_class_weights(...)`, `compute_xbd_class_weights(...)`: Helper functions that calculate inverse frequency weights to penalize errors on rare classes more heavily.

**Advanced Losses**
- `UnifiedFocalLoss`: A generalization of Focal Loss that treats all classes symmetrically and can handle different gamma/delta parameters per class for fine-grained control.
- `TopKDiceLoss`: A variant of Dice loss that only computes gradients for the top-K% hardest pixels, ignoring easy regions entirely.
- `AdvancedLoss`: A heavy-duty combination of UnifiedFocal, TopKDice, and Lovasz losses designed for maximum performance in late-stage training.
- `UncertaintyWeightedMTL`: A multi-task learning strategy that learns to weigh each task's loss automatically based on the model's uncertainty (homoscedastic uncertainty).
- `create_loss_function(...)`: Factory driven by config.

### `src/losses/lovasz.py`
**Purpose**: Lovasz-Softmax and Lovasz-Hinge for IoU-aligned training.  
**Status**: Active (used by `CEDiceLovaszLoss` and `AdvancedLoss`).

**Key Loss**
- `LovaszSoftmaxLoss`: A surrogate loss that directly optimizes the Jaccard index (IoU), which is the primary evaluation metric, rather than just pixel-wise accuracy.

---

## Training Engine and Methodology

### `src/engine/trainer.py`
**Purpose**: Full training loop, validation, and checkpointing.  
**Status**: Active (called by `main.py`).

**Key Functions**
- `train_one_epoch_dg_only(...)`: Stage‑A warmup (DeepGlobe only).  
- `train_one_epoch(...)`: Stage‑B alternating batches (DG ↔ xBD).  
- `validate(...)`: Validation for both tasks with strong sanity checks.  
- `train_multi_task(...)`: Orchestrates curriculum (Stage A + B), logging, checkpoints, and early stopping.

**Key Classes**
- `CheckpointManager`: saves `latest.pth` per epoch.  
- `StepCheckpointManager`: saves mid‑epoch checkpoints for power‑outage recovery.

**Methodology (Beginner Summary)**
- **Stage A** (warmup): Train only DeepGlobe to stabilize the encoder/decoder.  
- **Stage B**: Alternate DeepGlobe and xBD batches to learn both tasks.  
- **Combined score**: `0.5 * DG mIoU + 0.5 * xBD IoU (macro)` drives early stopping and LR scheduling.

### `src/utils/training_utils.py`
**Purpose**: Optimizers, schedulers, early stopping, GPU config.  
**Status**: Active (used by `main.py`).

**Highlights**
- `WarmupScheduler` wraps a scheduler with linear warmup.  
- `create_optimizer(...)`, `create_scheduler(...)`, `create_early_stopping(...)`.

### `src/utils/logger.py`
**Purpose**: TensorBoard + optional WandB logging.  
**Status**: Active when logging is enabled.

---

## Metrics, Plotting, and Inference Utilities

### `src/utils/metrics.py`
**Purpose**: Stable metrics via confusion matrix accumulation.  
**Status**: Active (used in `trainer.py` and `test.py`).

### `src/utils/plotting.py`
**Purpose**: Generates plots from TensorBoard logs.  
**Status**: Active (used at end of `main.py`).

### `src/utils/tta.py`
**Purpose**: Test‑time augmentation (TTA) inference.  
**Status**: Implemented but **not wired into training/validation** by default.

---

## Training and Evaluation Entry Points

### `main.py`
**Purpose**: Production training entry point with CLI, resume, and plotting.  
**Status**: Active (primary training script).

**Key Behaviors**
- Handles curriculum learning, advanced losses, OHEM, uncertainty MTL.  
- Auto‑detects GPU and adjusts batch size.  
- Supports resuming from `latest.pth` or step checkpoint.  
- Generates plots and exports results after training.

### `test.py`
**Purpose**: Evaluation on test splits with metrics and visualizations.  
**Status**: Active (manual usage).

**Features**
- Auto‑loads config from checkpoint dir if available.  
- Computes metrics for both tasks.  
- Saves JSON + text report + plots + optional visualizations.

---

## Smoke Tests and Diagnostics

### `src/engine/smoke_test.py`
**Purpose**: End‑to‑end smoke tests (dataloaders, model, losses, metrics, one epoch).  
**Status**: Active (manual).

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

---

## Tests and Redundancy Notes

### `tests/deepglobe_preprocessing/test_deepglobe_preprocessing.py`
**Status**: **Likely outdated**.  
**Reason**: Imports `tile_deepglobe_image_pair` and `src.data.preprocess_deepglobe`, but the
function was renamed and the module path is now `src.data.preprocessing.preprocess_deepglobe`.

### `tests/xbd_preprocessing/test_xbd_preprocessing.py`
**Status**: Active (uses current `process_xbd_image_pair` and `find_xbd_image_pairs`).

---

## Global Active vs. Redundant (Post‑Preprocessing)

**Actively used in training/evaluation**
- `main.py`, `src/engine/trainer.py`, `src/data/dataloaders.py`, `src/data/dataset.py`
- `src/models/*`, `src/losses/*`, `src/utils/metrics.py`, `src/utils/logger.py`
- `src/data/transforms/transforms.py`, `src/data/indexing/splits.py`

**Manual / offline scripts**
- `src/data/stats/*`, `src/analysis/*`, `src/engine/smoke_test.py`,
  `src/data/smoke_test_dataloading.py`, `test.py`

**Redundant or legacy**
- `create_xbd_weighted_sampler()` and `get_xbd_sampler()` (legacy sampler path).
- `OHEMPixelSampler` (implemented but not wired into loss pipeline).
- `src/utils/tta.py` (implemented, not used by default).
- `tests/deepglobe_preprocessing/test_deepglobe_preprocessing.py` (outdated imports).
