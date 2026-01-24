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
  use multiprocessing, and build registry CSVs.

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
Contains multiprocessing scripts that run full dataset preprocessing. These are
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
   - **Used by**: `tile_deepglobe_image_pair()`.  
   - **Status**: Active (core conversion step).

4. `validate_deepglobe_mask(mask_class_ids)`  
   - **Role**: Validates that mask contains only class IDs 0‑6.  
   - **Used by**: Not called elsewhere in repo.  
   - **Status**: **Not referenced** outside this file. It is a utility that can
     still be used manually; not deprecated, but currently unused in code.

5. `extract_sliding_window_patches(image, mask, ...)`  
   - **Role**: Sliding window extraction of 512×512 patches with optional
     filtering of “Unknown” pixels.  
   - **Used by**: `tile_deepglobe_image_pair()`.  
   - **Status**: Active (core tiling step).

6. `process_deepglobe_image_pair(image_path, mask_rgb_path, output_dir, ...)`  
   - **Role**: Orchestrates full preprocessing for a single image+mask pair:
     load → convert mask → tile → filter → save patches.  
   - **Used by**: `process_deepglobe_dataset.process_single_image()`.  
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
**Purpose**: Multiprocessing script that walks all DeepGlobe splits, generates
patches, and writes `data/metadata/master_registry.csv`.  
**Status**: Active for offline preprocessing.

**Functions and Status**
1. `find_all_image_mask_pairs(data_dir, split)`  
   - **Role**: Discovers DeepGlobe image/mask pairs for a split.  
   - **Used by**: `process_deepglobe_dataset()`.  
   - **Status**: Active (wrapper around `preprocess_deepglobe.find_deepglobe_image_pairs`).

2. `process_single_image(image_path, mask_path, output_base, split, ...)`  
   - **Role**: Worker function that calls `process_deepglobe_image_pair()` and
     builds per‑image metadata.  
   - **Used by**: `process_deepglobe_dataset()` via `multiprocessing.Pool`.  
   - **Status**: Active.

3. `create_master_registry(all_results, output_dir)`  
   - **Role**: Builds the DeepGlobe master registry CSV rows.  
   - **Used by**: `process_deepglobe_dataset()`.  
   - **Status**: Active.

4. `process_deepglobe_dataset(data_dir, output_base, ...)`  
   - **Role**: End‑to‑end driver for DeepGlobe preprocessing.  
   - **Used by**: Script entry point (`__main__`); manual execution.  
   - **Status**: Active (batch driver).

**Relations**  
`process_deepglobe_dataset()` → `process_single_image()` → `process_deepglobe_image_pair()`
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

### `src/data/processing/process_xbd_test_split.py`
**Purpose**: Processes only the xBD `test` tier and appends results to the
existing `xbd_master_registry.csv`.  
**Status**: Active for offline preprocessing (test tier only).

**Functions and Status**
1. `process_xbd_test_split(data_dir, output_base, metadata_dir, ...)`  
   - **Role**: Runs test‑tier preprocessing and merges results into the existing
     xBD registry.  
   - **Used by**: Script entry point (`__main__`); manual execution.  
   - **Status**: Active.

**Relations**  
Imports `process_single_image_pair()` and `create_master_registry()` from
`process_xbd_dataset.py`, and uses `find_xbd_image_pairs()` from
`preprocess_xbd.py`. This makes `process_xbd_test_split.py` a lightweight,
test‑tier wrapper around the main xBD preprocessing pipeline.

## Active vs. Unused (Preprocessing Scope)

**Active (used directly in preprocessing pipelines)**
- All functions in `process_deepglobe_dataset.py`, `process_xbd_dataset.py`,
  and `process_xbd_test_split.py`.
- All helper functions in `preprocess_deepglobe.py` and `preprocess_xbd.py`
  except one noted below.

**Currently Unused (but still useful utility)**
- `validate_deepglobe_mask()` in `preprocess_deepglobe.py` is not referenced
  elsewhere. It is not deprecated, but it is not called by the pipeline.

---

If you want, I can continue the report with the next major subsystem
(data loading, datasets, transforms, or model/training). Tell me which to
cover next and I will extend this file.
