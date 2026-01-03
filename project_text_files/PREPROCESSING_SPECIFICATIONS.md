# Preprocessing Specifications for Multi-Task Satellite Segmentation

## 1. Objective and Scope
This document defines the automated pipeline for converting raw DeepGlobe and xBD datasets into a unified format suitable for Multi-Task Learning (MTL). The goal is to generate $512 \times 512$ pixel patches with synchronized semantic masks.

## 2. Input/Output Definition

### Inputs:
- **DeepGlobe**: $2448 \times 2448$ RGB satellite images and RGB masks.
- **xBD**: $1024 \times 1024$ Pre/Post-disaster RGB image pairs and JSON polygon annotations.

### Output:
- **DeepGlobe**: Standardized $512 \times 512$ .png patches for images (3-channel RGB).
- **xBD**: Standardized $512 \times 512$ patches for images:
  - **6-channel images saved as `.npz`** (NumPy compressed format) - contains pre-disaster RGB (channels 0-2) + post-disaster RGB (channels 3-5)
  - **Post-disaster visualization PNG** (`*_post.png`) - extracted from channels 3-5 for visualization purposes only
  - **Rationale**: Standard PNG format cannot store 6 channels (max 4: RGBA), so `.npz` is used to preserve all 6 channels
- **Masks**: Standardized $512 \times 512$ 8-bit single-channel .png masks for labels (both datasets).

## 3. Detailed Preprocessing Plan

### Phase 1: DeepGlobe Land Cover Processing

**Color Mapping**: Convert RGB masks to integer class IDs [0-6] using the following mapping:
- Urban: (0, 255, 255) -> ID 0
- Agriculture: (255, 255, 0) -> ID 1
- Range: (255, 0, 255) -> ID 2
- Forest: (0, 255, 0) -> ID 3
- Water: (0, 0, 255) -> ID 4
- Barren: (255, 255, 255) -> ID 5
- Unknown/Void: (0, 0, 0) -> ID 6

**Sliding Window Tiling**:
- Resolution: $512 \times 512$.
- Stride: 484 pixels (approx. 6% overlap) to accommodate the $2448 \times 2448$ dimensions and ensure edge coverage.
- Filtration: Remove tiles with >90% "Unknown" class pixels to minimize noise.

### Phase 2: xBD Building Damage Processing

**Image Pairing**: Concatenate Pre-disaster and Post-disaster images to create a 6-channel input (RGB-RGB) or maintain as separate streams for a Siamese-style input.

**Mask Rasterization**:
- Parse JSON building polygons.
- Burn polygons into a blank raster mask using OpenCV or rasterio.
- Label Encoding:
  - Background (No building): 0
  - No Damage: 1
  - Minor Damage: 2
  - Major Damage: 3
  - Destroyed: 4

**Tiling**:
- Divide each $1024 \times 1024$ image into exactly four $512 \times 512$ tiles (Stride = 512, No overlap).
- Damage-Aware Sampling: To counter class imbalance, implement a "Building-only" filter. Discard tiles containing zero buildings unless they are needed as negative samples for the "No Damage" class.

### Phase 3: Global Normalization and Metadata

**Spectral Analysis**: Calculate the mean and standard deviation for the entire processed corpus (separately for DeepGlobe and xBD) to facilitate Z-score normalization.

**Metadata Generation**: Produce a master_registry.csv containing:
- file_path: Path to the image patch.
- mask_path: Path to the corresponding mask patch.
- dataset_origin: (DeepGlobe / xBD).
- task_type: (Land_Cover / Damage).
- pixel_distribution: Frequency count of each class within the tile.

## 4. Technical Constraints & Performance

**Tiling Logic**: Use the patchify or skimage.util.view_as_windows library for memory-efficient patch extraction.

**Multiprocessing**: Utilize Python multiprocessing to parallelize tiling across CPU cores, as image I/O is the primary bottleneck.

**Dtype Precision**: All images must be cast to uint8 for storage to optimize disk space (600GB limit), and normalized to float32 during the training runtime.

## Senior Specialist Commentary for the User

Now that we have the blueprint, here is how I recommend we execute these steps:

**The Coordinate Alignment Issue**: For xBD, we must ensure that the "Pre" and "Post" disaster images are perfectly aligned. If they aren't, the model will see a shifted building and label it as "Destroyed." We should run a quick check using the AROSICS library mentioned in your document if we detect sub-pixel shifts.

**Class Imbalance in xBD**: This is your biggest challenge. "Destroyed" buildings often account for less than 5% of the total pixels. When we write the tiling script, we should include a "sampling ratio" where we keep 100% of tiles with "Destroyed" buildings but only 20% of tiles with "No Damage" buildings to help the model learn the rare classes.

