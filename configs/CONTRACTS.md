configs/CONTRACTS.md
# Task and Input Contracts - LOCKED

This document defines the locked contracts for the Multi-Task Satellite Segmentation project. These parameters are fixed and should not be changed without careful consideration.

## Input Mode Contracts

### xBD Dataset
- **Input Mode**: **6-channel concatenate** (LOCKED)
  - Pre-disaster RGB (3 channels) + Post-disaster RGB (3 channels) = 6 channels
  - Channels are concatenated along the channel dimension: `[Pre_R, Pre_G, Pre_B, Post_R, Post_G, Post_B]`
  - **Rationale**: Data has already been processed in this format (saved as .npz files)
  - **Alternative (NOT USED)**: Siamese architecture with separate streams

### DeepGlobe Dataset
- **Input Mode**: **3-channel RGB** (LOCKED)
  - Standard RGB satellite imagery

## Data Configuration Contracts

### Tile/Patch Size
- **Tile Size**: **512×512 pixels** (LOCKED)
  - All patches from both datasets are standardized to this size
  - Used for both training and inference

### Input Channels
- **xBD**: `xbd_in_channels = 6` (LOCKED)
- **DeepGlobe**: `deepglobe_in_channels = 3` (LOCKED)

## Task Configuration Contracts

### Land Cover Classification (DeepGlobe)
- **Number of Classes**: **7** (LOCKED)
  - Class 0: Urban
  - Class 1: Agriculture
  - Class 2: Range
  - Class 3: Forest
  - Class 4: Water
  - Class 5: Barren
  - Class 6: Unknown/Void

### Building Damage Assessment (xBD)
- **Number of Classes**: **5** (LOCKED)
  - Class 0: Background/No Building
  - Class 1: No Damage
  - Class 2: Minor Damage
  - Class 3: Major Damage
  - Class 4: Destroyed

## Training Configuration (Default Values)

These are the default values in the config, but can be adjusted for experimentation:

### Batch Sizes
- `batch_size_lc = 16` (Land Cover)
- `batch_size_dmg = 16` (Damage)

### Task Mixing Strategy
- Default: `task_mixing_strategy = "alternate"`
  - Alternates between tasks each batch for balanced learning
- Alternative options: `"ratio"` or `"sequential"`

### Loss Weights
- `w_lc = 1.0` (Land Cover loss weight)
- `w_dmg = 1.0` (Damage loss weight)
- Combined loss: `L_total = w_lc * L_lc + w_dmg * L_dmg`

## Implementation Notes

1. **xBD 6-channel format**: The preprocessing pipeline saves 6-channel images as `.npz` files (NumPy compressed format). 
   - **Why .npz instead of PNG?**: Standard PNG format cannot store 6 channels (PNG supports 1, 2, 3, or 4 channels max: grayscale, grayscale+alpha, RGB, RGBA). Since we concatenate pre-disaster RGB (3 ch) + post-disaster RGB (3 ch) = 6 channels, we use `.npz` to preserve all channels.
   - **Additional files**: A post-disaster visualization PNG (`*_post.png`) is also saved for visualization purposes (extracted from channels 3-6 of the 6-channel image).
   - **Data loader requirement**: The data loader must handle `.npz` format and load the 'image' key from the compressed file.
   - **Note**: This deviates from the original PREPROCESSING_SPECIFICATIONS.md which specified PNG output, but is necessary due to PNG format limitations.

2. **Model Architecture**: The encoder must accept variable input channels:
   - First layer should handle 3 channels for DeepGlobe
   - First layer should handle 6 channels for xBD
   - OR: Use separate input layers and merge features later

3. **Task Heads**: Two separate decoder heads are required:
   - Land Cover head: Outputs 7 classes
   - Damage head: Outputs 5 classes

## Files

- **YAML Config**: `configs/base_config.yaml`
- **Python Config**: `configs/base_config.py`

Both files contain the same contract definitions and can be used interchangeably.

