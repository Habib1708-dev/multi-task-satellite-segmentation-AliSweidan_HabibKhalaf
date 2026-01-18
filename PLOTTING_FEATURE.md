# Training Results Plotting Feature

## Overview

Automatic plot generation for training results has been integrated into the enhanced pilot training script. The feature generates comprehensive visualizations from TensorBoard logs at the end of training.

## Features

### Generated Plots

1. **Loss Curves** (`loss_curves.png`)
   - Training and validation loss for DeepGlobe
   - Training and validation loss for xBD
   - Side-by-side comparison

2. **Metrics Curves** (`metrics_curves.png`)
   - DeepGlobe mIoU progression
   - xBD IoU (Destroyed and Macro) progression
   - Best values highlighted

3. **Learning Rate Schedule** (`learning_rate.png`)
   - LR changes over training epochs
   - Log scale for better visualization

4. **Uncertainty MTL Weights** (`mtl_weights.png`)
   - Task weights for DeepGlobe and xBD (if Uncertainty MTL enabled)
   - Shows automatic task balancing

5. **Combined Score** (`combined_score.png`)
   - Combined score progression (0.5 * DG mIoU + 0.5 * xBD Macro IoU)
   - Best value highlighted

6. **Final Scores** (`final_scores.png`)
   - Bar chart of final best scores
   - Always generated (even without TensorBoard)

## Usage

### Automatic Generation

Plots are automatically generated at the end of `pilot_train_enhanced.py` when TensorBoard logging is enabled:

```bash
python pilot_train_enhanced.py --epochs 5
```

Plots are saved to: `checkpoints/pilot_enhanced/plots/`

### Manual Generation

You can also generate plots manually:

```python
from src.utils.plotting import generate_training_plots
from pathlib import Path

generate_training_plots(
    log_dir=Path("runs/pilot_resnet50_unet_bs8"),
    best_scores={
        'dg_mIoU': 0.45,
        'xbd_iou_destroyed': 0.15,
        'xbd_iou_macro': 0.35,
        'combined': 0.40
    },
    output_dir=Path("plots/"),
    run_name="pilot_run"
)
```

## Project Structure

```
src/utils/
├── plotting.py          # Main plotting utilities
├── logger.py            # TensorBoard logging
└── __init__.py          # Exports plotting functions

checkpoints/pilot_enhanced/
└── plots/               # Generated plots directory
    ├── loss_curves.png
    ├── metrics_curves.png
    ├── learning_rate.png
    ├── mtl_weights.png
    ├── combined_score.png
    └── final_scores.png
```

## Dependencies

- `matplotlib` - Plotting library
- `tensorboard` - For reading event files (optional, falls back gracefully)
- `numpy` - Numerical operations

## Verification (Smoke Test)

To verify the plotting feature works:

1. **Run a quick pilot training:**
   ```bash
   python pilot_train_enhanced.py --epochs 2
   ```

2. **Check for generated plots:**
   ```bash
   ls checkpoints/pilot_enhanced/plots/
   ```

3. **Verify plots contain data:**
   - Open the PNG files
   - Check that curves show training progression
   - Verify final scores match console output

## Edge Cases Handled

- **No TensorBoard data**: Still generates final scores plot
- **Missing metrics**: Plots show "No data available" message
- **TensorBoard not installed**: Gracefully falls back to final scores only
- **Empty log directory**: Handles gracefully with warnings

## Validation Loss Logging

Validation losses are now automatically computed and logged:
- `val/deepglobe/loss` - DeepGlobe validation loss (computed during validation)
- `val/xbd/loss` - xBD validation loss (computed during validation)

This enables complete loss curve plots showing both training and validation losses for both tasks.

## Integration Points

- **pilot_train_enhanced.py** (lines 357-386): Automatic plot generation after training
- **src/utils/plotting.py**: Core plotting functionality
- **src/utils/logger.py**: Provides TensorBoard log directory

## Future Enhancements

Potential additions:
- Per-class IoU curves
- Confusion matrix visualization
- Training/validation accuracy curves
- Gradient norm plots
- Batch time statistics
- Memory usage plots
