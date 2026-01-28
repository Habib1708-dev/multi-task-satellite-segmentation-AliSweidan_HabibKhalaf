# Multi-Task Satellite Segmentation

A deep learning system for multi-task semantic segmentation of satellite imagery, combining land cover classification (DeepGlobe) and building damage assessment (xBD) in a unified model.

## Project Summary

This project implements a multi-task learning framework that simultaneously performs two related satellite image segmentation tasks:

1. **DeepGlobe Land Cover Segmentation**: Classifies satellite images into 7 land cover classes (Urban, Agriculture, Rangeland, Forest, Water, Barren, Unknown)
2. **xBD Building Damage Assessment**: Assesses building damage from disaster imagery into 5 damage classes (Background, No Damage, Minor Damage, Major Damage, Destroyed)

The model uses a shared encoder-decoder architecture with task-specific heads, enabling knowledge transfer between the two tasks. Training employs curriculum learning with a warmup stage (DeepGlobe-only) followed by multi-task training.

### Key Features

- Multi-task learning with shared backbone and task-specific heads
- Curriculum learning: Stage A (DeepGlobe warmup) + Stage B (multi-task)
- Advanced loss functions: CE+Dice, Focal Loss, Lovász Loss, UnifiedFocal Loss
- Class imbalance handling: weighted losses, OHEM, density-aware sampling
- Uncertainty-weighted multi-task learning for automatic task balancing
- Support for ResNet50 and EfficientNet-B4 encoders
- Support for U-Net and FPN decoders
- Comprehensive evaluation metrics and visualization tools

## Data Requirements

### Datasets Needed

The project requires two datasets:

1. **DeepGlobe Land Cover Dataset**
   - Download from: [DeepGlobe Challenge](http://deepglobe.org/)
   - Required files: RGB satellite images and corresponding segmentation masks
   - Expected format: Images and masks in PNG format

2. **xBD (xView2 Building Damage) Dataset**
   - Download from: [xView2 Challenge](https://xview2.org/)
   - Required files: Pre-disaster and post-disaster image pairs with building damage annotations
   - Expected format: Images in PNG format, annotations in JSON format

### Data Organization

Place your raw datasets in the following structure:

```
data/
├── raw/
│   ├── DeepGlobe Dataset/
│   │   └── [DeepGlobe images and masks]
│   └── xBD Dataset/
│       └── xbd/
│           ├── tier1/
│           │   ├── images/
│           │   └── labels/
│           ├── tier3/
│           │   ├── images/
│           │   └── labels/
│           └── hold/
│               ├── images/
│               └── labels/
└── processed/
    ├── deepglobe_v2/
    │   ├── train/
    │   │   ├── images/
    │   │   └── masks/
    │   ├── valid/
    │   │   ├── images/
    │   │   └── masks/
    │   └── test/
    │       ├── images/
    │       └── masks/
    └── xbd/
        ├── tier1/
        ├── tier3/
        └── hold/
```

### Data Preprocessing

The project expects preprocessed data in `data/processed/`. The preprocessing pipeline:

1. **DeepGlobe**: Converts images and masks to 512×512 patches, creates train/valid/test splits
2. **xBD**: Processes pre/post-disaster image pairs, extracts building polygons, creates 512×512 patches

Metadata files are required in `data/metadata/`:
- `deepglobe_v2_registry.csv`: Registry of all DeepGlobe patches with paths and metadata
- `xbd_master_registry.csv`: Registry of all xBD patches with paths, tiers, and metadata
- `normalization_stats.json`: Dataset normalization statistics

**Note**: The preprocessing scripts are not included in this repository. You will need to:
1. Download the raw datasets
2. Run preprocessing scripts to create patches and generate metadata files
3. Ensure the metadata CSV files follow the expected format (see existing files in `data/metadata/` for reference)

## Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended: 8GB+ VRAM)
- PyTorch 1.9+ with CUDA support

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd multi-task-satellite-segmentation
```

2. Create a virtual environment:
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install numpy pandas pillow opencv-python matplotlib seaborn tqdm tensorboard pyyaml scikit-learn
```

**Note**: Adjust the PyTorch installation command based on your CUDA version. See [PyTorch installation guide](https://pytorch.org/get-started/locally/) for details.

## Configuration

The project uses configuration files in `configs/`. The main configuration is `configs/base_config.yaml`, which includes:

- Model architecture (encoder/decoder types)
- Training hyperparameters (batch size, learning rate, epochs)
- Loss function configuration
- Data paths and metadata locations
- GPU auto-configuration settings

You can override settings via command-line arguments or by providing a custom config file.

## Usage

### Training

Train the model with default settings:

```bash
python train.py
```

Train with custom parameters:

```bash
python train.py --epochs 100 --warmup-epochs 2 --run-name my_experiment
```

Run a quick smoke test:

```bash
python train.py --smoke-test
```

Resume training from a checkpoint:

```bash
python train.py --resume checkpoints/production_run/checkpoints/latest.pth
```

**Key Training Arguments:**
- `--epochs`: Total number of training epochs (default: 100)
- `--warmup-epochs`: Number of DeepGlobe-only warmup epochs (default: 2)
- `--run-name`: Name for the checkpoint directory (default: production_run)
- `--encoder`: Encoder type (resnet50 or efficientnet_b4)
- `--decoder`: Decoder type (unet or fpn)
- `--smoke-test`: Quick test mode (2 epochs, limited steps)
- `--resume`: Path to checkpoint file to resume from
- `--resume-latest`: Automatically resume from latest checkpoint

### Evaluation

Evaluate a trained model on test sets:

```bash
python test.py --checkpoint checkpoints/production_run/checkpoints/best_combined.pth
```

Use the latest checkpoint:

```bash
python test.py --latest
```

Save prediction visualizations:

```bash
python test.py --checkpoint best_combined.pth --save-predictions --num-visualizations 20
```

**Key Test Arguments:**
- `--checkpoint`: Path to checkpoint file
- `--latest`: Use the most recent checkpoint automatically
- `--batch-size`: Batch size for evaluation (default: auto-detect from GPU)
- `--max-samples`: Limit number of test samples (for quick testing)
- `--save-predictions`: Save prediction visualizations
- `--num-visualizations`: Number of samples to visualize (default: 10)

### Inference

Run inference on custom images:

```bash
python -m src.inference.cli --checkpoint best_combined.pth --input path/to/image.png --output output.png
```

## Project Structure

```
.
├── configs/              # Configuration files
│   ├── base_config.py   # Base configuration (Python)
│   └── base_config.yaml  # Base configuration (YAML)
├── data/                # Data directory (gitignored)
│   ├── raw/             # Raw datasets
│   ├── processed/       # Preprocessed data
│   └── metadata/        # Dataset metadata CSV files
├── src/                 # Source code
│   ├── data/           # Data loading and preprocessing
│   ├── models/         # Model architectures
│   ├── losses/         # Loss functions
│   ├── engine/         # Training engine
│   ├── inference/      # Inference utilities
│   └── utils/          # Utility functions
├── checkpoints/         # Training checkpoints (gitignored)
├── runs/               # TensorBoard logs (gitignored)
├── test_results/       # Test evaluation results (gitignored)
├── train.py           # Training entry point
├── test.py            # Evaluation entry point
└── README.md          # This file
```

## Output Files

### Training Outputs

- `checkpoints/<run_name>/checkpoints/`: Model checkpoints
  - `latest.pth`: Latest checkpoint
  - `best_combined.pth`: Best combined score checkpoint
  - `best_dg_miou.pth`: Best DeepGlobe mIoU checkpoint
  - `best_xbd_destroyed.pth`: Best xBD IoU (destroyed) checkpoint
- `checkpoints/<run_name>/plots/`: Training plots and metrics
- `checkpoints/<run_name>/logs/`: Training logs
- `runs/`: TensorBoard event files

### Test Outputs

- `test_results/test_results.json`: JSON results file
- `test_results/test_report.txt`: Human-readable report
- `test_results/plots/`: Evaluation plots (confusion matrices, metrics)
- `test_results/visualizations/`: Prediction visualizations (if enabled)

## GPU Requirements

The project automatically detects GPU memory and adjusts batch size:

- **20+ GB VRAM** (RTX 3090, A100, RTX 4090): Batch size 12
- **10+ GB VRAM** (RTX 3080, RTX 4070): Batch size 12
- **6+ GB VRAM** (RTX 3060, RTX 4060): Batch size 8
- **<6 GB VRAM**: Batch size 4

You can override batch size via configuration or command-line arguments.

## Troubleshooting

### Out of Memory Errors

If you encounter GPU out-of-memory errors:

1. Reduce batch size in `configs/base_config.yaml` or via command-line
2. Use a smaller encoder (ResNet50 instead of EfficientNet-B4)
3. Use U-Net decoder instead of FPN (more memory efficient)
4. Enable gradient checkpointing (if supported)

### Data Loading Issues

- Ensure metadata CSV files exist in `data/metadata/`
- Verify that paths in metadata files point to existing processed data
- Check that processed data follows the expected directory structure

### Training Instability

- Start with default configuration (ResNet50 + U-Net)
- Use `--smoke-test` to verify setup before full training
- Check that class weights are computed correctly
- Monitor TensorBoard logs for loss curves

## License

[Add your license information here]

## Citation

If you use this code in your research, please cite:

[Add citation information here]

## Acknowledgments

- DeepGlobe Challenge organizers for the land cover dataset
- xView2 Challenge organizers for the building damage dataset
- PyTorch team for the deep learning framework
