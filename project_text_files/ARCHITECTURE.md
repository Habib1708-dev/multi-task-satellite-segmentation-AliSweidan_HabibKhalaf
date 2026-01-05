# Architecture Documentation

## 1. Directory Structure
The project follows a modular object-oriented design to separate data pipelines, model logic, and execution scripts.

```
/multi-task-satellite-segmentation/
├── data/
│   ├── raw/                # Original DeepGlobe and xBD datasets (read-only)
│   ├── processed/          # Tiled, normalized, and augmented patches
│   └── metadata/           # CSVs for train/val/test splits and class weights
├── src/
│   ├── data/               # Data loading and preprocessing logic
│   │   ├── dataset.py      # Custom PyTorch Dataset classes
│   │   ├── transforms.py   # Augmentation pipelines (Albumentations)
│   │   ├── preprocessing/    # Preprocessing functions for DeepGlobe and xBD
│   │   ├── processing/        # Batch processing scripts with multiprocessing
│   │   ├── indexing/         # Dataset indexing and split logic
│   │   └── stats/            # Normalization statistics computation
│   ├── models/             # Architecture definitions
│   │   ├── encoder.py      # Shared ResNet-based backbone
│   │   ├── decoders.py     # Task-specific heads (Land Cover, Damage)
│   │   └── resunet.py      # Complete ResUnet assembly
│   ├── losses/             # Custom loss functions (Dice, Focal, MTL weight)
│   ├── utils/              # Helper functions (metrics, visualization)
│   └── engine/             # Core execution logic
│       ├── trainer.py      # The training loop logic (Alternating Batches)
│       └── evaluator.py    # Validation and metric calculation
├── configs/                # YAML files for hyperparameters and paths
├── experiments/            # Storage for saved models (.pth) and logs
├── notebooks/              # For exploratory data analysis (EDA)
└── main.py                 # Entry point for training and inference
```

## 2. Component Descriptions

### 2.1 Data Pipeline
**Preprocessing**: Converts raw xBD JSON annotations into raster masks and tiles large DeepGlobe images into manageable patches.

**Dataset Class**: Handles the simultaneous loading of land cover and damage assessment data to facilitate multi-task training.

### 2.2 Modeling Strategy
**Shared Encoder**: Extracts universal spatial features.

**Dual Decoders**: Branching paths for semantic segmentation (7 classes) and damage classification (4 levels).

**Hard Parameter Sharing**: Implementation of a single backbone to minimize computational overhead and improve generalization.

### 2.3 Training Logic
**Alternating Batch Optimization**: The trainer pulls one batch from the Land Cover set and one from the Damage set in sequence to balance gradient updates.

**Weighted Loss**: A combined loss function $L = w_1 L_{lc} + w_2 L_{dmg}$ with dynamic or static weighting.

### 2.4 Configuration Management
All hyperparameters (learning rate, batch size, loss weights, tile sizes) are stored in external .yaml files in the configs/ directory to ensure experiments are reproducible without modifying source code.

