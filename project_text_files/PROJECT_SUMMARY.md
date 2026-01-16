# Multi-Task Satellite Segmentation Project Summary

## Project Overview

This project implements a **unified deep learning model** for multi-task satellite image segmentation, simultaneously addressing two critical remote sensing challenges:

1. **Land Cover Classification** (DeepGlobe dataset): Semantic segmentation of 7 land cover classes (Urban, Agriculture, Rangeland, Forest, Water, Barren, Unknown)
2. **Building Damage Assessment** (xBD dataset): Post-disaster building damage classification across 5 severity levels (Background, No Damage, Minor, Major, Destroyed)

The model employs **hard parameter sharing** with a shared ResNet50 encoder and task-specific U-Net decoders, enabling efficient multi-task learning that leverages common spatial features while maintaining task-specific specialization.

---

## Objectives

### Primary Goal
Build a production-ready multi-task segmentation model that can:
- Process satellite imagery for both land cover mapping and disaster response
- Share learned representations between related tasks for improved generalization
- Handle severe class imbalance (especially rare "Destroyed" buildings in xBD)
- Scale efficiently with optimized data pipelines and training strategies

### Key Technical Challenges Addressed
- **Class Imbalance**: Smart bucket-based sampling for xBD (10% empty, 60% building, 30% damage with destroyed boost)
- **Multi-Task Learning**: Alternating batch optimization with curriculum learning (warm-up stage + multi-task stage)
- **Data Heterogeneity**: Unified preprocessing pipeline for two distinct datasets with different formats
- **Rare Class Learning**: Combined loss functions (CE + Dice + Focal) with class weighting

---

## Current State

### Project Completion: **~95%**

**Core Functionality**: ✅ Complete
- End-to-end training pipeline operational
- All model components implemented and tested
- Advanced features (curriculum learning, smart sampling, advanced losses) fully integrated
- Pilot training runs successfully completed

**Production Readiness**: ⏳ In Progress
- Main CLI script (`main.py`) pending implementation
- Optional enhancements available (LR scheduling, mixed precision, distributed training)

### Key Achievements
- ✅ **DeepGlobe v2 Split Created**: New 70/15/15 split from original training set (original valid/test had no masks)
- ✅ **22,857+ DeepGlobe patches** processed with train/valid/test splits (all with ground truth masks)
- ✅ **68,616+ xBD patches** processed across tier1, tier3, and hold splits
- ✅ **BucketBatchSampler** implemented for intelligent class-balanced sampling
- ✅ **Curriculum Learning** with two-stage training (warm-up + multi-task)
- ✅ **Advanced Loss Functions**: Dice Loss and Focal Loss for both tasks
- ✅ **Class Weighting**: Automatic DeepGlobe class weight computation from statistics
- ✅ **YAML Configuration**: Complete configuration management system

---

## Project Structure

```
multi-task-satellite-segmentation/
│
├── 📁 data/                          # Data Management
│   ├── raw/                          # Original datasets (read-only)
│   │   ├── DeepGlobe Dataset/        # 2448×2448 RGB images + masks (train only has masks)
│   │   └── xBD Dataset/              # 1024×1024 pre/post disaster pairs + JSON annotations
│   ├── processed/                    # Preprocessed 512×512 patches
│   │   ├── deepglobe/                # Original train split (~27,550 patches, masks available)
│   │   ├── deepglobe_v2/             # New 70/15/15 split with masks for all splits
│   │   │                              # Created from original train set to enable validation/testing
│   │   └── xbd/                      # Tier-based splits (~68,616 patches)
│   └── metadata/                     # Dataset registries and normalization stats
│       ├── master_registry.csv       # Original DeepGlobe registry
│       ├── deepglobe_v2_registry.csv  # v2 split registry (train/valid/test with masks)
│       ├── xbd_master_registry.csv
│       └── normalization_stats.json
│
├── 📁 src/                           # Core Implementation
│   ├── data/                         # Data Pipeline
│   │   ├── preprocessing/            # RGB→class conversion, polygon rasterization
│   │   ├── processing/               # Multiprocessing batch processing
│   │   ├── indexing/                 # Dataset split management
│   │   ├── sampling/                 # Smart sampling strategies
│   │   │   ├── bucket_sampler.py    # BucketBatchSampler (3-bucket system)
│   │   │   └── sampling.py          # Utility functions
│   │   ├── transforms/               # Albumentations augmentation pipelines
│   │   ├── stats/                    # Normalization statistics computation
│   │   ├── dataset.py                # PyTorch Dataset classes
│   │   └── dataloaders.py            # DataLoader creation with smart sampling
│   │
│   ├── models/                       # Model Architecture
│   │   ├── encoder.py                # ResNet50 backbone (shared)
│   │   ├── decoders.py               # U-Net decoders (task-specific)
│   │   ├── stems.py                  # Input adapters (3-ch → 64, 6-ch → 64)
│   │   └── model.py                  # MultiTaskSegmentationModel assembly
│   │
│   ├── losses/                       # Loss Functions
│   │   └── losses.py                 # CE + Dice + Focal (configurable per task)
│   │
│   ├── engine/                       # Training Infrastructure
│   │   ├── trainer.py                # Multi-task training loop
│   │   │                              # - Curriculum learning (2-stage)
│   │   │                              # - Alternating batch optimization
│   │   │                              # - Stage-aware checkpointing
│   │   └── smoke_test.py             # End-to-end pipeline validation
│   │
│   ├── utils/                        # Utilities
│   │   └── metrics.py                # IoU, mIoU, confusion matrix
│   │
│   └── analysis/                     # Data Analysis
│       ├── deepglobe_exploration.py
│       ├── xbd_exploration.py
│       └── visualization_utils.py
│
├── 📁 configs/                       # Configuration Management
│   ├── base_config.yaml              # YAML configuration (human-readable)
│   ├── base_config.py                # Python configuration (programmatic)
│   └── CONTRACTS.md                  # Task contracts and specifications
│
├── 📁 checkpoints/                   # Model Checkpoints
│   └── pilot_run/                    # Best checkpoints (DG mIoU, xBD IoU_destroyed, combined)
│
├── 📁 reports/                       # Analysis Outputs
│   ├── figures/                      # Visualization plots
│   └── json_results/                 # Metric summaries
│
├── 📁 tests/                         # Test Suite
│   ├── deepglobe_preprocessing/
│   └── xbd_preprocessing/
│
├── 📁 project_text_files/            # Documentation
│   ├── ARCHITECTURE.md               # System architecture
│   ├── CURRENTPROJECTSTATUS.md       # Detailed status (this file)
│   ├── PREPROCESSING_SPECIFICATIONS.md
│   └── MODEL_ARCHITECTURE.md
│
├── pilot_train.py                    # Quick training verification script
├── example_training.py                # Training examples
└── main.py                           # Production CLI (pending)
```

---

## Architecture Highlights

### Model Design
- **Shared Encoder**: ResNet50 (ImageNet pretrained) extracts universal spatial features
- **Task-Specific Decoders**: U-Net style decoders with skip connections
- **Dynamic Input Support**: Handles any input resolution (not limited to 512×512)
- **Stem Layers**: Adapts 3-channel (DeepGlobe) and 6-channel (xBD) inputs to 64-channel features

### Training Strategy
- **Curriculum Learning**: Two-stage approach
  - Stage A: DeepGlobe-only warm-up (2 epochs default)
  - Stage B: Multi-task alternating batches
- **Smart Sampling**: BucketBatchSampler ensures balanced batches
  - Fixed ratios: 10% empty, 60% building, 30% damage
  - Destroyed boost: 50% of damage samples from destroyed tiles
- **Loss Functions**:
  - DeepGlobe: CE + 0.5×Dice (with class weighting)
  - xBD: CE + 0.5×Dice + 0.5×Focal (for rare destroyed class)

### Data Pipeline
- **Preprocessing**: Efficient LUT-based RGB→class conversion, polygon rasterization
- **Dataset Splitting**: DeepGlobe v2 split created from original training set (70/15/15) since original valid/test had no masks
- **Tiling**: Sliding window (DeepGlobe) and fixed grid (xBD) → 512×512 patches
- **Augmentation**: Task-specific Albumentations pipelines
- **Normalization**: Dataset-specific Z-score normalization
- **Metadata Management**: Comprehensive CSV registries tracking splits, pixel distributions, and file paths

---

## Key Features

### 1. Smart Sampling (`src/data/sampling/bucket_sampler.py`)
Addresses severe class imbalance in xBD dataset through intelligent bucket-based batch construction:
- Categorizes tiles into 3 buckets: empty, building, damage
- Enforces fixed batch composition ratios
- Oversamples rare "destroyed" class within damage bucket

### 2. Curriculum Learning (`src/engine/trainer.py`)
Progressive training strategy:
- Warm-up stage: Learn basic land cover features
- Multi-task stage: Transfer knowledge to damage assessment

### 3. Advanced Loss Functions (`src/losses/losses.py`)
- **Dice Loss**: Directly optimizes IoU metric
- **Focal Loss**: Focuses learning on hard examples (critical for rare classes)
- **Class Weighting**: Automatic weight computation from dataset statistics

### 4. Reproducibility
- Deterministic training with seed support
- Generator-based random sampling
- Worker initialization for multi-process data loading

---

## Data Statistics

### Processed Datasets

#### DeepGlobe Dataset
**Original Dataset Limitation**: The original DeepGlobe dataset only provided ground truth masks for the training split. The validation and test splits contained images but no corresponding masks, making them unsuitable for supervised learning and evaluation.

**Solution - DeepGlobe v2 Split**: A new split was created from the original labeled training set to enable proper validation and testing:
- **Split Strategy**: 70/15/15 (train/valid/test) at the **image_id level** to prevent data leakage
- **Total Patches**: 22,857 patches
  - Train: ~6,722 patches
  - Valid: ~3,000 patches  
  - Test: ~3,025 patches
- **Metadata Registry**: `data/metadata/deepglobe_v2_registry.csv` tracks all patches with split assignments
- **Storage**: `data/processed/deepglobe_v2/{train,valid,test}/{images,masks}/`
- **Original Dataset**: Still available in `data/processed/deepglobe/train/` (~27,550 patches) for reference

#### xBD Dataset
- **Total Patches**: 68,616 patches
  - Tier1: 6,588 patches (validation quality)
  - Tier3: 58,259 patches (training)
  - Hold: 3,769 patches (final validation)
- **Metadata Registry**: `data/metadata/xbd_master_registry.csv`

### Class Distributions
- **DeepGlobe**: Agriculture dominant (57.74%), Water rare (3.32%)
- **xBD**: Severe imbalance - Destroyed buildings < 5% of pixels

---

## Next Steps

### Immediate (Production Readiness)
1. **Main CLI Script** (`main.py`): Command-line interface for training and inference
2. **Resume Training**: Checkpoint loading and resumption support

### Optional Enhancements
- Learning rate scheduling (CosineAnnealing, ReduceLROnPlateau)
- Mixed precision training (FP16)
- Distributed training (DDP)
- Model optimization (quantization, ONNX export)

---

## Technical Notes

### Design Principles
- **Modularity**: Clear separation of concerns (data, models, training, utils)
- **Reproducibility**: Deterministic training with comprehensive seed management
- **Scalability**: Multiprocessing support for data preprocessing
- **Flexibility**: Configurable via YAML, supports dynamic input sizes

### Performance Optimizations
- BatchNorm freezing for small batch sizes
- Efficient LUT-based mask conversion
- Memory-efficient patch storage (uint8 → float32 at runtime)
- Smart sampling reduces training time on imbalanced data

---

## Documentation

- **ARCHITECTURE.md**: System design and component descriptions
- **CURRENTPROJECTSTATUS.md**: Detailed implementation status
- **PREPROCESSING_SPECIFICATIONS.md**: Data preprocessing requirements
- **MODEL_ARCHITECTURE.md**: Model design details

---

*Last Updated: January 2025*
*Project Status: 95% Complete - Core functionality operational, production CLI pending*
