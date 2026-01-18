# Multi-Task Satellite Segmentation Project Summary

## Project Overview

This project implements a **unified deep learning model** for multi-task satellite image segmentation, simultaneously addressing two critical remote sensing challenges:

1. **Land Cover Classification** (DeepGlobe dataset): Semantic segmentation of 7 land cover classes (Urban, Agriculture, Rangeland, Forest, Water, Barren, Unknown)
2. **Building Damage Assessment** (xBD dataset): Post-disaster building damage classification across 5 severity levels (Background, No Damage, Minor, Major, Destroyed)

The model employs **hard parameter sharing** with a configurable encoder (ResNet50 or EfficientNet-B4) and decoder (U-Net or FPN), enabling efficient multi-task learning that leverages common spatial features while maintaining task-specific specialization.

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

### Project Completion: **~98%**

**Core Functionality**: ✅ Complete
- End-to-end training pipeline operational
- All model components implemented and tested
- Advanced features (curriculum learning, smart sampling, advanced losses) fully integrated
- Pilot training runs successfully completed

**Advanced Enhancements**: ✅ Complete
- EfficientNet-B4 encoder option
- FPN decoder option
- Advanced loss functions (Unified Focal, TopK Dice, Lovasz-Softmax)
- Uncertainty-weighted multi-task learning
- Test-time augmentation (TTA)
- Automatic GPU detection and configuration

**Production Readiness**: ⏳ In Progress
- Main CLI script (`main.py`) pending implementation
- OHEM integration with bucket sampler (config ready, integration pending)

### Key Achievements
- ✅ **DeepGlobe v2 Split Created**: New 70/15/15 split from original training set (original valid/test had no masks)
- ✅ **22,857+ DeepGlobe patches** processed with train/valid/test splits (all with ground truth masks)
- ✅ **68,616+ xBD patches** processed across tier1, tier3, and hold splits
- ✅ **BucketBatchSampler** implemented for intelligent class-balanced sampling
- ✅ **Curriculum Learning** with two-stage training (warm-up + multi-task)
- ✅ **Advanced Loss Functions**: Dice, Focal, Unified Focal, TopK Dice, Lovasz-Softmax
- ✅ **Class Weighting**: Automatic DeepGlobe class weight computation from statistics
- ✅ **YAML Configuration**: Complete configuration management system
- ✅ **Automatic GPU Detection**: Runtime VRAM detection with auto-configured batch size and AMP
- ✅ **Configurable Architecture**: EfficientNet-B4 encoder and FPN decoder options
- ✅ **Test-Time Augmentation**: TTA predictor with flip/rotation support
- ✅ **Uncertainty-Weighted MTL**: Learnable task weights for automatic balancing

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
│   │   ├── encoder.py                # ResNet50 + EfficientNet-B4 encoders
│   │   ├── decoders.py               # U-Net + FPN decoders
│   │   ├── stems.py                  # Input adapters (3-ch → 64, 6-ch → 64)
│   │   └── model.py                  # MultiTaskSegmentationModel assembly
│   │
│   ├── losses/                       # Loss Functions
│   │   ├── losses.py                 # CE + Dice + Focal + Unified Focal + TopK Dice + UncertaintyMTL
│   │   └── lovasz.py                 # Lovasz-Softmax for direct IoU optimization
│   │
│   ├── engine/                       # Training Infrastructure
│   │   ├── trainer.py                # Multi-task training loop
│   │   │                              # - Curriculum learning (2-stage)
│   │   │                              # - Alternating batch optimization
│   │   │                              # - Stage-aware checkpointing
│   │   └── smoke_test.py             # End-to-end pipeline validation
│   │
│   ├── utils/                        # Utilities
│   │   ├── metrics.py                # IoU, mIoU, confusion matrix
│   │   ├── gpu_utils.py              # GPU detection & auto-configuration
│   │   ├── training_utils.py         # LR schedulers, early stopping, optimizers
│   │   └── tta.py                    # Test-time augmentation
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
│   ├── PROJECT_SUMMARY.md            # This file
│   ├── PREPROCESSING_SPECIFICATIONS.md
│   └── MODEL_ARCHITECTURE.md
│
├── pilot_train.py                    # Quick training verification script
├── pilot_train_enhanced.py           # Enhanced training with all features
├── example_training.py               # Training examples
└── main.py                           # Production CLI (pending)
```

---

## Architecture Highlights

### Model Design
- **Configurable Encoder**: ResNet50 (default) or EfficientNet-B4 (lighter, better accuracy/params ratio)
- **Configurable Decoder**: U-Net (default) or FPN (multi-scale feature fusion with lateral connections)
- **ImageNet Pretrained**: Encoder initialized with ImageNet weights
- **Dynamic Input Support**: Handles any input resolution (not limited to 512×512)
- **Stem Layers**: Adapts 3-channel (DeepGlobe) and 6-channel (xBD) inputs to 64-channel features

### Automatic GPU Configuration
- **Runtime VRAM Detection**: Automatically detects GPU memory at startup
- **Adaptive Batch Size**:
  - 20+ GB VRAM → batch_size=24 (RTX 3090, A100, RTX 4090)
  - 10+ GB VRAM → batch_size=16 (RTX 3080, RTX 4070)
  - 6+ GB VRAM → batch_size=8 (RTX 3060, RTX 4060)
  - <6 GB VRAM → batch_size=4 (fallback)
- **Automatic Mixed Precision**: AMP enabled by default on CUDA devices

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

### 3. Advanced Loss Functions (`src/losses/losses.py`, `src/losses/lovasz.py`)
- **Dice Loss**: Directly optimizes IoU metric
- **Focal Loss**: Focuses learning on hard examples (critical for rare classes)
- **Unified Focal Loss**: Asymmetric focusing for improved class imbalance handling
- **TopK Dice Loss**: Focuses on hardest K% of pixels
- **Lovasz-Softmax**: Direct IoU optimization for better boundary precision
- **Class Weighting**: Automatic weight computation from dataset statistics
- **Uncertainty-Weighted MTL**: Learnable task weights for automatic balancing (Kendall & Gal 2017)

### 4. Configurable Model Architecture (`src/models/`)
- **Encoder Options**:
  - `resnet50`: Classic encoder with ImageNet weights (default)
  - `efficientnet_b4`: Modern encoder with better accuracy/parameter ratio (requires timm)
- **Decoder Options**:
  - `unet`: U-Net style decoder with skip connections (default)
  - `fpn`: Feature Pyramid Network with lateral connections and multi-scale fusion

### 5. Test-Time Augmentation (`src/utils/tta.py`)
- **Multi-Augmentation Ensemble**: Horizontal flip, vertical flip, rotations (90°, 180°, 270°)
- **Prediction Averaging**: Mean or max fusion of augmented predictions
- **Inference-Only**: No training overhead, consistent +1-3% mIoU boost

### 6. Reproducibility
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
  - Train: ~16,000 patches (70%)
  - Valid: ~3,428 patches (15%)
  - Test: ~3,429 patches (15%)
- **Metadata Registry**: `data/metadata/deepglobe_v2_registry.csv` tracks all patches with split assignments
- **Storage**: `data/processed/deepglobe_v2/{train,valid,test}/{images,masks}/`
- **Original Dataset**: Still available in `data/processed/deepglobe/train/` (~27,550 patches) for reference

#### xBD Dataset
- **Total Patches**: 68,616 patches
  - **Tier3**: 58,259 patches → **Training**
  - **Hold**: 3,769 patches → **Validation** (monitoring during training)
  - **Tier1**: 6,588 patches → **Testing** (final evaluation only)
- **Metadata Registry**: `data/metadata/xbd_master_registry.csv`
- **Split Purpose**:
  - **Tier3 (Train)**: Primary training data, largest subset
  - **Hold (Validation)**: Used during training to monitor overfitting and select best checkpoints
  - **Tier1 (Test)**: Reserved for final model evaluation only - NOT used during training

### Class Distributions
- **DeepGlobe**: Agriculture dominant (57.74%), Water rare (3.32%)
- **xBD**: Severe imbalance - Destroyed buildings < 5% of pixels

---

## Implemented Enhancements

| Enhancement | Status | Description |
|-------------|--------|-------------|
| EfficientNet-B4 Encoder | ✅ Complete | Modern encoder with better accuracy/params ratio |
| FPN Decoder | ✅ Complete | Multi-scale feature fusion with lateral connections |
| Unified Focal Loss | ✅ Complete | Asymmetric focusing for class imbalance |
| TopK Dice Loss | ✅ Complete | Focus on hardest K% pixels |
| Lovasz-Softmax Loss | ✅ Complete | Direct IoU optimization |
| Uncertainty-Weighted MTL | ✅ Complete | Learnable task weights |
| Test-Time Augmentation | ✅ Complete | Flip/rotation ensemble inference |
| GPU Auto-Configuration | ✅ Integrated | Auto batch_size and AMP based on detected VRAM |
| OHEM Sampling | 🔄 Config Ready | Hard example mining (integration pending) |

---

## Configuration Options

### Model Configuration (base_config.yaml)
```yaml
# Encoder/Decoder Selection
encoder_type: "resnet50"       # Options: "resnet50", "efficientnet_b4"
decoder_type: "unet"           # Options: "unet", "fpn"
fpn_channels: 256              # FPN channel width

# GPU Auto-Configuration
gpu:
  auto_detect: true            # Auto-configure batch_size based on VRAM

# xBD Dataset Splits
xbd_train_tiers: ["tier3"]     # Training data
xbd_val_tiers: ["hold"]        # Validation (during training)
xbd_test_tiers: ["tier1"]      # Final evaluation only

# Advanced Losses
unified_focal:
  enabled: false
  alpha: 0.25
  gamma: 2.0
  delta: 0.6

topk_dice:
  enabled: false
  k: 0.3

lovasz:
  enabled: false
  weight: 0.5

uncertainty_weighting:
  enabled: false

# Test-Time Augmentation
tta:
  enabled: false
  augmentations: ["identity", "hflip", "vflip"]
  merge_mode: "mean"
```

### Usage Examples
```python
# Auto-detect GPU and configure training
from src.utils.gpu_utils import get_gpu_config
config = get_gpu_config()  # Returns {'batch_size': 16, 'amp_enabled': True, ...}

# Use EfficientNet-B4 encoder with FPN decoder
from src.models.model import MultiTaskSegmentationModel
model = MultiTaskSegmentationModel(
    encoder_type='efficientnet_b4',
    decoder_type='fpn'
)

# Test-time augmentation
from src.utils.tta import TTAPredictor
tta = TTAPredictor(model, augmentations=['identity', 'hflip', 'vflip'])
predictions = tta.predict('deepglobe', images)

# Uncertainty-weighted multi-task loss
from src.losses import UncertaintyWeightedMTL
mtl_loss = UncertaintyWeightedMTL(num_tasks=2)
combined_loss, weights_info = mtl_loss([dg_loss, xbd_loss])
```

---

## Next Steps

### Immediate (Production Readiness)
1. **Main CLI Script** (`main.py`): Command-line interface for training and inference
2. **OHEM Integration**: Connect OHEM config to bucket sampler
3. **Resume Training**: Checkpoint loading and resumption support

### Optional Future Enhancements
- Distributed training (DDP)
- Model optimization (quantization, ONNX export)
- Transformer encoders (Swin, SegFormer)
- Boundary-aware loss with auxiliary head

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
- Automatic GPU detection optimizes batch size for available VRAM
- Mixed precision (AMP) reduces memory usage by ~50%

---

## Documentation

- **ARCHITECTURE.md**: System design and component descriptions
- **PROJECT_SUMMARY.md**: This file - project overview and status
- **PREPROCESSING_SPECIFICATIONS.md**: Data preprocessing requirements
- **MODEL_ARCHITECTURE.md**: Model design details

---

*Last Updated: January 2026*
*Project Status: 98% Complete - All core features and enhancements implemented*
