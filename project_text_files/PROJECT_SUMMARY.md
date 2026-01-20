# Multi-Task Satellite Segmentation Project Summary

## Table of Contents
1. [Project Overview](#project-overview)
2. [Current State](#current-state)
3. [Project Structure & File Descriptions](#project-structure--file-descriptions)
4. [Key Concepts Explained](#key-concepts-explained)
5. [File Relationships & Data Flow](#file-relationships--data-flow)
6. [Configuration System](#configuration-system)
7. [Usage Examples](#usage-examples)
8. [Data Statistics](#data-statistics)
9. [Technical Notes](#technical-notes)

---

## Project Overview

This project implements a **unified deep learning model** for multi-task satellite image segmentation, simultaneously addressing two critical remote sensing challenges:

1. **Land Cover Classification** (DeepGlobe dataset): Semantic segmentation of 7 land cover classes (Urban, Agriculture, Rangeland, Forest, Water, Barren, Unknown)
2. **Building Damage Assessment** (xBD dataset): Post-disaster building damage classification across 5 severity levels (Background, No Damage, Minor, Major, Destroyed)

The model employs **hard parameter sharing** with a configurable encoder (ResNet50 or EfficientNet-B4) and decoder (U-Net or FPN), enabling efficient multi-task learning that leverages common spatial features while maintaining task-specific specialization.

---

## Current State

### Project Completion: **100%**

**Core Functionality**: ✅ Complete
- End-to-end training pipeline operational
- All model components implemented and tested
- Advanced features (curriculum learning, smart sampling, advanced losses) fully integrated
- Production CLI (`main.py`) fully implemented with checkpoint resume support

**Advanced Enhancements**: ✅ Complete
- EfficientNet-B4 encoder option (alternative to ResNet50)
- FPN decoder option (alternative to U-Net)
- Advanced loss functions (Unified Focal, TopK Dice, Lovasz-Softmax)
- Uncertainty-weighted multi-task learning
- Test-time augmentation (TTA)
- Automatic GPU detection and configuration
- TensorBoard logging with automatic plot generation
- OHEM (Online Hard Example Mining) integration

**Production Readiness**: ✅ Complete
- Main CLI script (`main.py`) fully implemented
- Checkpoint loading and resumption support
- Comprehensive logging and visualization
- Plot verification system
- Early stopping with configurable patience
- Learning rate scheduling with warmup

### Key Achievements

- ✅ **DeepGlobe v2 Split Created**: New 70/15/15 split from original training set (original valid/test had no masks)
  - **Training**: 16,000 patches (70%) → used for model training
  - **Validation**: 3,428 patches (15%) → used for monitoring during training
  - **Testing**: 3,429 patches (15%) → reserved for final evaluation only
  - **Total**: 22,857 patches with ground truth masks for all splits

- ✅ **xBD Dataset Processing**: 99,316 patches processed across tier-based splits
  - **Training**: Tier3 split with 57,321 patches → primary training data
  - **Validation**: Hold split with 8,397 patches → used for monitoring during training
  - **Testing**: Test split with 8,397 patches → reserved for final evaluation only (NOT used during training)
  - **Note**: Tier1 (25,191 patches) is excluded from training/validation/testing splits

- ✅ **BucketBatchSampler** implemented for intelligent class-balanced sampling
- ✅ **Curriculum Learning** with two-stage training (warm-up + multi-task)
- ✅ **Advanced Loss Functions**: Dice, Focal, Unified Focal, TopK Dice, Lovasz-Softmax
- ✅ **Class Weighting**: Automatic DeepGlobe class weight computation from statistics
- ✅ **YAML Configuration**: Complete configuration management system
- ✅ **Automatic GPU Detection**: Runtime VRAM detection with auto-configured batch size and AMP
- ✅ **Configurable Architecture**: EfficientNet-B4 encoder and FPN decoder options
- ✅ **Test-Time Augmentation**: TTA predictor with flip/rotation support
- ✅ **Uncertainty-Weighted MTL**: Learnable task weights for automatic balancing
- ✅ **TensorBoard Integration**: Comprehensive logging with automatic plot generation
- ✅ **OHEM Integration**: Online Hard Example Mining for improved hard case learning
- ✅ **Checkpoint System**: Three best checkpoints saved (DG mIoU, xBD IoU_destroyed, combined score)

---

## Project Structure & File Descriptions

### Root Level Files

**`main.py`** - Production CLI entry point
- **Purpose**: Command-line interface for training with production defaults
- **Key Functions**:
  - `parse_args()`: CLI argument parsing with smoke test convenience flag
  - `load_config()`: YAML/JSON config loading with deep merge
  - `load_checkpoint()`: Resume training from saved checkpoint
  - `setup_checkpoint_dir()`: Creates timestamped checkpoint directories
  - `verify_plots()`: Validates generated plots against TensorBoard logs
  - `main()`: Orchestrates training setup and execution
- **Usage**: `python main.py [--epochs 100] [--smoke-test] [--resume checkpoint.pth]`
- **Status**: ✅ Fully implemented and production-ready

**`pilot_train.py`** - Quick training verification script
- **Purpose**: Minimal script for smoke testing the training pipeline
- **Status**: ✅ Active (used for quick validation)

**`pilot_train_enhanced.py`** - Enhanced training with all features
- **Purpose**: Training script with all advanced features enabled
- **Status**: ✅ Active (demonstrates full feature set)

**`example_training.py`** - Training examples
- **Purpose**: Example scripts showing different training configurations
- **Status**: ✅ Active (documentation/examples)

### Core Source Code (`src/`)

#### Data Pipeline (`src/data/`)

**`dataset.py`** - PyTorch Dataset classes
- **Classes**:
  - `DeepGlobeDataset`: Loads DeepGlobe patches (3-channel RGB → 7-class masks)
  - `XBDDataset`: Loads xBD patches (6-channel pre+post → 5-class damage masks)
- **Key Methods**:
  - `__getitem__()`: Returns (image, mask, index) tuple
  - Handles normalization, augmentation, and dtype conversion (uint8 → float32)
- **Status**: ✅ Actively used in all training

**`dataloaders.py`** - DataLoader creation
- **Key Functions**:
  - `create_dataloaders()`: Factory function creating train/val DataLoaders for both tasks
  - `worker_init_fn()`: Deterministic worker initialization for reproducibility
  - `collate_with_indices()`: Custom collate function preserving sample indices (for OHEM)
- **Features**: Integrates BucketBatchSampler and OHEMBatchSampler
- **Status**: ✅ Actively used

**`sampling/bucket_sampler.py`** - Smart batch sampling
- **Class**: `BucketBatchSampler`
- **Purpose**: Ensures balanced batches for xBD (10% empty, 60% building, 30% damage)
- **Key Features**:
  - 3-bucket system (empty/building/damage)
  - Destroyed boost: 50% of damage samples from destroyed tiles
  - Largest remainder method for fair allocation
- **Status**: ✅ Actively used for xBD training

**`sampling/ohem_sampler.py`** - Online Hard Example Mining
- **Class**: `OHEMBatchSampler`
- **Purpose**: Samples harder examples based on loss history
- **How It Works**:
  - Tracks loss history per sample
  - Sampling probability: `P(i) ∝ (loss_i + eps)^temperature`
  - Higher temperature = stronger preference for hard examples
  - Warmup period with uniform sampling before OHEM activates
- **Status**: ✅ Implemented, config-ready (enabled via config)

**`transforms/transforms.py`** - Data augmentation
- **Purpose**: Albumentations pipelines for task-specific augmentation
- **Status**: ✅ Actively used

**`preprocessing/`** - Data preprocessing scripts
- **Files**: `preprocess_deepglobe.py`, `preprocess_xbd.py`
- **Purpose**: Convert raw datasets to processed patches
- **Status**: ✅ Used during data preparation (one-time)

**`processing/`** - Batch processing utilities
- **Files**: `process_xbd_dataset.py`, `process_xbd_test_split.py`
- **Purpose**: Multiprocessing batch processing for large datasets
  - `process_xbd_dataset.py`: Processes tier3, hold, and tier1 (default tiers)
  - `process_xbd_test_split.py`: Processes test tier separately and appends to metadata
- **Status**: ✅ Used during data preparation

**`indexing/splits.py`** - Dataset split management
- **Functions**: `get_deepglobe_split()`, `get_xbd_split()`
- **Purpose**: Load train/val/test splits from metadata CSVs
- **xBD Split Mapping**:
  - `'train'` → `'tier3'` (57,321 patches)
  - `'val'` → `'hold'` (8,397 patches)
  - `'test'` → `'test'` (8,397 patches)
  - Note: tier1 is excluded from all splits
- **Status**: ✅ Actively used

#### Model Architecture (`src/models/`)

**`model.py`** - Main multi-task model
- **Class**: `MultiTaskSegmentationModel`
- **Architecture**:
  - Task-specific stems: `StemA` (3ch→64ch) for DeepGlobe, `StemB` (6ch→64ch) for xBD
  - Shared encoder: ResNet50 or EfficientNet-B4
  - Shared decoder: U-Net or FPN
  - Task-specific heads: `HeadA` (64ch→7ch), `HeadB` (64ch→5ch)
- **Key Method**: `forward(task, x)` - Routes input through appropriate stem/head
- **Status**: ✅ Actively used (core model)

**`encoder.py`** - Encoder implementations
- **Classes**: `EncoderResNet50`, `EncoderEfficientNetB4`
- **Function**: `create_encoder()` - Factory function
- **Features**: ImageNet pretrained weights, returns multi-scale features
- **Status**: ✅ Actively used

**`decoders.py`** - Decoder implementations
- **Classes**: `UNetResNet50Decoder`, `FPNDecoder`
- **Function**: `create_decoder()` - Factory function
- **Features**: Skip connections (U-Net) or lateral connections (FPN)
- **Status**: ✅ Actively used

**`stems.py`** - Input adapters
- **Classes**: `StemA` (DeepGlobe), `StemB` (xBD)
- **Purpose**: Adapt different input channel counts to encoder input
- **Status**: ✅ Actively used

#### Loss Functions (`src/losses/`)

**`losses.py`** - Core loss implementations
- **Classes**:
  - `SoftDiceLoss`: Multi-class Dice loss (directly optimizes IoU)
  - `FocalLoss`: Handles class imbalance by focusing on hard examples
  - `DeepGlobeLoss`: Combined CE + Dice (+ optional Focal) for DeepGlobe
  - `XBDLoss`: Combined CE + Dice + Focal for xBD
  - `UnifiedFocalLoss`: Asymmetric focusing for improved imbalance handling
  - `TopKDiceLoss`: Focuses on hardest K% of pixels
  - `UncertaintyWeightedMTL`: Learnable task weights (Kendall & Gal 2017)
  - `AdvancedLoss`: Composite loss combining UnifiedFocal + TopKDice + Lovász
- **Functions**:
  - `compute_dg_class_weights()`: Automatic class weight computation
  - `create_loss_function()`: Factory function for config-based loss creation
- **Status**: ✅ All actively used (configurable via YAML)

**`lovasz.py`** - Lovász-Softmax loss
- **Class**: `LovaszSoftmaxLoss`
- **Purpose**: Direct IoU optimization via Lovász extension
- **Key Functions**: `lovasz_grad()`, `lovasz_softmax_flat()`
- **Status**: ✅ Used in advanced loss mode

#### Training Engine (`src/engine/`)

**`trainer.py`** - Multi-task training loop
- **Key Functions**:
  - `train_one_epoch_dg_only()`: DeepGlobe-only warm-up stage
  - `train_one_epoch()`: Multi-task alternating batch training
  - `validate()`: Validation for both tasks
  - `train_multi_task()`: Main training orchestrator
- **Class**: `CheckpointManager` - Manages 3 best checkpoints:
  - `best_dg_miou.pth`: Best DeepGlobe mIoU
  - `best_xbd_destroyed.pth`: Best xBD IoU_destroyed
  - `best_combined.pth`: Best combined score (0.5×DG_mIoU + 0.5×xBD_macro_IoU)
- **Features**:
  - Curriculum learning (2-stage: warm-up + multi-task)
  - Alternating batch optimization (1:1 ratio)
  - Uncertainty-weighted MTL integration
  - OHEM loss feedback
  - BatchNorm freezing for small batches
  - AMP support
  - Early stopping integration
- **Status**: ✅ Actively used (core training logic)

**`smoke_test.py`** - End-to-end pipeline validation
- **Purpose**: Quick validation that all components work together
- **Status**: ✅ Used for testing

#### Utilities (`src/utils/`)

**`logger.py`** - TensorBoard/W&B logging
- **Class**: `TrainingLogger`
- **Features**: Unified interface for TensorBoard and optional WandB
- **Methods**: `log_scalar()`, `log_val_metrics()`, `log_learning_rate()`, etc.
- **Status**: ✅ Actively used (TensorBoard enabled by default)

**`plotting.py`** - Training visualization
- **Functions**:
  - `generate_training_plots()`: Creates comprehensive plots from TensorBoard logs
  - `extract_tensorboard_scalars()`: Reads TensorBoard event files
- **Plots Generated**:
  - `loss_curves.png`: Train/val losses for both tasks
  - `metrics_curves.png`: mIoU, IoU_destroyed, combined score over epochs
  - `learning_rate.png`: LR schedule visualization
  - `mtl_weights.png`: Uncertainty MTL task weights (if enabled)
  - `combined_score.png`: Combined score evolution
  - `final_scores.png`: Bar chart of best scores
- **Status**: ✅ Actively used (automatic plot generation after training)

**`metrics.py`** - Evaluation metrics
- **Class**: `MetricAccumulator`
- **Metrics**: IoU, mIoU, confusion matrix, pixel accuracy
- **Status**: ✅ Actively used in validation

**`gpu_utils.py`** - GPU auto-configuration
- **Functions**:
  - `get_gpu_config()`: Auto-detects VRAM and configures batch size/AMP
  - `get_gpu_info()`: Detailed GPU information
  - `print_gpu_summary()`: Human-readable GPU summary
- **Memory Tiers**: 
  - High (20+ GB): batch_size=24, AMP enabled
  - Medium (10+ GB): batch_size=16, AMP enabled
  - Low (6+ GB): batch_size=8, AMP enabled
  - Minimal (<6 GB): batch_size=4, AMP enabled
- **Status**: ✅ Actively used (automatic configuration)

**`training_utils.py`** - Training utilities
- **Functions**:
  - `create_optimizer()`: AdamW optimizer factory (supports AdamW, Adam, SGD)
  - `create_scheduler()`: LR scheduler factory
    - `CosineAnnealingLR`: Cosine decay schedule
    - `ReduceLROnPlateau`: Reduce LR on plateau
    - `WarmupScheduler`: Linear warmup + optional after-scheduler
  - `create_early_stopping()`: Early stopping callback factory
- **Early Stopping**: Monitors combined score, stops if no improvement for N epochs
- **Status**: ✅ Actively used

**`tta.py`** - Test-Time Augmentation
- **Class**: `TTAPredictor`
- **Purpose**: Inference-time augmentation ensemble (flip/rotation)
- **Features**: Mean/max fusion, inverse transforms for predictions
- **Status**: ✅ Implemented (optional, inference-only)

#### Analysis (`src/analysis/`)

**`deepglobe_exploration.py`**, **`xbd_exploration.py`** - Data exploration scripts
- **Purpose**: EDA and dataset statistics
- **Status**: ✅ Used during development (not in training pipeline)

**`visualization_utils.py`** - Visualization helpers
- **Purpose**: Plotting utilities for data analysis
- **Status**: ✅ Used during development

### Configuration (`configs/`)

**`base_config.yaml`** - Human-readable configuration
- **Sections**: Data, model, training, losses, logging, GPU, etc.
- **Purpose**: Centralized hyperparameter management
- **Status**: ✅ Actively used (loaded by `main.py`)

**`base_config.py`** - Python configuration
- **Purpose**: Programmatic config access (alternative to YAML)
- **Status**: ✅ Available (YAML preferred)

**`CONTRACTS.md`** - Task contracts and specifications
- **Purpose**: Documents input/output contracts for tasks
- **Status**: ✅ Documentation

---

## Key Concepts Explained

### 1. Uncertainty-Weighted Multi-Task Learning (Uncertainty MTL)

**Concept**: Automatically learns task-specific weights based on task uncertainty (Kendall & Gal 2017).

**How It Works**:
- Learns log variance parameters `log_var_i` for each task
- Precision = `1/sigma² = exp(-log_var)`
- Weighted loss: `L_total = Σ_i [exp(-log_var_i) * L_i + 0.5 * log_var_i]`
- Higher uncertainty (larger `log_var`) → lower weight
- Regularization term (`0.5 * log_var`) prevents weights from collapsing

**Implementation**: `UncertaintyWeightedMTL` class in `src/losses/losses.py`
- **Status**: ✅ Implemented and configurable (disabled by default, enable via config)

**Usage**: Automatically balances DeepGlobe and xBD losses during training without manual tuning.

### 2. Advanced Loss Functions

#### Dice Loss (`SoftDiceLoss`)
- **Purpose**: Directly optimizes IoU metric (complement to CrossEntropy)
- **Formula**: `Dice = 2*intersection / (pred_sum + target_sum)`, Loss = `1 - Dice`
- **Benefits**: Better for class imbalance, focuses on overlap rather than pixel accuracy
- **Status**: ✅ Actively used (default: CE + 0.5*Dice)

#### Focal Loss (`FocalLoss`)
- **Purpose**: Handles severe class imbalance by down-weighting easy examples
- **Formula**: `FL = alpha * (1 - pt)^gamma * CE`
  - `pt` = probability of true class
  - `gamma` = focusing parameter (higher = more focus on hard examples)
- **Benefits**: Critical for rare classes (e.g., "Destroyed" buildings <5% of pixels)
- **Status**: ✅ Actively used for xBD (default: CE + 0.5*Dice + 0.5*Focal)

#### Unified Focal Loss (`UnifiedFocalLoss`)
- **Purpose**: Asymmetric focusing for improved class imbalance handling
- **Key Innovation**: Different focusing for positive/negative samples via `delta` parameter
- **Formula**: 
  - Positive: `-alpha * (1-p)^gamma * log(p)`
  - Negative: `-(1-alpha) * p^(gamma*delta) * log(1-p)`
- **Status**: ✅ Implemented (used in "advanced" loss mode)

#### TopK Dice Loss (`TopKDiceLoss`)
- **Purpose**: Focuses learning on hardest K% of pixels (lowest confidence)
- **How It Works**: Computes Dice only on top-K hardest pixels per sample
- **Benefits**: Better boundary learning, ignores easy background pixels
- **Status**: ✅ Implemented (used in "advanced" loss mode, K=0.3 default)

#### Lovász-Softmax Loss (`LovaszSoftmaxLoss`)
- **Purpose**: Direct IoU optimization via Lovász extension (submodular function optimization)
- **Key Innovation**: Makes IoU differentiable through Lovász extension
- **How It Works**:
  1. Sort pixels by error (descending)
  2. Compute Lovász gradient: `grad[i] = 1 - IoU(sorted_pixels[:i])`
  3. Loss = dot product of errors and gradients
- **Benefits**: Direct metric optimization, better boundary precision
- **Status**: ✅ Implemented (used in "advanced" loss mode)

**Advanced Loss Mode**: Combines UnifiedFocal + TopKDice + Lovász for state-of-the-art performance.

### 3. TensorBoard Integration

**Purpose**: Comprehensive training monitoring and visualization.

**Implementation** (`src/utils/logger.py`):
- `TrainingLogger` class wraps TensorBoard `SummaryWriter`
- Logs scalars (losses, metrics, LR), histograms, images, text
- Automatic log directory management

**What Gets Logged**:
- **Training**: `train/deepglobe/loss`, `train/xbd/loss`, `train/mtl/dg_weight`, `train/mtl/xbd_weight`
- **Validation**: `val/deepglobe/mIoU`, `val/xbd/iou_destroyed`, `val/xbd/iou_macro`, `val/combined_score`
- **Training Config**: Learning rate schedule, gradient norms

**Plot Generation** (`src/utils/plotting.py`):
- **Automatic**: After training completes, `generate_training_plots()` extracts TensorBoard data
- **Plots Created**:
  1. `loss_curves.png`: Train/val losses for both tasks
  2. `metrics_curves.png`: mIoU, IoU_destroyed, combined score over epochs
  3. `learning_rate.png`: LR schedule visualization
  4. `mtl_weights.png`: Uncertainty MTL task weights (if enabled)
  5. `combined_score.png`: Combined score evolution
  6. `final_scores.png`: Bar chart of best scores
- **Verification**: `verify_plots()` validates plot accuracy against TensorBoard logs

**Usage**: 
```bash
# View logs during training
tensorboard --logdir=runs/

# Plots automatically generated in checkpoint_dir/plots/
```

**Status**: ✅ Fully integrated and actively used

### 4. Curriculum Learning

**Concept**: Progressive training strategy (warm-up → multi-task).

**Implementation** (`src/engine/trainer.py`):
- **Stage A (Warm-up)**: DeepGlobe-only training (2 epochs default)
  - Purpose: Learn basic land cover features before introducing damage assessment
  - Function: `train_one_epoch_dg_only()`
- **Stage B (Multi-task)**: Alternating batches (DeepGlobe ↔ xBD)
  - Purpose: Transfer learned features to damage assessment
  - Function: `train_one_epoch()` with 1:1 alternating

**Benefits**: 
- Prevents xBD task from dominating early training
- Allows encoder to learn general spatial features first
- Improves convergence and final performance

**Status**: ✅ Actively used (enabled by default, configurable)

### 5. Smart Sampling (BucketBatchSampler)

**Problem**: Severe class imbalance in xBD (Destroyed <5% of pixels).

**Solution**: 3-bucket system ensuring balanced batches.

**Buckets**:
1. **Empty**: No buildings (10% of batch)
2. **Building**: Buildings but no damage (60% of batch)
3. **Damage**: Any damage present (30% of batch)
   - Within damage bucket: 50% from destroyed tiles (destroyed boost)

**Implementation**: `BucketBatchSampler` in `src/data/sampling/bucket_sampler.py`
- Uses largest remainder method for fair allocation
- Shuffles buckets independently for diversity

**Status**: ✅ Actively used for xBD training

### 6. Online Hard Example Mining (OHEM)

**Concept**: Focuses training on hard examples (samples with high loss) to improve model performance on difficult cases.

**Implementation** (`src/data/sampling/ohem_sampler.py`):
- **Sampling Probability**: `P(i) ∝ (loss_i + eps)^temperature`
  - `loss_i`: Most recent loss for sample i
  - `temperature`: Controls hardness preference (higher = more focus on hard examples)
  - `eps`: Small constant to avoid zero probability
- **Warmup Period**: Uniform sampling for initial batches before OHEM activates
- **Loss Tracking**: Maintains loss history per sample, updates after each batch

**Benefits**: 
- Improves learning on difficult cases
- Better generalization to challenging scenarios
- Particularly useful for rare classes (e.g., destroyed buildings)

**Status**: ✅ Implemented (configurable, enabled via config)

### 7. Test-Time Augmentation (TTA)

**Concept**: Inference-time ensemble via multiple augmented predictions.

**Implementation** (`src/utils/tta.py`):
- **Augmentations**: Identity, horizontal flip, vertical flip, rotations (90°, 180°, 270°)
- **Process**:
  1. Apply forward augmentation to input
  2. Run model inference
  3. Apply inverse augmentation to prediction
  4. Average predictions (mean or max fusion)
- **Benefits**: +1-3% mIoU improvement, no training overhead

**Status**: ✅ Implemented (optional, inference-only)

### 8. Automatic GPU Configuration

**Purpose**: Optimize batch size and AMP based on available VRAM.

**Implementation** (`src/utils/gpu_utils.py`):
- **Detection**: Runtime VRAM query via `torch.cuda.get_device_properties()`
- **Tiers**:
  - High (20+ GB): batch_size=24, AMP enabled
  - Medium (10+ GB): batch_size=16, AMP enabled
  - Low (6+ GB): batch_size=8, AMP enabled
  - Minimal (<6 GB): batch_size=4, AMP enabled
- **AMP**: Automatic Mixed Precision (FP16) reduces memory by ~50%

**Status**: ✅ Actively used (automatic on startup)

### 9. Checkpoint System

**Purpose**: Save best models based on different metrics for flexible evaluation.

**Implementation** (`src/engine/trainer.py`):
- **CheckpointManager** saves 3 separate checkpoints:
  1. `best_dg_miou.pth`: Best DeepGlobe mIoU (land cover performance)
  2. `best_xbd_destroyed.pth`: Best xBD IoU_destroyed (rare class performance)
  3. `best_combined.pth`: Best combined score (0.5×DG_mIoU + 0.5×xBD_macro_IoU)
- **Checkpoint Contents**: Model state, optimizer state, epoch, best scores, validation metrics
- **Resume Support**: Full training state can be restored for continued training

**Status**: ✅ Actively used (automatic checkpoint saving)

---

## File Relationships & Data Flow

### Training Pipeline Flow

1. **Entry Point** (`main.py`)
   - Parses CLI args → loads config → creates model/dataloaders
   - Calls `train_multi_task()` from `trainer.py`

2. **Data Loading** (`dataloaders.py` → `dataset.py`)
   - `create_dataloaders()` creates DataLoaders with `BucketBatchSampler` (xBD) or standard sampler (DeepGlobe)
   - Datasets (`DeepGlobeDataset`, `XBDDataset`) load patches, apply transforms, normalize

3. **Model Forward** (`model.py` → `encoder.py` → `decoders.py`)
   - `MultiTaskSegmentationModel.forward(task, x)` routes through:
     - Task-specific stem (`stems.py`)
     - Shared encoder (ResNet50/EfficientNet)
     - Shared decoder (U-Net/FPN)
     - Task-specific head

4. **Loss Computation** (`losses.py`)
   - `create_loss_function()` creates loss from config
   - If uncertainty MTL enabled: `UncertaintyWeightedMTL` wraps task losses
   - Losses: `DeepGlobeLoss` (CE+Dice) or `XBDLoss` (CE+Dice+Focal)

5. **Training Loop** (`trainer.py`)
   - **Warm-up**: `train_one_epoch_dg_only()` (DeepGlobe only)
   - **Multi-task**: `train_one_epoch()` (alternating batches)
   - **Validation**: `validate()` computes metrics via `MetricAccumulator` (`metrics.py`)
   - **Checkpointing**: `CheckpointManager` saves best models
   - **Early Stopping**: Monitors combined score, stops if no improvement

6. **Logging** (`logger.py` → TensorBoard)
   - `TrainingLogger` logs scalars/metrics to TensorBoard
   - After training: `plotting.py` generates plots from TensorBoard logs

### Key Dependencies

- **Model** ← **Losses**: Loss functions compute gradients for model parameters
- **Trainer** ← **Model + Losses + DataLoaders**: Training loop orchestrates forward/backward
- **DataLoaders** ← **Datasets + Samplers**: DataLoaders wrap datasets with sampling strategy
- **Logger** ← **Trainer**: Trainer calls logger methods to record metrics
- **Plotting** ← **Logger**: Plotting reads TensorBoard logs generated by logger

---

## Configuration System

### YAML Configuration (`configs/base_config.yaml`)

**Key Sections**:
- **Model**: `encoder_type`, `decoder_type`, `fpn_channels`
- **Training**: `batch_size_lc`, `batch_size_dmg`, `lr`, `weight_decay`
- **Losses**: `loss_type_lc`, `loss_type_dmg`, `use_advanced_losses`
- **Advanced Losses**: `unified_focal`, `topk_dice`, `lovasz` parameters
- **Uncertainty MTL**: `uncertainty_weighting.enabled`
- **OHEM**: `ohem.enabled`, `ohem.temperature`, `ohem.warmup_batches`
- **Early Stopping**: `early_stopping.enabled`, `early_stopping.patience`, `early_stopping.metric`
- **LR Scheduler**: `lr_scheduler.type`, `lr_scheduler.warmup_epochs`
- **GPU**: `gpu.auto_detect` (enables automatic configuration)
- **Logging**: `logging.use_tensorboard`, `logging.log_dir`

**Loading**: `main.py` loads YAML via `load_config()`, supports custom config override via `--config`

---

## Usage Examples

### Production Training
```bash
# Full training run (100 epochs, all features enabled)
python main.py --epochs 100

# Smoke test (2 epochs, limited steps)
python main.py --smoke-test

# Resume from checkpoint
python main.py --resume checkpoints/production_run_20260119_222125/checkpoints/best_combined.pth

# Custom architecture
python main.py --encoder efficientnet_b4 --decoder fpn

# Disable features
python main.py --no-uncertainty-mtl --no-ohem --no-early-stopping

# Custom epochs and warmup
python main.py --epochs 50 --warmup-epochs 3
```

### Test-Time Augmentation
```python
from src.utils.tta import TTAPredictor
from src.models.model import MultiTaskSegmentationModel

model = MultiTaskSegmentationModel(...)
model.load_state_dict(torch.load('checkpoint.pth'))
tta = TTAPredictor(model, augmentations=['identity', 'hflip', 'vflip', 'rot90'])
predictions = tta.predict('deepglobe', images)
```

### Loading Checkpoints
```python
import torch
from src.models.model import MultiTaskSegmentationModel

# Load model
model = MultiTaskSegmentationModel(encoder_type='resnet50', decoder_type='unet')
checkpoint = torch.load('checkpoints/best_combined.pth')
model.load_state_dict(checkpoint['model_state_dict'])

# Access best scores
best_scores = checkpoint['best_scores']
print(f"Best DG mIoU: {best_scores['dg_mIoU']:.4f}")
print(f"Best xBD IoU_destroyed: {best_scores['xbd_iou_destroyed']:.4f}")
```

---

## Data Statistics

### Processed Datasets

#### DeepGlobe Dataset
- **Total Patches**: 22,857 patches (DeepGlobe v2 split)
  - Train: ~16,000 patches (70%)
  - Valid: ~3,428 patches (15%)
  - Test: ~3,429 patches (15%)
- **Original Dataset**: ~27,550 patches (train only, masks available)
- **Storage**: `data/processed/deepglobe_v2/{train,valid,test}/{images,masks}/`
- **Metadata**: `data/metadata/deepglobe_v2_registry.csv`

#### xBD Dataset
- **Total Patches**: 99,316 patches processed
  - **Tier3**: 57,321 patches → **Training** (used in training pipeline)
  - **Hold**: 8,397 patches → **Validation** (used for monitoring during training)
  - **Test**: 8,397 patches → **Testing** (reserved for final evaluation only, NOT used during training)
  - **Tier1**: 25,191 patches → **Excluded** (not used in training/validation/testing splits)
- **Storage**: `data/processed/xbd/{tier3,hold,test}/`
- **Metadata**: `data/metadata/xbd_master_registry.csv`
- **Split Mapping** (`src/data/indexing/splits.py`):
  - `'train'` → `'tier3'`
  - `'val'` → `'hold'`
  - `'test'` → `'test'`

### Class Distributions
- **DeepGlobe**: Agriculture dominant (57.74%), Water rare (3.32%)
- **xBD**: Severe imbalance - Destroyed buildings < 5% of pixels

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

### Reproducibility
- Deterministic training with seed support
- Generator-based random sampling
- Worker initialization for multi-process data loading
- Fixed random seeds for validation splits

### Training Features
- **Curriculum Learning**: Two-stage training (warm-up + multi-task)
- **Alternating Batches**: 1:1 ratio between DeepGlobe and xBD batches
- **Gradient Clipping**: Prevents gradient explosion (configurable max_norm)
- **Learning Rate Scheduling**: Cosine annealing or reduce-on-plateau with optional warmup
- **Early Stopping**: Monitors combined score, stops if no improvement for N epochs
- **Checkpoint Management**: Saves 3 best checkpoints based on different metrics

---

## Documentation

- **ARCHITECTURE.md**: System design and component descriptions
- **PROJECT_SUMMARY.md**: This file - project overview and status
- **PREPROCESSING_SPECIFICATIONS.md**: Data preprocessing requirements
- **MODEL_ARCHITECTURE.md**: Model design details

---

*Last Updated: January 2026*
*Project Status: 100% Complete - All core features and enhancements implemented and production-ready*
