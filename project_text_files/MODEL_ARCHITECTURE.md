# Multi-Task Segmentation Model (DeepGlobe Land Cover + xBD Damage) — Deterministic Architecture & Training Plan

This document defines the single multi-task segmentation model that learns from two datasets with different inputs and label spaces:

- DeepGlobe land cover: input 3-channel RGB, output 7 classes (0..6), with ignore_index=6 (Unknown/Void)
- xBD building damage: input 6-channel (pre RGB + post RGB), output 5 classes (0..4)

The model uses:
- Two task-specific stems (input adapters)
- One shared encoder (ResNet50)
- Two task-specific U-Net decoders + heads (one per task)

---

## 1) Data Sources & Splits (metadata-driven)

Single source of truth is metadata CSVs only (no folder scanning):
- DeepGlobe: data/metadata/master_registry.csv
  - uses column `split` in {train, valid, test}
- xBD: data/metadata/xbd_master_registry.csv
  - uses column `tier` in {tier1, tier3, hold}

Split definition used in training:
- DeepGlobe:
  - train = split == "train"
  - val   = split == "valid"
  - test  = split == "test"
- xBD:
  - train = tier == "tier3"
  - val   = tier == "hold"
  - test  = not used (xBD has no dedicated test split in this plan)

xBD tier1 is excluded entirely.

---

## 2) Normalization (computed from train splits only)

Normalization statistics are loaded from:
- data/metadata/normalization_stats.json

These statistics were computed from:
- DeepGlobe train tiles (3 channels)
- xBD tier3 tiles (6 channels)

DeepGlobe (RGB):
- mean: [0.4080886, 0.3789035, 0.2812553]
- std:  [0.1470957, 0.1147420, 0.1049465]

xBD (6-ch, pre+post):
- mean: [0.3482405, 0.3528559, 0.2668018, 0.3392102, 0.3440990, 0.2609190]
- std:  [0.1845983, 0.1475668, 0.1368302, 0.1719202, 0.1415707, 0.1300348]

Normalization is applied in Albumentations using Normalize(mean, std, max_pixel_value=255.0).

---

## 3) Transforms / Augmentations (task-safe and deterministic)

Training augmentations (mask-safe, no interpolation artifacts):
- HorizontalFlip(p=0.5)
- VerticalFlip(p=0.5)
- RandomRotate90(p=0.5)

DeepGlobe (image-only photometric):
- RandomBrightnessContrast(brightness_limit=0.10, contrast_limit=0.10, p=0.20)
- GaussNoise(var_limit=(0.0, 10.0), p=0.10)

xBD (image-only photometric):
- RandomBrightnessContrast(brightness_limit=0.07, contrast_limit=0.07, p=0.15)

xBD pairing guarantee:
- xBD input is a single 6-channel tensor, so geometric transforms are automatically applied identically to pre and post channels.

Validation transforms:
- Normalize + ToTensorV2 only (no augmentations)

---

## 4) xBD Sampling Strategy (imbalance handled before loss)

xBD training uses WeightedRandomSampler driven by per-tile pixel_distribution from metadata.

Weights:
- If major or destroyed pixels exist (class 3 or 4) → weight = 6.0
- Else if any damage pixels exist (class 2/3/4) → weight = 3.0
- Else → weight = 1.0

Training tiers used by the sampler:
- train_tiers = ["tier3"] only

Extreme background filtering:
- Disabled (filter_extreme_bg = False)

---

## 5) Metrics & Evaluation Targets

All metrics are computed via a confusion-matrix accumulator.

Definition: IoU for a class = intersection / union over pixels for that class.

DeepGlobe metrics (7 classes, ignore_index=6):
- per-class IoU (for all 7 classes, but class 6 is excluded from averages)
- mIoU = mean IoU over classes {0..5} only
- Dice macro = mean Dice over classes {0..5} only
- pixel accuracy (computed after ignoring class 6 pixels)

xBD metrics (5 classes, no ignore index):
- per-class IoU and per-class Dice
- macro IoU = mean IoU over classes {0..4}
- macro Dice = mean Dice over classes {0..4}
- explicit reporting:
  - IoU_major and Dice_major (class 3)
  - IoU_destroyed and Dice_destroyed (class 4)

---

## 6) Smoke Test (data pipeline sanity)

Script: src/data/smoke_test_dataloading.py

It must PASS all checks:
- loads N samples from each dataset using metadata splits
- applies training transforms
- verifies shapes/dtypes:
  - DeepGlobe: image [3,512,512], mask [512,512]
  - xBD:       image [6,512,512], mask [512,512]
- verifies class ranges:
  - DeepGlobe mask values in [0..6]
  - xBD mask values in [0..4]

---

## 7) Model Architecture (single multi-task network)

High-level flow:

DeepGlobe RGB (3ch) ──> Stem A ──┐
                                 ├──> Shared ResNet50 Encoder ──┬──> U-Net Decoder A + Head A ──> 7-class logits
xBD pre+post (6ch) ──> Stem B ──┘                               └──> U-Net Decoder B + Head B ──> 5-class logits

Meaning:
- Stem A maps 3 channels into the encoder feature space.
- Stem B maps 6 channels into the encoder feature space.
- ResNet50 is the shared feature extractor used by both tasks.
- Each task has its own U-Net decoder and classification head to output the correct number of classes.

### 7.1 Stems (input adapters)

Stem A (DeepGlobe):
- Conv2d(3, 64, kernel_size=3, padding=1) + BatchNorm + ReLU

Stem B (xBD):
- Conv2d(6, 64, kernel_size=3, padding=1) + BatchNorm + ReLU

Both produce a 64-channel feature map for the shared encoder input.

### 7.2 Shared Encoder

Encoder = ResNet50 backbone producing multi-scale features suitable for U-Net skip connections.

### 7.3 Task-specific Decoders (U-Net)

Decoder A (DeepGlobe) and Decoder B (xBD) are both U-Net style:
- upsampling path with skip connections from the corresponding ResNet50 stages
- final 1×1 conv classification head:
  - Head A outputs 7 channels (logits)
  - Head B outputs 5 channels (logits)

---

## 8) Training Plan (deterministic)

### 8.1 Dataloaders
- DeepGlobe train loader uses standard random shuffle.
- xBD train loader uses WeightedRandomSampler (tier3 only).
- Validation loaders use sequential sampling.

### 8.2 Multi-task schedule
Training alternates batches strictly 1:1:
- Step even: DeepGlobe batch → forward(task="deepglobe") → lossA → backprop
- Step odd:  xBD batch       → forward(task="xbd")      → lossB → backprop

### 8.3 Loss functions
DeepGlobe loss:
- CrossEntropyLoss(ignore_index=6)

xBD loss:
- CrossEntropyLoss (no ignore index)

### 8.4 Optimizer
- AdamW
- lr = 3e-4
- weight_decay = 1e-4

### 8.5 Checkpointing rule
Save 3 checkpoints:
1) best DeepGlobe validation mIoU
2) best xBD validation IoU_destroyed
3) best combined score:
   score = 0.5 * DeepGlobe_mIoU + 0.5 * xBD_macro_IoU

---

## 9) Output Contract (what the model returns)

The model forward signature is:
- forward(task: str, x: Tensor) -> logits

Returned logits:
- task="deepglobe": logits shape [B, 7, 512, 512]
- task="xbd":       logits shape [B, 5, 512, 512]
