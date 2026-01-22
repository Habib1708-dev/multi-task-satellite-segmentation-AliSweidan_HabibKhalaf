# configs/base_config.py
"""
Base Configuration for Multi-Task Satellite Segmentation
Python dict version of the config - locks task and input contracts.

This config defines the minimal required parameters for the multi-task model.
"""

BASE_CONFIG = {
    # ============================================================================
    # DATA CONFIGURATION
    # ============================================================================
    
    # Tile/Patch Configuration
    "tile_size": 512,
    
    # Input Channel Configuration
    # xBD: 6-channel (pre-disaster RGB + post-disaster RGB concatenated)
    # DeepGlobe: 3-channel (RGB)
    "xbd_in_channels": 6,
    "deepglobe_in_channels": 3,
    
    # xBD Input Mode (locked: concatenate mode for 6-channel input)
    "xbd_input_mode": "concatenate",  # Options: "concatenate" (6-channel) or "siamese" (separate streams)
    
    # ============================================================================
    # TASK CONFIGURATION
    # ============================================================================
    
    # Number of Classes per Task
    "num_classes_lc": 7,      # Land Cover: Urban, Agriculture, Range, Forest, Water, Barren, Unknown
    "num_classes_dmg": 5,      # Damage: Background, No Damage, Minor, Major, Destroyed
    
    # Task Names
    "task_land_cover": "land_cover",
    "task_damage": "damage",
    
    # ============================================================================
    # TRAINING CONFIGURATION
    # ============================================================================
    
    # Batch Sizes per Task
    "batch_size_lc": 16,      # Batch size for land cover (DeepGlobe) task
    "batch_size_dmg": 16,     # Batch size for damage (xBD) task
    
    # Task Mixing Strategy
    # Options:
    #   - "alternate": Alternate between tasks each batch
    #   - "ratio": Mix batches according to mixing_ratio
    #   - "sequential": Train on one task for N batches, then switch
    "task_mixing_strategy": "alternate",  # Recommended: alternate for balanced learning
    
    # Task Mixing Ratio (only used if task_mixing_strategy == "ratio")
    # Ratio of land_cover batches to damage batches
    # Example: 1.0 means equal batches, 2.0 means 2x more land_cover batches
    "task_mixing_ratio": 1.0,
    
    # Sequential Training (only used if task_mixing_strategy == "sequential")
    # Number of batches to train on each task before switching
    "batches_per_task": 10,
    
    # ============================================================================
    # LOSS CONFIGURATION
    # ============================================================================

    # Multi-Task Loss Weights
    # Combined loss: L_total = w_lc * L_lc + w_dmg * L_dmg
    "w_lc": 1.0,    # Weight for land cover loss
    "w_dmg": 1.0,   # Weight for damage loss

    # Loss Function Types
    # Options: "ce_dice" (default), "ce_dice_focal", "advanced"
    # - "ce_dice": CE + Dice loss (basic, stable)
    # - "ce_dice_focal": CE + Dice + Focal loss (good for imbalanced data)
    # - "advanced": Uses UnifiedFocal + TopKDice + Lovász (experimental)
    "loss_type_lc": "ce_dice",      # DeepGlobe loss type
    "loss_type_dmg": "ce_dice_focal",  # xBD loss type (Focal helps with rare Destroyed class)

    # Advanced Losses Flag (convenience flag to enable advanced losses for both datasets)
    # PRODUCTION DEFAULT: Enabled for optimal performance with UnifiedFocal + TopKDice + Lovász
    "use_advanced_losses": True,  # Set True to use UnifiedFocal + TopKDice + Lovász for both tasks

    # Focal Loss Parameters
    "focal_alpha": 0.25,
    "focal_gamma": 2.0,

    # Dice Loss Parameters
    "dice_smooth": 1.0,
    "dice_weight": 0.5,             # Weight for Dice loss component

    # ============================================================================
    # ADVANCED LOSS CONFIGURATION (Phase 2 Enhancements)
    # ============================================================================

    # Advanced Losses (used when loss_type_* = "advanced")
    "advanced_losses": {
        # UnifiedFocalLoss parameters
        "use_unified_focal": True,
        "unified_focal_alpha": 0.25,
        "unified_focal_gamma": 2.0,
        "unified_focal_delta": 0.6,     # Asymmetry parameter (>0.5 = precision focus)
        "unified_focal_weight": 0.5,    # Weight in combined loss

        # TopKDiceLoss parameters
        "use_topk_dice": True,
        "topk_k": 0.25,                 # Top 25% hardest pixels (more conservative)
        "topk_dice_weight": 0.5,        # Weight in combined loss

        # LovászSoftmaxLoss parameters
        "use_lovasz": True,
        "lovasz_classes": "present",    # "all" or "present"
        "lovasz_weight": 0.3,           # Weight in combined loss
    },

    # ============================================================================
    # UNCERTAINTY-WEIGHTED MULTI-TASK LEARNING
    # ============================================================================

    # When enabled, task weights are learned automatically using
    # homoscedastic uncertainty (Kendall & Gal, 2017)
    # RECOMMENDED: Enabled by default for production training due to dataset imbalance
    # (DeepGlobe: ~14K samples, xBD: ~57K samples - 4x difference)
    "uncertainty_mtl": {
        "enabled": True,                # Enable uncertainty-weighted MTL (recommended for production)
        "num_tasks": 2,                 # Number of tasks (DeepGlobe + xBD)
        "init_log_var": 0.0,           # Initial log variance (0.0 = equal weights)
    },
    
    # ============================================================================
    # MODEL CONFIGURATION (Placeholder - to be expanded)
    # ============================================================================
    
    # Encoder Configuration
    # PRODUCTION DEFAULT: ResNet50 for better memory efficiency and speed on 8GB+ GPUs
    # EfficientNet-B4 + FPN requires ~50-60% more memory and can cause slowdowns on 8GB GPUs
    "encoder_type": "resnet50",  # Options: "resnet50", "efficientnet_b4"
    
    # Decoder Configuration
    # PRODUCTION DEFAULT: U-Net for better memory efficiency and proven stability
    # FPN offers better multi-scale features but requires more memory
    "decoder_type": "unet",  # Options: "unet", "fpn", "deeplabv3"
    "fpn_channels": 256,  # FPN decoder channels (only used if decoder_type="fpn")
    
    # ============================================================================
    # DATA PATHS (Placeholder - to be expanded)
    # ============================================================================
    
    "data_root": "data/processed",
    "deepglobe_train_path": "data/processed/deepglobe_v2/train",  # Updated to use v2 splits
    "xbd_train_path": "data/processed/xbd/tier3",  # Using tier3 for training
    "xbd_val_path": "data/processed/xbd/hold",     # Using hold for validation
    
    "metadata_path": "data/metadata",
    "deepglobe_metadata": "data/metadata/deepglobe_v2_registry.csv",  # Updated to use v2 splits
    "xbd_metadata": "data/metadata/xbd_master_registry.csv",
    "normalization_stats_path": "data/metadata/normalization_stats.json",
    
    # Dataset Split Configuration
    # DeepGlobe: Uses existing split column (train, valid, test) - do not reshuffle
    "deepglobe_splits": ["train", "valid", "test"],
    
    # xBD: train = tier3 only, validation = hold, tier1 excluded from training
    "xbd_train_tiers": ["tier3"],
    "xbd_val_tiers": ["hold"],
    
    # ============================================================================
    # DEEPGLOBE CLASS WEIGHTING CONFIGURATION
    # ============================================================================
    
    # DeepGlobe class percentages (from dataset statistics)
    # Format: {class_id: percentage}
    # Classes: 0=Urban, 1=Agriculture, 2=Rangeland, 3=Forest, 4=Water, 5=Barren, 6=Unknown/Ignore
    "dg_class_percentages": {
        0: 10.8,   # Urban
        1: 57.74,  # Agriculture (dominant)
        2: 8.48,   # Rangeland
        3: 11.16,  # Forest
        4: 3.32,   # Water (rare)
        5: 8.45,   # Barren
        6: 0.05    # Unknown/Ignore (will be set to weight 0.0)
    },
    
    # Class weighting for DeepGlobe CrossEntropyLoss
    "dg_use_class_weights": True,      # Enable class-weighted CE loss
    "dg_weight_scheme": "log_inv",      # Options: "log_inv" or "inv_norm"
    "dg_weight_k": 1.02,                # Parameter for log_inv scheme

    # ============================================================================
    # xBD CLASS WEIGHTING CONFIGURATION
    # ============================================================================

    # xBD class percentages (from dataset statistics)
    # Classes: 0=Background, 1=No Damage, 2=Minor, 3=Major, 4=Destroyed
    "xbd_class_percentages": {
        0: 96.69,  # Background
        1: 2.53,   # No Damage
        2: 0.29,   # Minor Damage
        3: 0.30,   # Major Damage
        4: 0.19    # Destroyed
    },

    # Class weighting for xBD CrossEntropyLoss
    "xbd_use_class_weights": True,
    "xbd_weight_scheme": "log_inv",     # Options: "log_inv" or "inv_norm"
    "xbd_weight_k": 1.02,               # Parameter for log_inv scheme
    "xbd_weight_clip": 5.0,             # Max class weight cap
    "xbd_use_focal_alpha": False,       # Optional: use class weights as focal alpha
    "xbd_label_smoothing": 0.1,         # Keep label smoothing for stability
    
    # ============================================================================
    # CURRICULUM TRAINING CONFIGURATION
    # ============================================================================

    # Two-stage curriculum training:
    # Stage A (warm-up): DeepGlobe-only training for N epochs
    # Stage B: Multi-task alternating DG/xBD training
    "use_curriculum": True,              # Enable curriculum training
    "warmup_epochs": 2,                 # Number of warm-up epochs (Stage A)
    "warmup_steps_per_epoch": None,     # Optional override for DG-only epoch length (None = full epoch)
    "validate_xbd_during_warmup": False, # Run xBD validation during warm-up (default: False)
    "save_combined_during_warmup": False, # Save combined checkpoint during warm-up (default: False)

    # ============================================================================
    # OHEM (Online Hard Example Mining) CONFIGURATION
    # ============================================================================

    "ohem": {
        "enabled": True,               # PRODUCTION DEFAULT: Enable OHEM batch sampling for hard example mining
        "temperature": 1.0,            # Hardness preference (higher = more focus on hard examples)
        "warmup_batches": 100,         # Uniform sampling before OHEM kicks in
        "eps": 0.1,                    # Small constant to avoid zero probability
    },

    # ============================================================================
    # DENSITY-AWARE RARE CLASS SAMPLING
    # ============================================================================

    "rare_sampling": {
        "enabled": True,
        "enable_dg": True,
        "enable_xbd": True,
        "override_xbd_bucket": True,        # Use rare sampling instead of bucket sampler

        # Rare class ids for density-aware sampling
        "rare_class_ids_dg": [2, 4, 5],     # Rangeland, Water, Barren are rare in DeepGlobe
        "rare_class_ids_xbd": [2, 3, 4],    # Minor/Major/Destroyed are rare in xBD

        # Density buckets (rare pixel % in tile)
        "density_buckets": [
            {"name": "background", "min_pct": 0.0, "max_pct": 0.0, "weight": 1.0},
            {"name": "very_low", "min_pct": 0.0, "max_pct": 0.1, "weight": 1.5},
            {"name": "low", "min_pct": 0.1, "max_pct": 1.0, "weight": 2.5},
            {"name": "medium", "min_pct": 1.0, "max_pct": 5.0, "weight": 4.0},
            {"name": "high", "min_pct": 5.0, "max_pct": None, "weight": 6.0},
        ],

        # Safety caps and normalization
        "min_weight": 1.0,
        "max_weight": 6.0,
        "normalize_weights": True,

        # Blend weights for sampling mixture (rare + OHEM + random)
        "blend_weights": {
            "rare": 0.5,
            "ohem": 0.3,
            "random": 0.2
        },

        # OHEM is fine-tuning: skip OHEM during warmup
        "disable_ohem_during_warmup": True
    },

    # ============================================================================
    # TRAINING EPOCHS CONFIGURATION
    # ============================================================================

    # Total training epochs
    # Recommended: 100+ epochs for full training with cosine scheduler
    # The cosine scheduler T_max should match num_epochs for full decay
    "num_epochs": 100,                 # Total training epochs (increased from 5 for full training)

    # ============================================================================
    # OPTIMIZER CONFIGURATION
    # ============================================================================

    "optimizer": {
        "type": "adamw",            # Options: "adamw", "adam", "sgd"
        "lr": 5e-5,                # Learning rate (reduced from 3e-4 for stability with advanced losses)
        "weight_decay": 1e-4,      # Weight decay
        "adamw_betas": [0.9, 0.999],  # Adam/AdamW beta parameters
        "adamw_eps": 1e-8,         # Adam/AdamW epsilon
        "sgd_momentum": 0.9,       # SGD momentum (only used if type="sgd")
        "sgd_nesterov": True       # SGD Nesterov momentum (only used if type="sgd")
    },

    # ============================================================================
    # LEARNING RATE SCHEDULER CONFIGURATION
    # ============================================================================

    "lr_scheduler": {
        "enabled": True,           # Enable learning rate scheduling
        "type": "cosine",          # Options: "cosine", "plateau", "step", "exponential", null

        # Cosine Annealing parameters (type="cosine")
        "cosine_T_max": 100,       # Maximum number of epochs for cosine annealing
        "cosine_eta_min": 1e-6,    # Minimum learning rate

        # Warmup parameters (applies to all scheduler types)
        "warmup_epochs": 2,        # Number of warmup epochs (linear warmup from warmup_start_lr to lr) - Reduced for 10 epoch training
        "warmup_start_lr": 1e-6,   # Starting learning rate for warmup

        # ReduceLROnPlateau parameters (type="plateau")
        "plateau_patience": 5,     # Number of epochs with no improvement before reducing LR
        "plateau_factor": 0.5,     # Factor by which to reduce LR (new_lr = lr * factor)
        "plateau_metric": "combined_score",  # Metric to monitor: "combined_score", "dg_miou", "xbd_destroyed"

        # StepLR parameters (type="step")
        "step_size": 10,           # Period of learning rate decay
        "step_gamma": 0.1,         # Multiplicative factor of learning rate decay

        # ExponentialLR parameters (type="exponential")
        "exp_gamma": 0.95          # Multiplicative factor of learning rate decay per epoch
    },

    # ============================================================================
    # GRADIENT MANAGEMENT
    # ============================================================================

    "training": {
        "max_grad_norm": 1.0,      # Maximum gradient norm for clipping (None to disable)
        "gradient_accumulation_steps": 1  # Number of steps to accumulate gradients (1 = disabled)
    },

    # ============================================================================
    # MIXED PRECISION TRAINING
    # ============================================================================

    "amp": {
        "enabled": True            # Enable Automatic Mixed Precision (FP16) training
        # Critical for <8GB VRAM: reduces memory usage by ~50% and speeds up training by 20-30%
    },

    # ============================================================================
    # EARLY STOPPING CONFIGURATION
    # ============================================================================

    "early_stopping": {
        "enabled": True,           # Enable early stopping
        "patience": 15,            # Number of epochs with no improvement before stopping
        "metric": "combined_score",  # Metric to monitor: "combined_score", "dg_miou", "xbd_destroyed"
        "min_delta": 0.0001        # Minimum change in monitored metric to qualify as improvement
    },

    # ============================================================================
    # LOGGING CONFIGURATION
    # ============================================================================

    "logging": {
        "use_tensorboard": True,   # Enable TensorBoard logging
        "use_wandb": False,        # Enable Weights & Biases logging (requires wandb account)
        "log_dir": "runs/",        # Directory for logs (relative to project root)
        "log_images_every_n_epochs": 5,  # Log sample predictions every N epochs (0 to disable)
        "log_gradients": False,    # Log gradient histograms (can slow down training)
        "log_per_class_metrics": True  # Log per-class IoU/Dice for validation
    }
}

