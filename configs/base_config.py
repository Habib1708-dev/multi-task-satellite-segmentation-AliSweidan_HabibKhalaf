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
    
    # Loss Function Types (to be implemented)
    "loss_type_lc": "dice_focal",   # Combined Dice + Focal loss for land cover
    "loss_type_dmg": "dice_focal",  # Combined Dice + Focal loss for damage
    
    # Focal Loss Parameters
    "focal_alpha": 0.25,
    "focal_gamma": 2.0,
    
    # Dice Loss Parameters
    "dice_smooth": 1.0,
    
    # ============================================================================
    # MODEL CONFIGURATION (Placeholder - to be expanded)
    # ============================================================================
    
    # Encoder Backbone
    "encoder_backbone": "resnet50",  # Options: "resnet50", "resnet101"
    
    # Decoder Configuration
    "decoder_type": "unet",  # Options: "unet", "fpn", "deeplabv3"
    
    # ============================================================================
    # DATA PATHS (Placeholder - to be expanded)
    # ============================================================================
    
    "data_root": "data/processed",
    "deepglobe_train_path": "data/processed/deepglobe/train",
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
    # CURRICULUM TRAINING CONFIGURATION
    # ============================================================================
    
    # Two-stage curriculum training:
    # Stage A (warm-up): DeepGlobe-only training for N epochs
    # Stage B: Multi-task alternating DG/xBD training
    "use_curriculum": True,              # Enable curriculum training
    "warmup_epochs": 2,                 # Number of warm-up epochs (Stage A)
    "warmup_steps_per_epoch": None,     # Optional override for DG-only epoch length (None = full epoch)
    "validate_xbd_during_warmup": False, # Run xBD validation during warm-up (default: False)
    "save_combined_during_warmup": False # Save combined checkpoint during warm-up (default: False)
}

