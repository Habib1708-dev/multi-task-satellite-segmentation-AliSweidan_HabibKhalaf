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
    "tile_size": 512,
    "xbd_in_channels": 6,
    "deepglobe_in_channels": 3,
    "xbd_input_mode": "concatenate",

    # ============================================================================
    # TASK CONFIGURATION
    # ============================================================================
    "num_classes_lc": 7,
    "num_classes_dmg": 5,
    "task_land_cover": "land_cover",
    "task_damage": "damage",

    # ============================================================================
    # TRAINING CONFIGURATION
    # ============================================================================
    "batch_size_lc": 16,
    "batch_size_dmg": 16,
    "task_mixing_strategy": "alternate",
    "task_mixing_ratio": 1.0,
    "batches_per_task": 10,

    # ============================================================================
    # LOSS CONFIGURATION
    # ============================================================================
    "w_lc": 1.0,
    "w_dmg": 1.0,
    "loss_type_lc": "ce_dice",
    "loss_type_dmg": "ce_dice_focal",
    "use_advanced_losses": False,
    "focal_alpha": 0.25,
    "focal_gamma": 2.0,
    "dice_smooth": 1.0,
    "dice_weight": 0.5,
    "warmup_loss_type_lc": "ce_dice",
    "warmup_loss_type_dmg": "ce_dice",
    "stage_b_loss_type_lc": "ce_dice_lovasz",
    "stage_b_loss_type_dmg": "ce_dice_lovasz",
    "advanced_losses": {
        "use_ce": True,
        "ce_weight": 0.5,
        "ce_label_smoothing": 0.0,
        "scale_by_epoch": False,
        "use_unified_focal": True,
        "unified_focal_alpha": 0.25,
        "unified_focal_gamma": 2.0,
        "unified_focal_delta": 0.6,
        "unified_focal_weight": 0.5,
        "use_topk_dice": True,
        "topk_k": 0.25,
        "topk_dice_weight": 0.5,
        "use_lovasz": True,
        "lovasz_classes": "present",
        "lovasz_weight": 0.3,
        "enable_after_epochs": 0,
        "warmup_ramp_epochs": 0,
        "initial_weight_scale": 0.1,
    },
    "ce_dice_lovasz": {
        "lovasz_weight": 0.3,
        "lovasz_classes": "present",
        "ramp_epochs": 4,
        "initial_scale": 0.0,
    },

    # ============================================================================
    # UNCERTAINTY-WEIGHTED MULTI-TASK LEARNING
    # ============================================================================
    "uncertainty_mtl": {
        "enabled": True,
        "num_tasks": 2,
        "init_log_var": 0.0,
    },

    # ============================================================================
    # STAGE-B DEBUGGING OPTIONS
    # ============================================================================
    "stage_b_debug": {
        "enabled": False,
        "force_disable_uncertainty_mtl": False,
        "w_dmg_override": None,
        "task_ratio": None,
    },

    # ============================================================================
    # GPU AUTO-CONFIGURATION
    # ============================================================================
    "gpu": {
        "auto_detect": True
    },

    # ============================================================================
    # MODEL CONFIGURATION
    # ============================================================================
    "encoder_type": "resnet50",
    "decoder_type": "unet",
    "fpn_channels": 256,
    "encoder_pretrained": True,

    # ============================================================================
    # DATA PATHS
    # ============================================================================
    "data_root": "data/processed",
    "deepglobe_train_path": "data/processed/deepglobe/train",
    "xbd_train_path": "data/processed/xbd/tier3",
    "xbd_val_path": "data/processed/xbd/hold",
    "metadata_path": "data/metadata",
    "deepglobe_metadata": "data/metadata/deepglobe_v2_registry.csv",
    "xbd_metadata": "data/metadata/xbd_master_registry.csv",
    "normalization_stats_path": "data/metadata/normalization_stats.json",
    "deepglobe_splits": ["train", "valid", "test"],
    "xbd_train_tiers": ["tier3"],
    "xbd_val_tiers": ["hold"],

    # ============================================================================
    # DEEPGLOBE CLASS WEIGHTING CONFIGURATION
    # ============================================================================
    "dg_class_percentages": {
        0: 10.8,
        1: 57.74,
        2: 8.48,
        3: 11.16,
        4: 3.32,
        5: 8.45,
        6: 0.05,
    },
    "dg_use_class_weights": True,
    "dg_weight_scheme": "log_inv",
    "dg_weight_k": 1.02,

    # ============================================================================
    # xBD CLASS WEIGHTING CONFIGURATION
    # ============================================================================
    "xbd_class_percentages": {
        0: 96.69,
        1: 2.53,
        2: 0.29,
        3: 0.30,
        4: 0.19,
    },
    "xbd_use_class_weights": True,
    "xbd_weight_scheme": "log_inv",
    "xbd_weight_k": 1.02,
    "xbd_weight_clip": 5.0,
    "xbd_use_focal_alpha": False,
    "xbd_label_smoothing": 0.0,

    # ============================================================================
    # CURRICULUM TRAINING CONFIGURATION
    # ============================================================================
    "use_curriculum": True,
    "curriculum_warmup_epochs": 2,
    "warmup_epochs": 2,
    "warmup_steps_per_epoch": None,
    "validate_xbd_during_warmup": False,
    "save_combined_during_warmup": False,

    # ============================================================================
    # OPTIMIZER CONFIGURATION
    # ============================================================================
    "optimizer": {
        "type": "adamw",
        "lr": 1.0e-4,
        "weight_decay": 1e-4,
        "adamw_betas": [0.9, 0.999],
        "adamw_eps": 1.0e-8,
        "sgd_momentum": 0.9,
        "sgd_nesterov": True
    },

    # ============================================================================
    # LEARNING RATE SCHEDULER CONFIGURATION
    # ============================================================================
    "lr_scheduler": {
        "enabled": True,
        "type": "cosine",
        "cosine_T_max": 100,
        "cosine_eta_min": 1.0e-6,
        "lr_warmup_epochs": 2,
        "warmup_epochs": 2,
        "warmup_start_lr": 1.0e-6,
        "plateau_patience": 5,
        "plateau_factor": 0.5,
        "plateau_metric": "combined_score",
        "step_size": 10,
        "step_gamma": 0.1,
        "exp_gamma": 0.95
    },

    # ============================================================================
    # GRADIENT MANAGEMENT
    # ============================================================================
    "training": {
        "max_grad_norm": 1.0,
        "gradient_accumulation_steps": 1
    },

    # ============================================================================
    # EARLY STOPPING CONFIGURATION
    # ============================================================================
    "early_stopping": {
        "enabled": True,
        "patience": 15,
        "metric": "combined_score",
        "min_delta": 0.0001
    },

    # ============================================================================
    # LOGGING CONFIGURATION
    # ============================================================================
    "logging": {
        "use_tensorboard": True,
        "use_wandb": False,
        "log_dir": "runs/",
        "log_images_every_n_epochs": 5,
        "log_gradients": False,
        "log_per_class_metrics": True
    },

    # ============================================================================
    # TEST-TIME AUGMENTATION (TTA) CONFIGURATION
    # ============================================================================
    "tta": {
        "enabled": False,
        "augmentations": ["identity", "hflip", "vflip"],
        "merge_mode": "mean"
    },

    # ============================================================================
    # OHEM (Online Hard Example Mining) CONFIGURATION
    # ============================================================================
    "ohem": {
        "enabled": True,
        "temperature": 1.0,
        "warmup_batches": 100,
        "eps": 0.1
    },

    # ============================================================================
    # DENSITY-AWARE RARE CLASS SAMPLING
    # ============================================================================
    "rare_sampling": {
        "enabled": True,
        "enable_dg": True,
        "enable_xbd": True,
        "override_xbd_bucket": True,
        "rare_class_ids_dg": [2, 4, 5],
        "rare_class_ids_xbd": [2, 3, 4],
        "density_buckets": [
            {"name": "background", "min_pct": 0.0, "max_pct": 0.0, "weight": 1.0},
            {"name": "very_low", "min_pct": 0.0, "max_pct": 0.1, "weight": 1.5},
            {"name": "low", "min_pct": 0.1, "max_pct": 1.0, "weight": 2.5},
            {"name": "medium", "min_pct": 1.0, "max_pct": 5.0, "weight": 4.0},
            {"name": "high", "min_pct": 5.0, "max_pct": None, "weight": 6.0},
        ],
        "min_weight": 1.0,
        "max_weight": 6.0,
        "normalize_weights": True,
        "blend_weights": {
            "rare": 0.5,
            "ohem": 0.3,
            "random": 0.2
        },
        "disable_ohem_during_warmup": True
    },

    # ============================================================================
    # TRAINING EPOCHS CONFIGURATION
    # ============================================================================
    "num_epochs": 100,
}

