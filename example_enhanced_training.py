"""
Example script demonstrating enhanced training features:
- Learning rate scheduling with warmup
- Gradient clipping
- Mixed precision training (AMP)
- Early stopping
- TensorBoard logging

This script shows how to use the new training utilities.
"""

import torch
from pathlib import Path
from configs.base_config import BASE_CONFIG
from src.models.model import MultiTaskSegmentationModel
from src.data.dataloaders import create_dataloaders
from src.engine.trainer import train_multi_task
from src.losses.losses import compute_dg_class_weights
from src.utils.training_utils import create_optimizer, create_scheduler, create_early_stopping
from src.utils.logger import create_logger


def main():
    # Configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Enhanced configuration with new features
    config = BASE_CONFIG.copy()

    # These settings are now in BASE_CONFIG but can be overridden here
    # config["optimizer"]["lr"] = 3e-4
    # config["lr_scheduler"]["enabled"] = True
    # config["amp"]["enabled"] = True
    # config["early_stopping"]["enabled"] = True
    # config["logging"]["use_tensorboard"] = True

    # Create model
    num_classes_lc = config["num_classes_lc"]
    num_classes_dmg = config["num_classes_dmg"]
    xbd_in_channels = config["xbd_in_channels"]
    deepglobe_in_channels = config["deepglobe_in_channels"]

    model = MultiTaskSegmentationModel(
        num_classes_lc=num_classes_lc,
        num_classes_dmg=num_classes_dmg,
        xbd_in_channels=xbd_in_channels,
        deepglobe_in_channels=deepglobe_in_channels
    )

    # Create dataloaders
    print("\nCreating dataloaders...")
    dataloaders = create_dataloaders(
        deepglobe_registry_path=config["deepglobe_metadata"],
        xbd_registry_path=config["xbd_metadata"],
        normalization_stats_path=config["normalization_stats_path"],
        batch_size_dg=config["batch_size_lc"],
        batch_size_xbd=config["batch_size_dmg"],
        num_workers=0,  # Set to 0 for Windows, >0 for Linux/Mac
        seed=42
    )

    dg_train = dataloaders["deepglobe_train"]
    dg_val = dataloaders["deepglobe_val"]
    xbd_train = dataloaders["xbd_train"]
    xbd_val = dataloaders["xbd_val"]

    print(f"DeepGlobe train: {len(dg_train)} batches")
    print(f"DeepGlobe val: {len(dg_val)} batches")
    print(f"xBD train: {len(xbd_train)} batches")
    print(f"xBD val: {len(xbd_val)} batches")

    # Compute DeepGlobe class weights
    dg_class_weights = None
    if config.get("dg_use_class_weights", False):
        dg_class_percentages = config["dg_class_percentages"]
        weight_scheme = config.get("dg_weight_scheme", "log_inv")
        weight_k = config.get("dg_weight_k", 1.02)

        dg_class_weights = compute_dg_class_weights(
            dg_class_percentages,
            scheme=weight_scheme,
            k=weight_k
        ).to(device)

    # Create optimizer
    optimizer = create_optimizer(model, config)

    # Create learning rate scheduler
    num_epochs = 50  # Example: 50 epochs
    scheduler = create_scheduler(optimizer, config, num_epochs)

    # Create early stopping
    early_stopping = create_early_stopping(config)

    # Create logger
    logger = create_logger(config, run_name=f"enhanced_training_example")

    # Extract training parameters from config
    training_config = config.get("training", {})
    max_grad_norm = training_config.get("max_grad_norm", None)

    amp_config = config.get("amp", {})
    use_amp = amp_config.get("enabled", False)

    # Checkpoint directory
    checkpoint_dir = Path("checkpoints/enhanced_example")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Train with all enhanced features
    print("\nStarting enhanced training...")
    print("="*80)

    best_scores = train_multi_task(
        model=model,
        dg_train=dg_train,
        dg_val=dg_val,
        xbd_train=xbd_train,
        xbd_val=xbd_val,
        num_epochs=num_epochs,
        device=device,
        checkpoint_dir=checkpoint_dir,
        seed=42,
        lr=config["optimizer"]["lr"],
        weight_decay=config["optimizer"]["weight_decay"],
        max_steps_per_epoch=None,  # Full epochs
        use_curriculum=config.get("use_curriculum", True),
        warmup_epochs=config.get("warmup_epochs", 2),
        warmup_steps_per_epoch=config.get("warmup_steps_per_epoch", None),
        validate_xbd_during_warmup=config.get("validate_xbd_during_warmup", False),
        save_combined_during_warmup=config.get("save_combined_during_warmup", False),
        dg_class_weights=dg_class_weights,
        # New enhanced features
        max_grad_norm=max_grad_norm,
        use_amp=use_amp,
        scheduler=scheduler,
        early_stopping=early_stopping,
        logger=logger
    )

    print("\n" + "="*80)
    print("Training complete!")
    print(f"Best DeepGlobe mIoU: {best_scores['dg_mIoU']:.4f}")
    print(f"Best xBD IoU (destroyed): {best_scores['xbd_iou_destroyed']:.4f}")
    print(f"Best combined score: {best_scores['combined']:.4f}")

    if config["logging"]["use_tensorboard"]:
        print(f"\nView training logs with:")
        print(f"  tensorboard --logdir={config['logging']['log_dir']}")


if __name__ == "__main__":
    main()
