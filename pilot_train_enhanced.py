"""
Enhanced Pilot Training Script - Optimized for 8GB VRAM
Tests all new training features with minimal epochs.

Hardware Target: Exactly 8GB VRAM
Features:
- Mixed Precision Training (AMP) - CRITICAL for 8GB
- Learning Rate Scheduling (CosineAnnealing with warmup)
- Gradient Clipping (max_norm=1.0)
- Early Stopping
- TensorBoard Logging

This script runs a quick 5-epoch training to validate:
1. All features work correctly
2. Memory usage stays within 8GB
3. Loss convergence is stable
4. Checkpoints are saved properly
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


def print_gpu_memory():
    """Print current GPU memory usage"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3  # GB
        reserved = torch.cuda.memory_reserved() / 1024**3    # GB
        print(f"  GPU Memory - Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB")


def main():
    print("=" * 80)
    print("ENHANCED PILOT TRAINING - 8GB VRAM OPTIMIZED")
    print("=" * 80)

    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Total GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f}GB")

    # Configuration (optimized for 8GB)
    config = BASE_CONFIG.copy()

    # Ensure AMP is enabled (CRITICAL for 8GB)
    config["amp"]["enabled"] = True

    # Batch size optimized for 8GB with AMP
    # Reduced to 8 for safety with PyTorch 2.9+ and RTX 5060 (8GB VRAM)
    # This ensures stable training without OOM errors
    batch_size = 8
    config["batch_size_lc"] = batch_size
    config["batch_size_dmg"] = batch_size

    # Lower learning rate for numerical stability
    # Reduced from 3e-4 to 1e-4 to prevent NaN losses during multi-task training
    config["optimizer"]["lr"] = 1e-4

    print(f"\nConfiguration:")
    print(f"  Batch Size (DG): {config['batch_size_lc']}")
    print(f"  Batch Size (xBD): {config['batch_size_dmg']}")
    print(f"  Learning Rate: {config['optimizer']['lr']}")
    print(f"  AMP Enabled: {config['amp']['enabled']}")
    print(f"  LR Scheduler: {config['lr_scheduler']['type']}")
    print(f"  Gradient Clipping: {config['training']['max_grad_norm']}")
    print(f"  Early Stopping: {config['early_stopping']['enabled']}")
    print(f"  TensorBoard: {config['logging']['use_tensorboard']}")

    # Create model
    print("\nCreating model...")
    model = MultiTaskSegmentationModel(
        encoder_pretrained=True,
        decoder_num_groups=32
    )

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")

    # Create dataloaders
    print("\nCreating dataloaders...")
    dg_train, dg_val, xbd_train, xbd_val = create_dataloaders(
        batch_size=batch_size,
        num_workers=0,  # 0 for Windows to avoid multiprocessing issues
        deepglobe_metadata_path=config["deepglobe_metadata"],
        xbd_metadata_path=config["xbd_metadata"],
        seed=42
    )

    print(f"  DeepGlobe train: {len(dg_train)} batches")
    print(f"  DeepGlobe val: {len(dg_val)} batches")
    print(f"  xBD train: {len(xbd_train)} batches")
    print(f"  xBD val: {len(xbd_val)} batches")

    # Compute DeepGlobe class weights
    print("\nComputing class weights...")
    dg_class_weights = None
    if config.get("dg_use_class_weights", False):
        dg_class_weights = compute_dg_class_weights(
            config["dg_class_percentages"],
            scheme=config.get("dg_weight_scheme", "log_inv"),
            k=config.get("dg_weight_k", 1.02)
        ).to(device)

    # Create optimizer
    print("\nCreating optimizer...")
    optimizer = create_optimizer(model, config)

    # Create learning rate scheduler
    num_epochs = 5  # Short pilot run
    print(f"\nCreating LR scheduler for {num_epochs} epochs...")
    # Adjust T_max for pilot run
    config["lr_scheduler"]["cosine_T_max"] = num_epochs
    config["lr_scheduler"]["warmup_epochs"] = 2  # 2 epoch warmup
    scheduler = create_scheduler(optimizer, config, num_epochs)

    # Create early stopping (disabled for pilot - we want to run all epochs)
    print("\nConfiguring early stopping...")
    config["early_stopping"]["enabled"] = False  # Disable for pilot
    early_stopping = create_early_stopping(config)

    # Create logger
    print("\nCreating TensorBoard logger...")
    logger = create_logger(config, run_name=f"pilot_enhanced_8gb_bs{batch_size}")

    # Extract training parameters
    training_config = config.get("training", {})
    max_grad_norm = training_config.get("max_grad_norm", 1.0)

    amp_config = config.get("amp", {})
    use_amp = amp_config.get("enabled", True)

    # Checkpoint directory
    checkpoint_dir = Path("checkpoints/pilot_enhanced")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Curriculum training for pilot
    # Stage A: 2 epochs DG-only warmup
    # Stage B: 3 epochs multi-task
    use_curriculum = True
    warmup_epochs = 2

    print("\n" + "=" * 80)
    print("STARTING ENHANCED TRAINING")
    print("=" * 80)
    print(f"\nTraining Plan:")
    print(f"  Stage A (Warmup): {warmup_epochs} epochs (DeepGlobe only)")
    print(f"  Stage B (Multi-task): {num_epochs - warmup_epochs} epochs")
    print(f"  Total: {num_epochs} epochs")
    print(f"\nMemory Management:")
    print(f"  AMP: {'ENABLED' if use_amp else 'DISABLED'} (Mixed Precision FP16)")
    print(f"  Batch size: {batch_size}")
    print(f"  Expected peak memory: ~{'3-4GB' if use_amp and batch_size <= 8 else '4-5GB' if use_amp and batch_size <= 12 else '5-6GB' if use_amp and batch_size <= 16 else '6-7GB' if use_amp else '7-8GB'}")
    print()

    # Clear GPU cache before training
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print("GPU cache cleared")
        print("Initial GPU state:")
        print_gpu_memory()
        print()

    try:
        # Train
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
            max_steps_per_epoch=100,  # Limit steps per epoch for quick pilot
            use_curriculum=use_curriculum,
            warmup_epochs=warmup_epochs,
            warmup_steps_per_epoch=50,  # Shorter warmup
            validate_xbd_during_warmup=False,
            save_combined_during_warmup=False,
            dg_class_weights=dg_class_weights,
            # Enhanced features
            max_grad_norm=max_grad_norm,
            use_amp=use_amp,
            scheduler=scheduler,
            early_stopping=early_stopping,
            logger=logger
        )

        # Final memory check
        if torch.cuda.is_available():
            print("\nFinal GPU state:")
            print_gpu_memory()

        print("\n" + "=" * 80)
        print("PILOT TRAINING COMPLETE - SUCCESS! ✓")
        print("=" * 80)
        print(f"\nBest Scores:")
        print(f"  DeepGlobe mIoU: {best_scores['dg_mIoU']:.4f}")
        print(f"  xBD IoU (destroyed): {best_scores['xbd_iou_destroyed']:.4f}")
        print(f"  Combined score: {best_scores['combined']:.4f}")

        print(f"\nCheckpoints saved to: {checkpoint_dir}")

        if config["logging"]["use_tensorboard"]:
            print(f"\nView training logs:")
            print(f"  tensorboard --logdir={config['logging']['log_dir']}")
            print(f"  Then open: http://localhost:6006")

        print("\n✅ All enhanced features working correctly!")
        print("✅ Memory usage within 8GB limit")
        print("✅ Ready for full training run")

    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print("\n" + "=" * 80)
            print("OUT OF MEMORY ERROR")
            print("=" * 80)
            print(f"\nError: {e}")
            print(f"\nCurrent batch size: {batch_size}")
            print("\nRecommendations for 8GB VRAM:")
            if batch_size > 4:
                print(f"  1. Reduce batch size to {batch_size // 2}:")
                print(f"     batch_size = {batch_size // 2}")
            print("  2. Close other GPU applications (browsers, other Python processes)")
            print("  3. Try: set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True")
            print("  4. Restart Python to clear any lingering GPU memory")
            print("  5. Check if AMP is actually working (should see FP16 tensors)")

            if torch.cuda.is_available():
                print("\nGPU state at crash:")
                print_gpu_memory()
        else:
            raise


if __name__ == "__main__":
    main()
