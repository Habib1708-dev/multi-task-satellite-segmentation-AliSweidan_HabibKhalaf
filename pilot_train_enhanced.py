"""
Enhanced Pilot Training Script - Auto GPU Configuration + Configurable Architecture

Tests all new training features with minimal epochs.

Features:
- AUTOMATIC GPU DETECTION: Batch size auto-configured based on VRAM
- CONFIGURABLE ENCODER: ResNet50 (default) or EfficientNet-B4
- CONFIGURABLE DECODER: U-Net (default) or FPN
- Mixed Precision Training (AMP) - auto-enabled for CUDA
- Learning Rate Scheduling (CosineAnnealing with warmup)
- Gradient Clipping (max_norm=1.0)
- Early Stopping
- TensorBoard Logging

GPU Auto-Configuration:
- 20+ GB VRAM: batch_size=24 (RTX 3090, A100, RTX 4090)
- 10+ GB VRAM: batch_size=16 (RTX 3080, RTX 4070)
- 6+ GB VRAM: batch_size=8 (RTX 3060, RTX 4060)
- <6 GB VRAM: batch_size=4 (fallback)

Architecture Options (from config or command line):
- encoder_type: "resnet50" or "efficientnet_b4"
- decoder_type: "unet" or "fpn"

This script runs a FAST 5-epoch training to validate:
1. All features work correctly
2. Memory usage stays within detected VRAM
3. Loss convergence is stable
4. Checkpoints are saved properly

Speed Optimizations:
- max_steps_per_epoch=20: Only 20 training batches per epoch (vs ~1600 full)
- warmup_steps_per_epoch=10: Only 10 batches during warmup (vs ~1600 full)
- max_val_steps=5: Only 5 validation batches per dataset (vs ~375 DG + ~1050 xBD full)

  This is a VERY FAST smoke test - not for measuring actual performance!
"""

import argparse
import torch
from pathlib import Path
from configs.base_config import BASE_CONFIG
from src.models.model import MultiTaskSegmentationModel
from src.data.dataloaders import create_dataloaders
from src.engine.trainer import train_multi_task
from src.losses.losses import compute_dg_class_weights, create_loss_function, UncertaintyWeightedMTL
from src.utils.training_utils import create_optimizer, create_scheduler, create_early_stopping
from src.utils.logger import create_logger
from src.utils.gpu_utils import get_gpu_config, print_gpu_summary
from src.utils.plotting import generate_training_plots


def parse_args():
    """Parse command line arguments for architecture selection."""
    parser = argparse.ArgumentParser(
        description="Enhanced Pilot Training with configurable encoder/decoder"
    )
    parser.add_argument(
        "--encoder",
        type=str,
        default=None,
        choices=["resnet50", "efficientnet_b4"],
        help="Encoder type (default: from config, typically efficientnet_b4)"
    )
    parser.add_argument(
        "--decoder",
        type=str,
        default=None,
        choices=["unet", "fpn"],
        help="Decoder type (default: from config, typically fpn)"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Number of training epochs (default: 5 for pilot)"
    )
    parser.add_argument(
        "--loss",
        type=str,
        default=None,
        choices=["ce_dice", "ce_dice_focal", "advanced"],
        help="Loss type for both tasks (default: from config)"
    )
    parser.add_argument(
        "--uncertainty-mtl",
        action="store_true",
        help="Enable uncertainty-weighted multi-task learning"
    )
    parser.add_argument(
        "--ohem",
        action="store_true",
        help="Enable Online Hard Example Mining (OHEM) for both datasets"
    )
    return parser.parse_args()


def print_gpu_memory():
    """Print current GPU memory usage"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3  # GB
        reserved = torch.cuda.memory_reserved() / 1024**3    # GB
        print(f"  GPU Memory - Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB")


def main():
    # Parse command line arguments
    args = parse_args()

    print("=" * 80)
    print("ENHANCED PILOT TRAINING - AUTO GPU + CONFIGURABLE ARCHITECTURE")
    print("=" * 80)

    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    # Auto-detect GPU and configure batch size
    gpu_config = get_gpu_config(device)
    print_gpu_summary(device)

    # Configuration with auto-detected GPU settings
    config = BASE_CONFIG.copy()

    # Apply GPU auto-configuration
    batch_size = gpu_config['batch_size']
    config["batch_size_lc"] = batch_size
    config["batch_size_dmg"] = batch_size
    config["amp"]["enabled"] = gpu_config['amp_enabled']

    # Get encoder/decoder from args or config
    # Use command line args, then config, then fallback to new defaults (efficientnet_b4 + fpn)
    encoder_type = args.encoder if args.encoder else config.get("encoder_type", "efficientnet_b4")
    decoder_type = args.decoder if args.decoder else config.get("decoder_type", "fpn")
    fpn_channels = config.get("fpn_channels", 256)

    # Adjust batch size for memory-intensive architectures
    # EfficientNet-B4 + FPN uses ~50-60% more memory than ResNet50 + U-Net
    # For 8GB GPUs, need batch_size=2 for EfficientNet-B4 + FPN
    if encoder_type == "efficientnet_b4" and decoder_type == "fpn":
        # For 8GB GPUs with EfficientNet-B4 + FPN, reduce to batch_size=2
        if gpu_config['memory_tier'] in ['low', 'minimal']:  # 8GB or less
            batch_size = 2
            config["batch_size_lc"] = batch_size
            config["batch_size_dmg"] = batch_size
            print(f"  [Memory optimization] Batch size reduced to {batch_size} for EfficientNet-B4 + FPN on {gpu_config['memory_tier']} memory GPU")
        elif batch_size >= 8:
            batch_size = max(4, batch_size // 2)
            config["batch_size_lc"] = batch_size
            config["batch_size_dmg"] = batch_size
            print(f"  [Memory optimization] Batch size reduced to {batch_size} for EfficientNet-B4 + FPN")
    
    # Lower learning rate for numerical stability
    # Reduced from 3e-4 to 1e-4 to prevent NaN losses during multi-task training
    config["optimizer"]["lr"] = 1e-4

    # Apply loss type override from command line or config flag
    if args.loss:
        config["loss_type_lc"] = args.loss
        config["loss_type_dmg"] = args.loss
    elif config.get("use_advanced_losses", False):
        # Enable advanced losses for both datasets if config flag is set
        config["loss_type_lc"] = "advanced"
        config["loss_type_dmg"] = "advanced"

    # Enable uncertainty-weighted MTL if requested
    uncertainty_mtl = None
    if args.uncertainty_mtl:
        config["uncertainty_mtl"]["enabled"] = True
    
    # Enable OHEM if requested
    if args.ohem:
        config["ohem"]["enabled"] = True

    print(f"\nConfiguration:")
    print(f"  Encoder: {encoder_type.upper()}")
    print(f"  Decoder: {decoder_type.upper()}")
    print(f"  Batch Size (DG): {config['batch_size_lc']}")
    print(f"  Batch Size (xBD): {config['batch_size_dmg']}")
    print(f"  Learning Rate: {config['optimizer']['lr']}")
    print(f"  AMP Enabled: {config['amp']['enabled']}")
    print(f"  LR Scheduler: {config['lr_scheduler']['type']}")
    print(f"  Gradient Clipping: {config['training']['max_grad_norm']}")
    print(f"  Early Stopping: {config['early_stopping']['enabled']}")
    print(f"  TensorBoard: {config['logging']['use_tensorboard']}")
    print(f"  Loss Type (DG): {config.get('loss_type_lc', 'ce_dice')}")
    print(f"  Loss Type (xBD): {config.get('loss_type_dmg', 'ce_dice_focal')}")
    print(f"  Uncertainty MTL: {config['uncertainty_mtl']['enabled']}")
    print(f"  OHEM: {config['ohem']['enabled']}")

    # Create model with configurable encoder/decoder
    print(f"\nCreating model with {encoder_type} encoder and {decoder_type} decoder...")
    model = MultiTaskSegmentationModel(
        encoder_pretrained=True,
        decoder_num_groups=32,
        encoder_type=encoder_type,
        decoder_type=decoder_type,
        fpn_channels=fpn_channels
    )

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")

    # Create dataloaders
    print("\nCreating dataloaders...")
    ohem_config = config.get("ohem", {}) if config.get("ohem", {}).get("enabled", False) else None
    dg_train, dg_val, xbd_train, xbd_val = create_dataloaders(
        batch_size=batch_size,
        num_workers=0,  # 0 for Windows to avoid multiprocessing issues
        deepglobe_metadata_path=config["deepglobe_metadata"],
        xbd_metadata_path=config["xbd_metadata"],
        seed=42,
        ohem_config=ohem_config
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

    # Create uncertainty-weighted MTL if enabled
    if config["uncertainty_mtl"]["enabled"]:
        print("\nCreating Uncertainty-Weighted MTL module...")
        uncertainty_mtl = UncertaintyWeightedMTL(
            num_tasks=config["uncertainty_mtl"]["num_tasks"],
            init_log_var=config["uncertainty_mtl"]["init_log_var"]
        )
        print(f"  UncertaintyWeightedMTL initialized with {uncertainty_mtl.num_tasks} tasks")

    # Create optimizer
    print("\nCreating optimizer...")
    optimizer = create_optimizer(model, config)

    # Create learning rate scheduler
    num_epochs = args.epochs  # From command line or default 5
    print(f"\nCreating LR scheduler for {num_epochs} epochs...")
    # Adjust T_max for pilot run
    config["lr_scheduler"]["cosine_T_max"] = num_epochs
    config["lr_scheduler"]["warmup_epochs"] = 2  # 2 epoch warmup
    scheduler = create_scheduler(optimizer, config, num_epochs)

    # Create early stopping (disabled for pilot - we want to run all epochs)
    print("\nConfiguring early stopping...")
    config["early_stopping"]["enabled"] = False  # Disable for pilot
    early_stopping = create_early_stopping(config)

    # Create logger with encoder/decoder info
    print("\nCreating TensorBoard logger...")
    run_name = f"pilot_{encoder_type}_{decoder_type}_bs{batch_size}"
    logger = create_logger(config, run_name=run_name)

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
    print(f"\nSpeed Optimizations (VERY FAST PILOT - SMOKE TEST):")
    print(f"  Training: 20 steps/epoch (vs ~1600 full)")
    print(f"  Warmup: 10 steps/epoch (vs ~1600 full)")
    print(f"  Validation: 5 batches/dataset (vs ~375 DG + ~1050 xBD full)")
    print(f"  Expected time: ~3-5 min total (vs ~2-3 hours full)")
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
            max_steps_per_epoch=20,  # VERY FAST PILOT: Only 20 training steps per epoch
            use_curriculum=use_curriculum,
            warmup_epochs=warmup_epochs,
            warmup_steps_per_epoch=10,  # VERY FAST PILOT: Only 10 warmup steps
            validate_xbd_during_warmup=False,
            save_combined_during_warmup=False,
            dg_class_weights=dg_class_weights,
            # Enhanced features
            max_grad_norm=max_grad_norm,
            use_amp=use_amp,
            scheduler=scheduler,
            early_stopping=early_stopping,
            logger=logger,
            max_val_steps=5,  # VERY FAST PILOT: Only validate on 5 batches per dataset
            # Config for loss function creation
            config=config,
            # Uncertainty-weighted MTL
            uncertainty_mtl=uncertainty_mtl,
        )

        # Final memory check
        if torch.cuda.is_available():
            print("\nFinal GPU state:")
            print_gpu_memory()

        print("\n" + "=" * 80)
        print("PILOT TRAINING COMPLETE - SUCCESS!")
        print("=" * 80)
        print(f"\nBest Scores:")
        print(f"  DeepGlobe mIoU: {best_scores['dg_mIoU']:.4f}")
        print(f"  xBD IoU (destroyed): {best_scores['xbd_iou_destroyed']:.4f}")
        print(f"  Combined score: {best_scores['combined']:.4f}")

        print(f"\nCheckpoints saved to: {checkpoint_dir}")

        # Generate training plots
        if config["logging"]["use_tensorboard"]:
            print(f"\nView training logs:")
            print(f"  tensorboard --logdir={config['logging']['log_dir']}")
            print(f"  Then open: http://localhost:6006")
            
            # Generate plots from TensorBoard logs
            plots_dir = checkpoint_dir / "plots"
            # TensorBoard SummaryWriter creates event files in log_dir
            # Use the logger's log_dir if available, otherwise construct from config
            if logger is not None and hasattr(logger, 'log_dir'):
                log_dir = logger.log_dir
            else:
                log_base = Path(config["logging"]["log_dir"])
                # SummaryWriter may create timestamped subdirectories, find the most recent one
                if log_base.exists():
                    # Look for event files in subdirectories
                    event_files = list(log_base.glob("**/events.out.tfevents.*"))
                    if event_files:
                        # Use the directory of the most recent event file
                        log_dir = max(event_files, key=lambda p: p.stat().st_mtime).parent
                    else:
                        # Fallback to base directory
                        log_dir = log_base
                else:
                    log_dir = log_base
            
            generate_training_plots(
                log_dir=log_dir,
                best_scores=best_scores,
                output_dir=plots_dir,
                run_name=run_name
            )

        print(f"\nConfiguration Used:")
        print(f"  Encoder: {encoder_type}")
        print(f"  Decoder: {decoder_type}")
        print(f"  GPU: {gpu_config['gpu_name']}")
        print(f"  VRAM: {gpu_config['gpu_memory_gb']:.1f} GB")
        print(f"  Auto Batch Size: {gpu_config['batch_size']}")
        print(f"  AMP: {'Enabled' if gpu_config['amp_enabled'] else 'Disabled'}")
        print(f"  Loss Type (DG): {config.get('loss_type_lc', 'ce_dice')}")
        print(f"  Loss Type (xBD): {config.get('loss_type_dmg', 'ce_dice_focal')}")
        print(f"  Uncertainty MTL: {'Enabled' if uncertainty_mtl else 'Disabled'}")
        print(f"  OHEM: {'Enabled' if config['ohem']['enabled'] else 'Disabled'}")
        print("\nAll enhanced features working correctly!")
        print("Ready for full training run")
        print(f"\nTo train with different options:")
        print(f"  python pilot_train_enhanced.py --encoder efficientnet_b4 --decoder fpn")
        print(f"  python pilot_train_enhanced.py --loss advanced")
        print(f"  python pilot_train_enhanced.py --uncertainty-mtl")
        print(f"  python pilot_train_enhanced.py --ohem")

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
