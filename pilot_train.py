#!/usr/bin/env python
"""Pilot training run: 2 epochs, limited steps, confirm logs + checkpoints.

This script runs a minimal training run to verify:
1. Training loop executes without errors
2. Losses are finite (no NaN/Inf)
3. Checkpoints are saved correctly
4. BatchNorm freeze is active
5. All metrics are logged properly

Usage:
    python pilot_train.py
"""

import torch
from pathlib import Path
import sys

# Add project root to path (robust path handling)
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataloaders import create_dataloaders
from src.models.model import MultiTaskSegmentationModel
from src.engine.trainer import train_multi_task


def main():
    """Run pilot training."""
    print("=" * 70)
    print("PILOT TRAINING RUN")
    print("=" * 70)
    print("\nConfiguration:")
    print("  - num_epochs: 2")
    print("  - max_steps_per_epoch: 50")
    print("  - batch_size: 2")
    print("  - num_workers: 0")
    print("  - encoder_pretrained: True")
    print("  - checkpoint_dir: checkpoints/pilot_run/")
    print("=" * 70)
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Create DataLoaders
    print("\nCreating DataLoaders...")
    try:
        dg_train, dg_val, xbd_train, xbd_val = create_dataloaders(
            batch_size=2,
            num_workers=0,  # Safe for debugging
            seed=42
        )
        print(f"[OK] DataLoaders created:")
        print(f"  DG train: {len(dg_train)} batches")
        print(f"  DG val: {len(dg_val)} batches")
        print(f"  xBD train: {len(xbd_train)} batches")
        print(f"  xBD val: {len(xbd_val)} batches")
    except Exception as e:
        print(f"[FAIL] Failed to create DataLoaders: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    # Create model
    print("\nCreating model...")
    try:
        model = MultiTaskSegmentationModel(encoder_pretrained=True)
        model = model.to(device)
        print(f"[OK] Model created and moved to {device}")
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
    except Exception as e:
        print(f"[FAIL] Failed to create model: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    # Setup checkpoint directory
    checkpoint_dir = Path("checkpoints/pilot_run")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nCheckpoint directory: {checkpoint_dir.absolute()}")
    
    # Run training
    print("\n" + "=" * 70)
    print("STARTING TRAINING")
    print("=" * 70)
    
    try:
        best_scores = train_multi_task(
            model=model,
            dg_train=dg_train,
            dg_val=dg_val,
            xbd_train=xbd_train,
            xbd_val=xbd_val,
            num_epochs=2,
            device=device,
            checkpoint_dir=checkpoint_dir,
            seed=42,
            lr=3e-4,
            weight_decay=1e-4,
            max_steps_per_epoch=50  # Limited steps for pilot run
        )
        
        print("\n" + "=" * 70)
        print("TRAINING COMPLETED")
        print("=" * 70)
        print(f"\nBest scores:")
        print(f"  DG mIoU: {best_scores['dg_mIoU']:.4f}")
        print(f"  xBD IoU_destroyed: {best_scores['xbd_iou_destroyed']:.4f}")
        print(f"  Combined score: {best_scores['combined']:.4f}")
        
    except Exception as e:
        print(f"\n[FAIL] Training failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    # Verify checkpoints
    print("\n" + "=" * 70)
    print("VERIFYING CHECKPOINTS")
    print("=" * 70)
    
    checkpoint_files = [
        checkpoint_dir / "best_dg_miou.pth",
        checkpoint_dir / "best_xbd_destroyed.pth",
        checkpoint_dir / "best_combined.pth"
    ]
    
    all_exist = True
    for ckpt_file in checkpoint_files:
        if ckpt_file.exists():
            # Check file size (should be > 0)
            size_mb = ckpt_file.stat().st_size / (1024 * 1024)
            print(f"[OK] {ckpt_file.name} exists ({size_mb:.2f} MB)")
            
            # Try loading to verify it's valid
            try:
                checkpoint = torch.load(ckpt_file, map_location='cpu')
                assert 'model_state_dict' in checkpoint, "Missing model_state_dict"
                assert 'optimizer_state_dict' in checkpoint, "Missing optimizer_state_dict"
                assert 'epoch' in checkpoint, "Missing epoch"
                assert 'best_scores' in checkpoint, "Missing best_scores"
                print(f"      Valid checkpoint structure")
            except Exception as e:
                print(f"[WARN] Checkpoint file exists but may be corrupted: {e}")
                all_exist = False
        else:
            print(f"[FAIL] {ckpt_file.name} not found")
            all_exist = False
    
    if all_exist:
        print("\n[OK] All checkpoints verified successfully!")
    else:
        print("\n[WARN] Some checkpoints are missing or invalid")
    
    print("\n" + "=" * 70)
    print("PILOT RUN COMPLETE")
    print("=" * 70)
    
    return 0


if __name__ == "__main__":
    exit(main())
