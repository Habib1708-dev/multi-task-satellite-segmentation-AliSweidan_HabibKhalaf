# src/engine/smoke_test.py
"""End-to-end smoke test for multi-task training pipeline.

Note: This module uses relative imports and should be run as a module:
    python -m src.engine.smoke_test

Alternatively, you can run it directly if the project root is in PYTHONPATH:
    PYTHONPATH=. python src/engine/smoke_test.py
"""

import torch
from pathlib import Path
import numpy as np

from ..data.dataloaders import create_dataloaders
from ..models.model import MultiTaskSegmentationModel
from ..losses.losses import DeepGlobeLoss, XBDLoss
from ..utils.metrics import MetricAccumulator


def smoke_test_dataloaders():
    """Test DataLoader creation and basic iteration."""
    print("=== Testing DataLoader Creation ===")
    
    try:
        dg_train, dg_val, xbd_train, xbd_val = create_dataloaders(
            batch_size=2,
            num_workers=0,  # Use 0 workers for testing
            seed=42
        )
        
        print(f"[OK] DataLoaders created successfully")
        print(f"  DG train: {len(dg_train)} batches")
        print(f"  DG val: {len(dg_val)} batches")
        print(f"  xBD train: {len(xbd_train)} batches")
        print(f"  xBD val: {len(xbd_val)} batches")
        
        # Test loading one batch from each
        dg_batch = next(iter(dg_train))
        xbd_batch = next(iter(xbd_train))
        
        dg_images, dg_masks = dg_batch
        xbd_images, xbd_masks = xbd_batch
        
        # Verify shapes
        assert dg_images.shape[1] == 3, f"DeepGlobe should have 3 channels, got {dg_images.shape[1]}"
        assert xbd_images.shape[1] == 6, f"xBD should have 6 channels, got {xbd_images.shape[1]}"
        assert dg_images.shape[2] == 512 and dg_images.shape[3] == 512, \
            f"DeepGlobe image should be 512×512, got {dg_images.shape[2]}×{dg_images.shape[3]}"
        assert xbd_images.shape[2] == 512 and xbd_images.shape[3] == 512, \
            f"xBD image should be 512×512, got {xbd_images.shape[2]}×{xbd_images.shape[3]}"
        
        # Verify mask ranges
        assert dg_masks.min() >= 0 and dg_masks.max() <= 6, \
            f"DeepGlobe masks should be in [0..6], got [{dg_masks.min()}..{dg_masks.max()}]"
        assert xbd_masks.min() >= 0 and xbd_masks.max() <= 4, \
            f"xBD masks should be in [0..4], got [{xbd_masks.min()}..{xbd_masks.max()}]"
        
        print(f"[OK] Batch shapes correct")
        print(f"  DG: images {dg_images.shape}, masks {dg_masks.shape}")
        print(f"  xBD: images {xbd_images.shape}, masks {xbd_masks.shape}")
        
        return True
        
    except Exception as e:
        print(f"[FAIL] DataLoader test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def smoke_test_model_forward():
    """Test model forward pass with real data."""
    print("\n=== Testing Model Forward Pass ===")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        # Create DataLoaders
        dg_train, dg_val, xbd_train, xbd_val = create_dataloaders(
            batch_size=2,
            num_workers=0,
            seed=42
        )
        
        # Create model
        model = MultiTaskSegmentationModel(encoder_pretrained=False).to(device)
        model.eval()
        
        # Test DeepGlobe forward
        dg_batch = next(iter(dg_train))
        dg_images, dg_masks = dg_batch
        dg_images = dg_images.to(device)
        dg_masks = dg_masks.to(device)
        
        with torch.no_grad():
            dg_logits = model.forward('deepglobe', dg_images)
            assert dg_logits.shape == (dg_images.shape[0], 7, 512, 512), \
                f"DeepGlobe logits shape mismatch: {dg_logits.shape}"
            assert torch.isfinite(dg_logits).all(), "DeepGlobe logits contain NaN/Inf"
        
        print(f"[OK] DeepGlobe forward pass: {dg_logits.shape}")
        
        # Test xBD forward
        xbd_batch = next(iter(xbd_train))
        xbd_images, xbd_masks = xbd_batch
        xbd_images = xbd_images.to(device)
        xbd_masks = xbd_masks.to(device)
        
        with torch.no_grad():
            xbd_logits = model.forward('xbd', xbd_images)
            assert xbd_logits.shape == (xbd_images.shape[0], 5, 512, 512), \
                f"xBD logits shape mismatch: {xbd_logits.shape}"
            assert torch.isfinite(xbd_logits).all(), "xBD logits contain NaN/Inf"
        
        print(f"[OK] xBD forward pass: {xbd_logits.shape}")
        
        return True
        
    except Exception as e:
        print(f"[FAIL] Model forward test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def smoke_test_losses():
    """Test loss computation."""
    print("\n=== Testing Loss Functions ===")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        # Create DataLoaders
        dg_train, _, xbd_train, _ = create_dataloaders(
            batch_size=2,
            num_workers=0,
            seed=42
        )
        
        # Create model and loss functions
        model = MultiTaskSegmentationModel(encoder_pretrained=False).to(device)
        dg_loss_fn = DeepGlobeLoss()
        xbd_loss_fn = XBDLoss()
        
        model.eval()
        
        # Test DeepGlobe loss
        dg_batch = next(iter(dg_train))
        dg_images, dg_masks = dg_batch
        dg_images = dg_images.to(device)
        dg_masks = dg_masks.to(device)
        
        with torch.no_grad():
            dg_logits = model.forward('deepglobe', dg_images)
            dg_loss = dg_loss_fn(dg_logits, dg_masks)
            assert torch.isfinite(dg_loss), f"DeepGlobe loss is NaN/Inf: {dg_loss}"
            assert dg_loss.item() > 0, f"DeepGlobe loss should be positive, got {dg_loss.item()}"
        
        print(f"[OK] DeepGlobe loss: {dg_loss.item():.4f}")
        
        # Test xBD loss
        xbd_batch = next(iter(xbd_train))
        xbd_images, xbd_masks = xbd_batch
        xbd_images = xbd_images.to(device)
        xbd_masks = xbd_masks.to(device)
        
        with torch.no_grad():
            xbd_logits = model.forward('xbd', xbd_images)
            xbd_loss = xbd_loss_fn(xbd_logits, xbd_masks)
            assert torch.isfinite(xbd_loss), f"xBD loss is NaN/Inf: {xbd_loss}"
            assert xbd_loss.item() > 0, f"xBD loss should be positive, got {xbd_loss.item()}"
        
        print(f"[OK] xBD loss: {xbd_loss.item():.4f}")
        
        return True
        
    except Exception as e:
        print(f"[FAIL] Loss test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def smoke_test_metrics():
    """Test metrics computation."""
    print("\n=== Testing Metrics ===")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        # Create DataLoaders
        dg_train, _, xbd_train, _ = create_dataloaders(
            batch_size=2,
            num_workers=0,
            seed=42
        )
        
        # Create model and metric accumulators
        model = MultiTaskSegmentationModel(encoder_pretrained=False).to(device)
        dg_metrics = MetricAccumulator('deepglobe', num_classes=7, ignore_index=6)
        xbd_metrics = MetricAccumulator('xbd', num_classes=5, ignore_index=None)
        
        model.eval()
        
        # Test DeepGlobe metrics
        dg_batch = next(iter(dg_train))
        dg_images, dg_masks = dg_batch
        dg_images = dg_images.to(device)
        dg_masks = dg_masks.to(device)
        
        with torch.no_grad():
            dg_logits = model.forward('deepglobe', dg_images)
            dg_metrics.update(dg_logits, dg_masks)
        
        dg_results = dg_metrics.compute()
        assert 'mIoU' in dg_results, "DeepGlobe metrics missing 'mIoU'"
        assert 'iou_per_class' in dg_results, "DeepGlobe metrics missing 'iou_per_class'"
        assert len(dg_results['iou_per_class']) == 7, "DeepGlobe should have 7 class IoUs"
        
        print(f"[OK] DeepGlobe metrics: mIoU={dg_results['mIoU']:.4f}")
        
        # Test xBD metrics
        xbd_batch = next(iter(xbd_train))
        xbd_images, xbd_masks = xbd_batch
        xbd_images = xbd_images.to(device)
        xbd_masks = xbd_masks.to(device)
        
        with torch.no_grad():
            xbd_logits = model.forward('xbd', xbd_images)
            xbd_metrics.update(xbd_logits, xbd_masks)
        
        xbd_results = xbd_metrics.compute()
        assert 'iou_macro' in xbd_results, "xBD metrics missing 'iou_macro'"
        assert 'iou_destroyed' in xbd_results, "xBD metrics missing 'iou_destroyed'"
        assert 'iou_per_class' in xbd_results, "xBD metrics missing 'iou_per_class'"
        assert len(xbd_results['iou_per_class']) == 5, "xBD should have 5 class IoUs"
        
        print(f"[OK] xBD metrics: macro IoU={xbd_results['iou_macro']:.4f}, "
              f"IoU_destroyed={xbd_results['iou_destroyed']:.4f}")
        
        return True
        
    except Exception as e:
        print(f"[FAIL] Metrics test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def smoke_test_one_epoch():
    """Test that one epoch terminates correctly."""
    print("\n=== Testing One Epoch Termination ===")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        from .trainer import train_one_epoch
        from torch.optim import AdamW
        
        # Create DataLoaders
        dg_train, _, xbd_train, _ = create_dataloaders(
            batch_size=2,
            num_workers=0,
            seed=42
        )
        
        # Create model, optimizer, and loss functions
        model = MultiTaskSegmentationModel(encoder_pretrained=False).to(device)
        optimizer = AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        dg_loss_fn = DeepGlobeLoss()
        xbd_loss_fn = XBDLoss()
        
        # Test one epoch with limited steps
        train_metrics = train_one_epoch(
            model, dg_train, xbd_train, optimizer,
            dg_loss_fn, xbd_loss_fn, device,
            max_steps=10  # Just 10 steps for testing
        )
        
        assert 'steps' in train_metrics, "train_one_epoch should return 'steps'"
        assert train_metrics['steps'] == 10, f"Expected 10 steps, got {train_metrics['steps']}"
        assert 'dg_train_loss' in train_metrics, "Missing 'dg_train_loss'"
        assert 'xbd_train_loss' in train_metrics, "Missing 'xbd_train_loss'"
        assert torch.isfinite(torch.tensor(train_metrics['dg_train_loss'])), \
            "DeepGlobe loss is NaN/Inf"
        assert torch.isfinite(torch.tensor(train_metrics['xbd_train_loss'])), \
            "xBD loss is NaN/Inf"
        
        print(f"[OK] One epoch completed: {train_metrics['steps']} steps")
        print(f"  DG loss: {train_metrics['dg_train_loss']:.4f}")
        print(f"  xBD loss: {train_metrics['xbd_train_loss']:.4f}")
        
        return True
        
    except Exception as e:
        print(f"[FAIL] One epoch test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def run_all_smoke_tests():
    """Run all smoke tests."""
    print("=" * 70)
    print("End-to-End Smoke Tests for Multi-Task Training Pipeline")
    print("=" * 70)
    
    tests = [
        ("DataLoaders", smoke_test_dataloaders),
        ("Model Forward", smoke_test_model_forward),
        ("Losses", smoke_test_losses),
        ("Metrics", smoke_test_metrics),
        ("One Epoch", smoke_test_one_epoch),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n[FAIL] {test_name} test crashed: {e}")
            results.append((test_name, False))
    
    print("\n" + "=" * 70)
    print("Test Summary")
    print("=" * 70)
    
    all_passed = True
    for test_name, result in results:
        status = "[PASS]" if result else "[FAIL]"
        print(f"{status}: {test_name}")
        if not result:
            all_passed = False
    
    print("=" * 70)
    if all_passed:
        print("All smoke tests passed! [SUCCESS]")
    else:
        print("Some smoke tests failed. Please review errors above.")
    
    return all_passed


if __name__ == "__main__":
    run_all_smoke_tests()

