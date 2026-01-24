"""
Verification script to check training setup:
1. Data splits are correct
2. Model configuration matches expected settings
3. Loss function configuration
"""

import sys
from pathlib import Path
import torch
import pandas as pd

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from configs.base_config import BASE_CONFIG
from src.data.indexing.splits import get_deepglobe_split, get_xbd_split, get_all_splits_summary
from src.data.dataloaders import create_dataloaders
from src.models.model import MultiTaskSegmentationModel
from src.losses.losses import create_loss_function, compute_dg_class_weights


def verify_data_splits():
    """Verify that data splits are correct."""
    print("=" * 80)
    print("VERIFYING DATA SPLITS")
    print("=" * 80)
    
    # Load splits
    print("\n[DeepGlobe Splits]")
    dg_train = get_deepglobe_split('train')
    dg_val = get_deepglobe_split('valid')
    print(f"  Train: {len(dg_train)} samples")
    print(f"  Validation: {len(dg_val)} samples")
    
    # Check for overlap
    train_paths = set(dg_train['file_path'].values)
    val_paths = set(dg_val['file_path'].values)
    overlap = train_paths.intersection(val_paths)
    if overlap:
        print(f"  [ERROR] Found {len(overlap)} overlapping files between train and val!")
        print(f"    First 5: {list(overlap)[:5]}")
        return False
    else:
        print("  [OK] No overlap between train and validation")
    
    print("\n[xBD Splits]")
    xbd_train = get_xbd_split('train')
    xbd_val = get_xbd_split('val')
    print(f"  Train (tier3): {len(xbd_train)} samples")
    print(f"  Validation (hold): {len(xbd_val)} samples")
    
    # Verify tier3 only for training
    if 'tier' in xbd_train.columns:
        unique_tiers = xbd_train['tier'].unique()
        if set(unique_tiers) != {"tier3"}:
            print(f"  [ERROR] Expected only tier3, but found: {set(unique_tiers)}")
            return False
        else:
            print("  [OK] Training uses tier3 only")
    
    # Check for overlap
    xbd_train_paths = set(xbd_train['file_path'].values)
    xbd_val_paths = set(xbd_val['file_path'].values)
    xbd_overlap = xbd_train_paths.intersection(xbd_val_paths)
    if xbd_overlap:
        print(f"  [ERROR] Found {len(xbd_overlap)} overlapping files between train and val!")
        print(f"    First 5: {list(xbd_overlap)[:5]}")
        return False
    else:
        print("  [OK] No overlap between train and validation")
    
    return True


def verify_model_config():
    """Verify model configuration matches expected settings."""
    print("\n" + "=" * 80)
    print("VERIFYING MODEL CONFIGURATION")
    print("=" * 80)
    
    encoder_type = BASE_CONFIG.get("encoder_type", "resnet50")
    decoder_type = BASE_CONFIG.get("decoder_type", "unet")
    num_classes_lc = BASE_CONFIG.get("num_classes_lc", 7)
    num_classes_dmg = BASE_CONFIG.get("num_classes_dmg", 5)
    
    print(f"\n[Model Architecture]")
    print(f"  Encoder: {encoder_type}")
    print(f"  Decoder: {decoder_type}")
    print(f"  DeepGlobe classes: {num_classes_lc}")
    print(f"  xBD classes: {num_classes_dmg}")
    
    # Create model
    model = MultiTaskSegmentationModel(
        encoder_pretrained=True,
        decoder_num_groups=32,
        encoder_type=encoder_type,
        decoder_type=decoder_type,
        fpn_channels=BASE_CONFIG.get("fpn_channels", 256)
    )
    
    # Test forward pass
    print("\n[Model Forward Pass Test]")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()
    
    # Test DeepGlobe forward
    dg_input = torch.randn(1, 3, 512, 512, device=device)
    with torch.no_grad():
        dg_logits = model.forward('deepglobe', dg_input)
        print(f"  DeepGlobe input: {dg_input.shape} -> logits: {dg_logits.shape}")
        if dg_logits.shape[1] != num_classes_lc:
            print(f"  [ERROR] Expected {num_classes_lc} classes, got {dg_logits.shape[1]}")
            return False
        if not torch.isfinite(dg_logits).all():
            print(f"  [ERROR] Non-finite values in DeepGlobe logits!")
            return False
    
    # Test xBD forward
    xbd_input = torch.randn(1, 6, 512, 512, device=device)
    with torch.no_grad():
        xbd_logits = model.forward('xbd', xbd_input)
        print(f"  xBD input: {xbd_input.shape} -> logits: {xbd_logits.shape}")
        if xbd_logits.shape[1] != num_classes_dmg:
            print(f"  [ERROR] Expected {num_classes_dmg} classes, got {xbd_logits.shape[1]}")
            return False
        if not torch.isfinite(xbd_logits).all():
            print(f"  [ERROR] Non-finite values in xBD logits!")
            return False
    
    print("  [OK] Model forward passes work correctly")
    return True


def verify_loss_config():
    """Verify loss function configuration."""
    print("\n" + "=" * 80)
    print("VERIFYING LOSS FUNCTION CONFIGURATION")
    print("=" * 80)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Check DeepGlobe loss
    print("\n[DeepGlobe Loss]")
    loss_type_lc = BASE_CONFIG.get("loss_type_lc", "ce_dice")
    use_advanced = BASE_CONFIG.get("use_advanced_losses", False)
    
    if use_advanced:
        actual_loss_type = "advanced"
        print(f"  Config loss_type_lc: {loss_type_lc}")
        print(f"  use_advanced_losses: {use_advanced} -> Using 'advanced' loss")
    else:
        actual_loss_type = loss_type_lc
        print(f"  Loss type: {actual_loss_type}")
    
    dg_loss_fn = create_loss_function("deepglobe", BASE_CONFIG, device)
    print(f"  Loss function type: {type(dg_loss_fn).__name__}")
    
    # Check class weights
    if hasattr(dg_loss_fn, 'ce_weight') and dg_loss_fn.ce_weight is not None:
        weights = dg_loss_fn.ce_weight
        print(f"  Class weights: {weights.tolist()}")
        if not torch.isfinite(weights).all():
            print(f"  [ERROR] Class weights contain NaN/Inf!")
            return False
        if weights[6].item() != 0.0:
            print(f"  [WARN] Class weight[6] (ignore_index) should be 0.0, got {weights[6].item()}")
    else:
        print("  No class weights (using uniform)")
    
    # Test loss computation
    print("\n[Loss Computation Test]")
    dg_logits = torch.randn(2, 7, 64, 64, device=device)
    dg_target = torch.randint(0, 7, (2, 64, 64), device=device)
    
    try:
        loss = dg_loss_fn(dg_logits, dg_target)
        print(f"  Loss value: {loss.item():.4f}")
        if not torch.isfinite(loss):
            print(f"  [ERROR] Loss is NaN/Inf!")
            return False
        print("  [OK] Loss computation works")
    except Exception as e:
        print(f"  [ERROR] Loss computation failed: {e}")
        return False
    
    # Check xBD loss
    print("\n[xBD Loss]")
    loss_type_dmg = BASE_CONFIG.get("loss_type_dmg", "ce_dice_focal")
    if use_advanced:
        actual_loss_type = "advanced"
        print(f"  Config loss_type_dmg: {loss_type_dmg}")
        print(f"  use_advanced_losses: {use_advanced} -> Using 'advanced' loss")
    else:
        actual_loss_type = loss_type_dmg
        print(f"  Loss type: {actual_loss_type}")
    
    xbd_loss_fn = create_loss_function("xbd", BASE_CONFIG, device)
    print(f"  Loss function type: {type(xbd_loss_fn).__name__}")
    
    # Test loss computation
    xbd_logits = torch.randn(2, 5, 64, 64, device=device)
    xbd_target = torch.randint(0, 5, (2, 64, 64), device=device)
    
    try:
        loss = xbd_loss_fn(xbd_logits, xbd_target)
        print(f"  Loss value: {loss.item():.4f}")
        if not torch.isfinite(loss):
            print(f"  [ERROR] Loss is NaN/Inf!")
            return False
        print("  [OK] Loss computation works")
    except Exception as e:
        print(f"  [ERROR] Loss computation failed: {e}")
        return False
    
    return True


def verify_training_config():
    """Verify training configuration."""
    print("\n" + "=" * 80)
    print("VERIFYING TRAINING CONFIGURATION")
    print("=" * 80)
    
    print(f"\n[Optimizer]")
    print(f"  Type: {BASE_CONFIG['optimizer']['type']}")
    print(f"  Learning rate: {BASE_CONFIG['optimizer']['lr']}")
    print(f"  Weight decay: {BASE_CONFIG['optimizer']['weight_decay']}")
    
    print(f"\n[Training Settings]")
    print(f"  Max grad norm: {BASE_CONFIG['training']['max_grad_norm']}")
    print(f"  AMP enabled: {BASE_CONFIG['amp']['enabled']}")
    print(f"  Curriculum learning: {BASE_CONFIG.get('use_curriculum', False)}")
    print(f"  Warmup epochs: {BASE_CONFIG.get('warmup_epochs', 0)}")
    
    print(f"\n[Uncertainty MTL]")
    print(f"  Enabled: {BASE_CONFIG['uncertainty_mtl']['enabled']}")
    
    print(f"\n[OHEM]")
    print(f"  Enabled: {BASE_CONFIG['ohem']['enabled']}")
    
    # Check learning rate is reasonable
    lr = BASE_CONFIG['optimizer']['lr']
    if lr > 1e-2:
        print(f"  [WARN] Learning rate {lr} is quite high, may cause instability")
    elif lr < 1e-5:
        print(f"  [WARN] Learning rate {lr} is very low, training may be slow")
    else:
        print(f"  [OK] Learning rate {lr} is reasonable")
    
    return True


def main():
    """Run all verification checks."""
    print("\n" + "=" * 80)
    print("TRAINING SETUP VERIFICATION")
    print("=" * 80)
    
    all_passed = True
    
    # Run checks
    if not verify_data_splits():
        all_passed = False
    
    if not verify_model_config():
        all_passed = False
    
    if not verify_loss_config():
        all_passed = False
    
    if not verify_training_config():
        all_passed = False
    
    # Summary
    print("\n" + "=" * 80)
    if all_passed:
        print("VERIFICATION PASSED - All checks OK")
    else:
        print("VERIFICATION FAILED - Some checks failed (see errors above)")
    print("=" * 80)
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
