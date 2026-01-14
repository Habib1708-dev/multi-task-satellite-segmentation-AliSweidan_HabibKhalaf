# src/engine/trainer.py
"""Multi-task training loop with alternating batches."""

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from typing import Dict, Optional, Tuple
import os
from pathlib import Path
from tqdm import tqdm

from ..models.model import MultiTaskSegmentationModel
from ..losses.losses import DeepGlobeLoss, XBDLoss
from ..utils.metrics import MetricAccumulator


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def freeze_batchnorm(model: nn.Module) -> int:
    """Freeze BatchNorm layers to eval() mode while keeping rest of model in train().
    
    This is useful for small batch sizes where BatchNorm running statistics can be
    unstable. By freezing BatchNorm, we use stored statistics instead of updating
    them during training.
    
    Rationale: With small batch sizes (e.g., batch_size=2 on 8GB GPU), BatchNorm's
    running statistics become noisy and can hurt training stability. Freezing BN
    forces the model to use stored statistics (from pretrained weights or previous
    training), which is more stable for small batches.
    
    Note: This does NOT disable gradients for BatchNorm parameters. It only freezes
    the running statistics and uses stored statistics for normalization.
    
    Args:
        model: PyTorch model to freeze BatchNorm layers in
    
    Returns:
        Number of BatchNorm layers frozen
    """
    count = 0
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.eval()
            count += 1
    return count


def train_one_epoch(
    model: MultiTaskSegmentationModel,
    dg_train: DataLoader,
    xbd_train: DataLoader,
    optimizer: torch.optim.Optimizer,
    dg_loss_fn: nn.Module,
    xbd_loss_fn: nn.Module,
    device: torch.device,
    max_steps: Optional[int] = None
) -> Dict[str, float]:
    """Train for one epoch with alternating batches.
    
    Args:
        model: Multi-task segmentation model
        dg_train: DeepGlobe training DataLoader
        xbd_train: xBD training DataLoader
        optimizer: Optimizer
        dg_loss_fn: DeepGlobe loss function
        xbd_loss_fn: xBD loss function
        device: Device to train on
        max_steps: Maximum number of training steps. If None, uses default:
                   2 * min(len(dg_train), len(xbd_train)) for 1:1 alternating
    
    Returns:
        Dictionary with training losses
    """
    model.train()
    bn_count = freeze_batchnorm(model)  # Freeze BN for small batch sizes
    
    # Set default epoch length if not provided (1:1 alternating)
    if max_steps is None:
        max_steps = 2 * min(len(dg_train), len(xbd_train))
    
    dg_iter = iter(dg_train)
    xbd_iter = iter(xbd_train)
    
    dg_losses = []
    xbd_losses = []
    
    # Progress bar for training steps
    pbar = tqdm(range(max_steps), desc="Training", unit="step", ncols=100)
    
    for step in pbar:
        if step % 2 == 0:
            # Even step: DeepGlobe
            try:
                images, masks = next(dg_iter)
            except StopIteration:
                dg_iter = iter(dg_train)
                images, masks = next(dg_iter)
            
            images = images.to(device)
            masks = masks.to(device)
            
            # Forward
            logits = model.forward('deepglobe', images)
            loss = dg_loss_fn(logits, masks)
            
            # Check for NaN/Inf (hard error for pilot safety)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite DeepGlobe loss detected at step {step}: {loss.item()}. "
                    "This indicates a training instability (NaN/Inf). Check data, model, or loss function."
                )
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            dg_losses.append(loss.item())
            # Update progress bar with current loss
            avg_dg_loss = sum(dg_losses) / len(dg_losses)
            pbar.set_postfix({'DG_loss': f'{avg_dg_loss:.4f}', 'xBD_loss': '---'})
        
        else:
            # Odd step: xBD
            try:
                images, masks = next(xbd_iter)
            except StopIteration:
                xbd_iter = iter(xbd_train)
                images, masks = next(xbd_iter)
            
            images = images.to(device)
            masks = masks.to(device)
            
            # Forward
            logits = model.forward('xbd', images)
            loss = xbd_loss_fn(logits, masks)
            
            # Check for NaN/Inf (hard error for pilot safety)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite xBD loss detected at step {step}: {loss.item()}. "
                    "This indicates a training instability (NaN/Inf). Check data, model, or loss function."
                )
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            xbd_losses.append(loss.item())
            # Update progress bar with current loss
            avg_xbd_loss = sum(xbd_losses) / len(xbd_losses) if xbd_losses else 0.0
            avg_dg_loss = sum(dg_losses) / len(dg_losses) if dg_losses else 0.0
            pbar.set_postfix({'DG_loss': f'{avg_dg_loss:.4f}', 'xBD_loss': f'{avg_xbd_loss:.4f}'})
    
    pbar.close()
    return {
        'dg_train_loss': sum(dg_losses) / len(dg_losses) if dg_losses else 0.0,
        'xbd_train_loss': sum(xbd_losses) / len(xbd_losses) if xbd_losses else 0.0,
        'steps': max_steps,
        'bn_frozen_count': bn_count
    }


def validate(
    model: MultiTaskSegmentationModel,
    dg_val: DataLoader,
    xbd_val: DataLoader,
    device: torch.device
) -> Dict[str, float]:
    """Run validation for both tasks.
    
    Args:
        model: Multi-task segmentation model
        dg_val: DeepGlobe validation DataLoader
        xbd_val: xBD validation DataLoader
        device: Device to validate on
    
    Returns:
        Dictionary with validation metrics
    """
    model.eval()
    
    # CRITICAL: Fail fast if DeepGlobe validation DataLoader is empty
    assert len(dg_val) > 0, (
        f"DeepGlobe validation DataLoader is EMPTY (len={len(dg_val)})! "
        f"This will cause validation loop to never execute and mIoU=0.0. "
        f"Dataset length: {len(dg_val.dataset)}, Batch size: {dg_val.batch_size}"
    )
    
    print(f"\n[Validation] DeepGlobe val batches: {len(dg_val)}, Dataset samples: {len(dg_val.dataset)}")
    
    # Initialize metric accumulators
    dg_metrics = MetricAccumulator('deepglobe', num_classes=7, ignore_index=6)
    xbd_metrics = MetricAccumulator('xbd', num_classes=5, ignore_index=None)
    
    with torch.no_grad():
        # DeepGlobe validation
        dg_pbar = tqdm(dg_val, desc="Validating DG", unit="batch", leave=False, ncols=80)
        batch_count = 0
        for batch_idx, (images, masks) in enumerate(dg_pbar):
            batch_count += 1
            images = images.to(device)
            masks = masks.to(device)
            
            logits = model.forward('deepglobe', images)
            dg_metrics.update(logits, masks)
            
            # Debug instrumentation (only for first batch to avoid spam)
            if batch_idx == 0:
                # Check 1: Unique values in ground truth masks
                unique_gt = torch.unique(masks)
                print(f"\n[DEBUG DG] Batch 0 - Unique GT mask values: {unique_gt.tolist()}")
                
                # Check 2: Unique values in predictions (argmax)
                pred_dg = torch.argmax(logits, dim=1)
                unique_pred = torch.unique(pred_dg)
                print(f"[DEBUG DG] Batch 0 - Unique prediction values: {unique_pred.tolist()}")
                
                # Check 3: Percentage of ignore_index pixels
                total_pixels = masks.numel()
                ignore_pixels = (masks == 6).sum().item()
                ignore_percent = 100.0 * ignore_pixels / total_pixels
                print(f"[DEBUG DG] Batch 0 - Ignore pixels: {ignore_pixels}/{total_pixels} ({ignore_percent:.2f}%)")
                
                # Check 4: Invalid class IDs outside [0-6]
                invalid_mask = (masks < 0) | (masks > 6)
                invalid_count = invalid_mask.sum().item()
                if invalid_count > 0:
                    invalid_values = torch.unique(masks[invalid_mask])
                    print(f"[DEBUG DG] ⚠️ WARNING: {invalid_count} pixels with invalid class IDs: {invalid_values.tolist()}")
                else:
                    print(f"[DEBUG DG] ✓ All mask values in valid range [0-6]")
                
                # Check 5: Valid pixels after filtering ignore_index
                valid_mask = masks != 6
                valid_pixels = valid_mask.sum().item()
                print(f"[DEBUG DG] Valid pixels (after filtering ignore_index=6): {valid_pixels}/{total_pixels} ({100.0*valid_pixels/total_pixels:.2f}%)")
                
                # Check 6: Prediction distribution
                pred_counts = torch.bincount(pred_dg.flatten(), minlength=7)
                print(f"[DEBUG DG] Prediction distribution: {pred_counts.tolist()}")
        
        # Verify validation loop executed
        if batch_count == 0:
            raise RuntimeError(
                "DeepGlobe validation loop executed ZERO batches! "
                "This indicates the DataLoader is empty or broken. "
                f"DataLoader length: {len(dg_val)}, Dataset length: {len(dg_val.dataset)}"
            )
        
        print(f"[DEBUG DG] Validation loop processed {batch_count} batches")
        dg_pbar.close()
        
        # xBD validation
        xbd_pbar = tqdm(xbd_val, desc="Validating xBD", unit="batch", leave=False, ncols=80)
        for images, masks in xbd_pbar:
            images = images.to(device)
            masks = masks.to(device)
            
            logits = model.forward('xbd', images)
            xbd_metrics.update(logits, masks)
        xbd_pbar.close()
    
    # Compute metrics
    dg_results = dg_metrics.compute()
    xbd_results = xbd_metrics.compute()
    
    # Final debug checks for DeepGlobe
    cm_final = dg_metrics.confusion_matrix.get_confusion_matrix()
    print(f"\n[DEBUG DG FINAL] Total confusion matrix sum: {cm_final.sum().item()}")
    print(f"[DEBUG DG FINAL] Confusion matrix:\n{cm_final}")
    print(f"[DEBUG DG FINAL] Per-class IoU (before mean): {dg_metrics.confusion_matrix.compute_iou_per_class().tolist()}")
    
    return {
        'dg_mIoU': dg_results['mIoU'],
        'xbd_iou_destroyed': xbd_results['iou_destroyed'],
        'xbd_iou_macro': xbd_results['iou_macro'],
        **dg_results,
        **{f'xbd_{k}': v for k, v in xbd_results.items()}
    }


def train_multi_task(
    model: MultiTaskSegmentationModel,
    dg_train: DataLoader,
    dg_val: DataLoader,
    xbd_train: DataLoader,
    xbd_val: DataLoader,
    num_epochs: int,
    device: torch.device,
    checkpoint_dir: Path,
    seed: int = 42,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    max_steps_per_epoch: Optional[int] = None
) -> Dict[str, float]:
    """Main training loop for multi-task segmentation.
    
    Args:
        model: Multi-task segmentation model
        dg_train: DeepGlobe training DataLoader
        dg_val: DeepGlobe validation DataLoader
        xbd_train: xBD training DataLoader
        xbd_val: xBD validation DataLoader
        num_epochs: Number of training epochs
        device: Device to train on
        checkpoint_dir: Directory to save checkpoints
        seed: Random seed for reproducibility
        lr: Learning rate
        weight_decay: Weight decay
        max_steps_per_epoch: Maximum steps per epoch (None = full epoch)
    
    Returns:
        Dictionary with final best scores
    """
    # Set seed for reproducibility
    set_seed(seed)
    
    # Move model to device
    model = model.to(device)
    
    # Initialize loss functions with explicit defaults
    # DeepGlobe: CE + 0.5*Dice (Focal OFF by default)
    dg_loss_fn = DeepGlobeLoss(
        use_dice=True,
        dice_weight=0.5,
        use_focal=False,
        focal_weight=0.0
    )
    # xBD: CE + 0.5*Dice + 0.5*Focal (Focal ON for rare Destroyed class)
    xbd_loss_fn = XBDLoss(
        use_dice=True,
        dice_weight=0.5,
        use_focal=True,
        focal_weight=0.5,
        focal_gamma=2.0,
        focal_alpha=None
    )
    
    # Initialize optimizer
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # Initialize checkpoint manager
    checkpoint_manager = CheckpointManager(checkpoint_dir)
    
    # Training loop
    global_step = 0
    # Initialize to -1.0 to match CheckpointManager (ensures 0.0 metrics trigger first save)
    best_scores = {
        'dg_mIoU': -1.0,
        'xbd_iou_destroyed': -1.0,
        'combined': -1.0
    }
    
    # Log BN freeze status once at the start
    model.train()
    bn_count = freeze_batchnorm(model)
    print(f"BatchNorm frozen: {bn_count} layers set to eval()")
    
    for epoch in range(1, num_epochs + 1):
        print(f"\nEpoch {epoch}/{num_epochs}")
        
        # Train
        train_metrics = train_one_epoch(
            model, dg_train, xbd_train, optimizer,
            dg_loss_fn, xbd_loss_fn, device, max_steps_per_epoch
        )
        global_step += train_metrics.get('steps', 0)
        
        print(f"  Train - DG Loss: {train_metrics['dg_train_loss']:.4f}, "
              f"xBD Loss: {train_metrics['xbd_train_loss']:.4f}")
        
        # Validate
        val_metrics = validate(model, dg_val, xbd_val, device)
        
        print(f"  Val - DG mIoU: {val_metrics['dg_mIoU']:.4f}, "
              f"xBD IoU_destroyed: {val_metrics['xbd_iou_destroyed']:.4f}, "
              f"xBD macro IoU: {val_metrics['xbd_iou_macro']:.4f}")
        
        # Compute combined score
        combined_score = 0.5 * val_metrics['dg_mIoU'] + 0.5 * val_metrics['xbd_iou_macro']
        print(f"  Combined score: {combined_score:.4f}")
        
        # Update best scores BEFORE saving checkpoints (so checkpoint contains correct best_scores)
        if val_metrics['dg_mIoU'] > best_scores['dg_mIoU']:
            best_scores['dg_mIoU'] = val_metrics['dg_mIoU']
        if val_metrics['xbd_iou_destroyed'] > best_scores['xbd_iou_destroyed']:
            best_scores['xbd_iou_destroyed'] = val_metrics['xbd_iou_destroyed']
        if combined_score > best_scores['combined']:
            best_scores['combined'] = combined_score
        
        # Save checkpoints (with updated best_scores)
        checkpoint_manager.save_checkpoints(
            model, optimizer, epoch, global_step, val_metrics, best_scores
        )
    
    return best_scores


class CheckpointManager:
    """Manages checkpoint saving for 3 best checkpoints."""
    
    def __init__(self, checkpoint_dir: Path):
        """Initialize checkpoint manager.
        
        Args:
            checkpoint_dir: Directory to save checkpoints
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize to -1.0 so that 0.0 metrics trigger first checkpoint save
        # This ensures pilot runs always produce checkpoint files
        self.best_dg_miou = -1.0
        self.best_xbd_destroyed = -1.0
        self.best_combined = -1.0
    
    def save_checkpoints(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        global_step: int,
        val_metrics: Dict[str, float],
        best_scores: Dict[str, float]
    ):
        """Save checkpoints if new best scores are achieved.
        
        Args:
            model: Model to save
            optimizer: Optimizer to save
            epoch: Current epoch
            global_step: Current global step
            val_metrics: Current validation metrics
            best_scores: Dictionary tracking best scores
        """
        # Checkpoint 1: Best DeepGlobe mIoU
        if val_metrics['dg_mIoU'] > self.best_dg_miou:
            self.best_dg_miou = val_metrics['dg_mIoU']
            self._save_checkpoint(
                model, optimizer, epoch, global_step, val_metrics, best_scores,
                'best_dg_miou.pth', 'dg_mIoU'
            )
        
        # Checkpoint 2: Best xBD IoU_destroyed
        if val_metrics['xbd_iou_destroyed'] > self.best_xbd_destroyed:
            self.best_xbd_destroyed = val_metrics['xbd_iou_destroyed']
            self._save_checkpoint(
                model, optimizer, epoch, global_step, val_metrics, best_scores,
                'best_xbd_destroyed.pth', 'xbd_iou_destroyed'
            )
        
        # Checkpoint 3: Best combined score
        combined_score = 0.5 * val_metrics['dg_mIoU'] + 0.5 * val_metrics['xbd_iou_macro']
        if combined_score > self.best_combined:
            self.best_combined = combined_score
            self._save_checkpoint(
                model, optimizer, epoch, global_step, val_metrics, best_scores,
                'best_combined.pth', 'combined'
            )
    
    def _save_checkpoint(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        global_step: int,
        val_metrics: Dict[str, float],
        best_scores: Dict[str, float],
        filename: str,
        metric_name: str
    ):
        """Save a checkpoint file.
        
        Args:
            model: Model to save
            optimizer: Optimizer to save
            epoch: Current epoch
            global_step: Current global step
            val_metrics: Current validation metrics
            best_scores: Dictionary tracking best scores
            filename: Checkpoint filename
            metric_name: Name of metric being saved
        """
        checkpoint_path = self.checkpoint_dir / filename
        
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': epoch,
            'global_step': global_step,
            'best_scores': best_scores,
            'val_metrics': val_metrics,
            'metric_name': metric_name
        }
        
        torch.save(checkpoint, checkpoint_path)
        print(f"  Saved checkpoint: {filename} (metric: {metric_name})")

