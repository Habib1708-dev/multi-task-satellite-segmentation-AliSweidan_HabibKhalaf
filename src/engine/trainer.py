# src/engine/trainer.py
"""Multi-task training loop with alternating batches."""

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from typing import Dict, Optional, Tuple, Any
import os
import time
from pathlib import Path
from tqdm import tqdm

from ..models.model import MultiTaskSegmentationModel
from ..losses.losses import DeepGlobeLoss, XBDLoss, UncertaintyWeightedMTL, create_loss_function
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


def train_one_epoch_dg_only(
    model: MultiTaskSegmentationModel,
    dg_train: DataLoader,
    optimizer: torch.optim.Optimizer,
    dg_loss_fn: nn.Module,
    device: torch.device,
    max_steps: Optional[int] = None,
    max_grad_norm: Optional[float] = None,
    scaler: Optional[Any] = None
) -> Dict[str, float]:
    """Train for one epoch with DeepGlobe-only batches (warm-up stage).

    Args:
        model: Multi-task segmentation model
        dg_train: DeepGlobe training DataLoader
        optimizer: Optimizer
        dg_loss_fn: DeepGlobe loss function
        device: Device to train on
        max_steps: Maximum number of training steps. If None, uses len(dg_train)
        max_grad_norm: Maximum gradient norm for clipping (None to disable)
        scaler: GradScaler for AMP (None to disable)

    Returns:
        Dictionary with training losses
    """
    model.train()
    bn_count = freeze_batchnorm(model)  # Freeze BN for small batch sizes
    
    # Set default epoch length if not provided
    if max_steps is None:
        max_steps = len(dg_train)
    
    dg_iter = iter(dg_train)
    dg_losses = []
    
    # Progress bar for training steps
    pbar = tqdm(range(max_steps), desc="Training (DG-only)", unit="step", ncols=100)
    
    # Check if OHEM is enabled
    dg_ohem = getattr(dg_train, 'ohem_sampler', None)
    
    # Initialize GPU memory tracking
    total_memory = None
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        initial_memory = torch.cuda.memory_allocated() / 1024**3
        total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"  [GPU Memory] Initial: {initial_memory:.2f}GB / {total_memory:.2f}GB")
    
    for step in pbar:
        step_start = time.time()
        
        # 1. Data Loading
        data_start = time.time()
        try:
            batch_data = next(dg_iter)
        except StopIteration:
            dg_iter = iter(dg_train)
            batch_data = next(dg_iter)
        data_time = time.time() - data_start
        
        # Handle both (images, masks) and (images, masks, indices) formats
        if len(batch_data) == 3:
            images, masks, indices = batch_data
        else:
            images, masks = batch_data
            indices = None
        
        # 2. Data Transfer to GPU
        transfer_start = time.time()
        images = images.to(device)
        masks = masks.to(device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        transfer_time = time.time() - transfer_start

        optimizer.zero_grad()

        # 3. Forward Pass
        forward_start = time.time()
        if scaler is not None:
            with torch.amp.autocast('cuda'):
                logits = model.forward('deepglobe', images)
                loss = dg_loss_fn(logits, masks)
        else:
            logits = model.forward('deepglobe', images)
            loss = dg_loss_fn(logits, masks)
        
        # Synchronize GPU before timing
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        forward_time = time.time() - forward_start

        # Check for NaN/Inf (hard error for pilot safety)
        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite DeepGlobe loss detected at step {step}: {loss.item()}. "
                "This indicates a training instability (NaN/Inf). Check data, model, or loss function."
            )

        # 4. Backward Pass
        backward_start = time.time()
        if scaler is not None:
            scaler.scale(loss).backward()
            # Unscale gradients before clipping
            if max_grad_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
        
        # Synchronize GPU before timing
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        backward_time = time.time() - backward_start
        
        # 5. OHEM Update
        ohem_start = time.time()
        dg_losses.append(loss.item())
        if dg_ohem is not None and indices is not None:
            dg_ohem.update_losses(indices, [loss.item()])
        ohem_time = time.time() - ohem_start
        
        total_time = time.time() - step_start
        
        # Print detailed breakdown for every step
        print(f"\n  [Timing Breakdown] Step {step}:")
        print(f"    Total: {total_time:.2f}s")
        print(f"    - Data Loading: {data_time:.2f}s ({data_time/total_time*100:.1f}%)")
        print(f"    - Data Transfer: {transfer_time:.2f}s ({transfer_time/total_time*100:.1f}%)")
        print(f"    - Forward Pass: {forward_time:.2f}s ({forward_time/total_time*100:.1f}%)")
        print(f"    - Backward Pass: {backward_time:.2f}s ({backward_time/total_time*100:.1f}%)")
        print(f"    - OHEM Update: {ohem_time:.3f}s ({ohem_time/total_time*100:.1f}%)")

        if torch.cuda.is_available() and total_memory is not None:
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            peak_allocated = torch.cuda.max_memory_allocated() / 1024**3
            utilization_pct = (allocated / total_memory * 100) if total_memory > 0 else 0
            print(f"  [GPU Memory] Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB, "
                  f"Peak: {peak_allocated:.2f}GB ({utilization_pct:.1f}% utilization)")
        
        # Update progress bar with current loss
        avg_dg_loss = sum(dg_losses) / len(dg_losses)
        pbar.set_postfix({'DG_loss': f'{avg_dg_loss:.4f}'})
    
    pbar.close()
    return {
        'dg_train_loss': sum(dg_losses) / len(dg_losses) if dg_losses else 0.0,
        'steps': max_steps,
        'bn_frozen_count': bn_count
    }


def train_one_epoch(
    model: MultiTaskSegmentationModel,
    dg_train: DataLoader,
    xbd_train: DataLoader,
    optimizer: torch.optim.Optimizer,
    dg_loss_fn: nn.Module,
    xbd_loss_fn: nn.Module,
    device: torch.device,
    max_steps: Optional[int] = None,
    max_grad_norm: Optional[float] = None,
    scaler: Optional[Any] = None,
    uncertainty_mtl: Optional[Any] = None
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
        max_grad_norm: Maximum gradient norm for clipping (None to disable)
        scaler: GradScaler for AMP (None to disable)
        uncertainty_mtl: Uncertainty-weighted MTL module (None to disable)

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
    mtl_weights_info = {}  # Track uncertainty MTL weights
    
    # Check if OHEM is enabled
    dg_ohem = getattr(dg_train, 'ohem_sampler', None)
    xbd_ohem = getattr(xbd_train, 'ohem_sampler', None)

    # Progress bar for training steps
    pbar = tqdm(range(max_steps), desc="Training", unit="step", ncols=100)
    
    for step in pbar:
        if step % 2 == 0:
            # Even step: DeepGlobe
            try:
                batch_data = next(dg_iter)
            except StopIteration:
                dg_iter = iter(dg_train)
                batch_data = next(dg_iter)
            
            # Handle both (images, masks) and (images, masks, indices) formats
            if len(batch_data) == 3:
                images, masks, indices = batch_data
            else:
                images, masks = batch_data
                indices = None
            
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()

            # Forward with optional AMP (PyTorch 2.9+ API)
            if scaler is not None:
                with torch.amp.autocast('cuda'):
                    logits = model.forward('deepglobe', images)
                    dg_loss = dg_loss_fn(logits, masks)
                    
                    # Apply uncertainty weighting if enabled
                    if uncertainty_mtl is not None:
                        # Precision = 1 / sigma^2 = exp(-log_var)
                        precision = torch.exp(-uncertainty_mtl.log_vars[0])
                        # Weighted loss: precision * loss + 0.5 * log_var (regularization term)
                        loss = precision * dg_loss + 0.5 * uncertainty_mtl.log_vars[0]
                    else:
                        loss = dg_loss
            else:
                logits = model.forward('deepglobe', images)
                dg_loss = dg_loss_fn(logits, masks)
                
                # Apply uncertainty weighting if enabled
                if uncertainty_mtl is not None:
                    precision = torch.exp(-uncertainty_mtl.log_vars[0])
                    loss = precision * dg_loss + 0.5 * uncertainty_mtl.log_vars[0]
                else:
                    loss = dg_loss

            # Check for NaN/Inf (hard error for pilot safety)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite DeepGlobe loss detected at step {step}: {loss.item()}. "
                    "This indicates a training instability (NaN/Inf). Check data, model, or loss function."
                )

            # Backward with optional AMP scaling
            if scaler is not None:
                scaler.scale(loss).backward()
                if max_grad_norm is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
            
            dg_losses.append(loss.item())
            
            # Update OHEM sampler with loss feedback
            if dg_ohem is not None and indices is not None:
                dg_ohem.update_losses(indices, [loss.item()])
            
            # Update progress bar with current loss
            avg_dg_loss = sum(dg_losses) / len(dg_losses)
            pbar.set_postfix({'DG_loss': f'{avg_dg_loss:.4f}', 'xBD_loss': '---'})
        
        else:
            # Odd step: xBD
            try:
                batch_data = next(xbd_iter)
            except StopIteration:
                xbd_iter = iter(xbd_train)
                batch_data = next(xbd_iter)
            
            # Handle both (images, masks) and (images, masks, indices) formats
            if len(batch_data) == 3:
                images, masks, indices = batch_data
            else:
                images, masks = batch_data
                indices = None
            
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()

            # Forward with optional AMP (PyTorch 2.9+ API)
            if scaler is not None:
                with torch.amp.autocast('cuda'):
                    logits = model.forward('xbd', images)
                    xbd_loss = xbd_loss_fn(logits, masks)
                    
                    # Apply uncertainty weighting if enabled
                    if uncertainty_mtl is not None:
                        # Precision = 1 / sigma^2 = exp(-log_var)
                        precision = torch.exp(-uncertainty_mtl.log_vars[1])
                        # Weighted loss: precision * loss + 0.5 * log_var (regularization term)
                        loss = precision * xbd_loss + 0.5 * uncertainty_mtl.log_vars[1]
                    else:
                        loss = xbd_loss
            else:
                logits = model.forward('xbd', images)
                xbd_loss = xbd_loss_fn(logits, masks)
                
                # Apply uncertainty weighting if enabled
                if uncertainty_mtl is not None:
                    precision = torch.exp(-uncertainty_mtl.log_vars[1])
                    loss = precision * xbd_loss + 0.5 * uncertainty_mtl.log_vars[1]
                else:
                    loss = xbd_loss

            # Check for NaN/Inf (hard error for pilot safety)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite xBD loss detected at step {step}: {loss.item()}. "
                    "This indicates a training instability (NaN/Inf). Check data, model, or loss function."
                )

            # Backward with optional AMP scaling
            if scaler is not None:
                scaler.scale(loss).backward()
                if max_grad_norm is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
            
            xbd_losses.append(loss.item())
            
            # Update OHEM sampler with loss feedback
            if xbd_ohem is not None and indices is not None:
                xbd_ohem.update_losses(indices, [loss.item()])
            
            # Update progress bar with current loss
            avg_xbd_loss = sum(xbd_losses) / len(xbd_losses) if xbd_losses else 0.0
            avg_dg_loss = sum(dg_losses) / len(dg_losses) if dg_losses else 0.0
            pbar.set_postfix({'DG_loss': f'{avg_dg_loss:.4f}', 'xBD_loss': f'{avg_xbd_loss:.4f}'})
    
    pbar.close()

    # Get final MTL weights if using uncertainty weighting
    if uncertainty_mtl is not None:
        weights = uncertainty_mtl.get_task_weights()
        mtl_weights_info = {
            'task_dg_weight': weights[0],
            'task_xbd_weight': weights[1],
        }

    result = {
        'dg_train_loss': sum(dg_losses) / len(dg_losses) if dg_losses else 0.0,
        'xbd_train_loss': sum(xbd_losses) / len(xbd_losses) if xbd_losses else 0.0,
        'steps': max_steps,
        'bn_frozen_count': bn_count
    }
    result.update(mtl_weights_info)
    return result


def validate(
    model: MultiTaskSegmentationModel,
    dg_val: DataLoader,
    xbd_val: DataLoader,
    device: torch.device,
    run_xbd: bool = True,
    max_val_steps: Optional[int] = None,
    dg_loss_fn: Optional[nn.Module] = None,
    xbd_loss_fn: Optional[nn.Module] = None
) -> Dict[str, float]:
    """Run validation for both tasks (or DG-only if run_xbd=False).

    Args:
        model: Multi-task segmentation model
        dg_val: DeepGlobe validation DataLoader
        xbd_val: xBD validation DataLoader
        device: Device to validate on
        run_xbd: Whether to run xBD validation (default: True)
        max_val_steps: Maximum number of validation batches per dataset (None = full validation)
        dg_loss_fn: Optional DeepGlobe loss function for computing validation loss
        xbd_loss_fn: Optional xBD loss function for computing validation loss

    Returns:
        Dictionary with validation metrics including losses if loss functions provided
    """
    model.eval()
    
    # CRITICAL: Fail fast if DeepGlobe validation DataLoader is empty
    assert len(dg_val) > 0, (
        f"DeepGlobe validation DataLoader is EMPTY (len={len(dg_val)})! "
        f"This will cause validation loop to never execute and mIoU=0.0. "
        f"Dataset length: {len(dg_val.dataset)}, Batch size: {dg_val.batch_size}"
    )
    
    # Determine actual validation batches (limited by max_val_steps)
    actual_dg_batches = min(len(dg_val), max_val_steps) if max_val_steps is not None else len(dg_val)
    
    if run_xbd:
        actual_xbd_batches = min(len(xbd_val), max_val_steps) if max_val_steps is not None else len(xbd_val)
        print(f"\n[Validation] DeepGlobe val batches: {actual_dg_batches}/{len(dg_val)} (limited), Dataset samples: {len(dg_val.dataset)}")
        print(f"[Validation] xBD val batches: {actual_xbd_batches}/{len(xbd_val)} (limited), Dataset samples: {len(xbd_val.dataset)}")
    else:
        print(f"\n[Validation (DG-only)] DeepGlobe val batches: {actual_dg_batches}/{len(dg_val)} (limited), Dataset samples: {len(dg_val.dataset)}")
    
    # Initialize metric accumulators
    dg_metrics = MetricAccumulator('deepglobe', num_classes=7, ignore_index=6)
    if run_xbd:
        xbd_metrics = MetricAccumulator('xbd', num_classes=5, ignore_index=None)
    
    # Initialize loss accumulators for validation losses
    dg_val_losses = []
    xbd_val_losses = []
    
    with torch.no_grad():
        # DeepGlobe validation
        # Limit progress bar to actual batches if max_val_steps is set
        dg_iter = iter(dg_val)
        dg_pbar = tqdm(range(actual_dg_batches), desc="Validating DG", unit="batch", leave=False, ncols=80)
        batch_count = 0
        for batch_idx in dg_pbar:
            batch_count += 1
            
            # Get next batch
            try:
                batch_data = next(dg_iter)
            except StopIteration:
                break
            
            # Handle both (images, masks) and (images, masks, indices) formats
            if len(batch_data) == 3:
                images, masks, _ = batch_data  # Ignore indices in validation
            else:
                images, masks = batch_data
            
            images = images.to(device)
            masks = masks.to(device)

            logits = model.forward('deepglobe', images)
            
            # Compute validation loss if loss function provided
            if dg_loss_fn is not None:
                val_loss = dg_loss_fn(logits, masks)
                dg_val_losses.append(val_loss.item())
            
            # CRITICAL: Check if batch has any valid pixels after filtering ignore_index
            valid_mask = masks != 6
            valid_pixels = valid_mask.sum().item()
            total_pixels = masks.numel()
            
            if valid_pixels == 0:
                # Get sample paths for debugging
                batch_indices = list(range(batch_idx * dg_val.batch_size, 
                                          min((batch_idx + 1) * dg_val.batch_size, len(dg_val.dataset))))
                sample_paths = []
                for i in batch_indices:
                    if i < len(dg_val.dataset.metadata_df):
                        row = dg_val.dataset.metadata_df.iloc[i]
                        sample_paths.append(str(Path(row['mask_path'])))
                
                raise RuntimeError(
                    f"CRITICAL ERROR: Batch {batch_idx} has ZERO valid pixels after filtering ignore_index=6! "
                    f"This will cause confusion matrix sum = 0 and mIoU = 0.0. "
                    f"Total pixels: {total_pixels}, Valid pixels: {valid_pixels}. "
                    f"Unique mask values: {torch.unique(masks).tolist()}. "
                    f"Sample mask paths: {sample_paths[:3]}"
                )
            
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
                    print(f"[DEBUG DG] WARNING: {invalid_count} pixels with invalid class IDs: {invalid_values.tolist()}")
                else:
                    print(f"[DEBUG DG] All mask values in valid range [0-6]")
                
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
        
        # xBD validation (only if run_xbd=True)
        if run_xbd:
            # Limit progress bar to actual batches if max_val_steps is set
            xbd_iter = iter(xbd_val)
            xbd_pbar = tqdm(range(actual_xbd_batches), desc="Validating xBD", unit="batch", leave=False, ncols=80)
            xbd_batch_count = 0
            for _ in xbd_pbar:
                xbd_batch_count += 1
                
                # Get next batch
                try:
                    batch_data = next(xbd_iter)
                except StopIteration:
                    break
                
                # Handle both (images, masks) and (images, masks, indices) formats
                if len(batch_data) == 3:
                    images, masks, indices = batch_data
                else:
                    images, masks = batch_data
                    indices = None
                
                images = images.to(device)
                masks = masks.to(device)

                logits = model.forward('xbd', images)
                
                # Compute validation loss if loss function provided
                if xbd_loss_fn is not None:
                    val_loss = xbd_loss_fn(logits, masks)
                    xbd_val_losses.append(val_loss.item())
                
                xbd_metrics.update(logits, masks)
            xbd_pbar.close()
    
    # Compute metrics
    dg_results = dg_metrics.compute()
    
    # Compute average validation losses
    if dg_val_losses:
        dg_results['loss'] = sum(dg_val_losses) / len(dg_val_losses)
    
    if run_xbd:
        xbd_results = xbd_metrics.compute()
        
        # Compute average validation loss for xBD
        if xbd_val_losses:
            xbd_results['loss'] = sum(xbd_val_losses) / len(xbd_val_losses)
        
        # Final debug checks for DeepGlobe
        cm_final = dg_metrics.confusion_matrix.get_confusion_matrix()
        print(f"\n[DEBUG DG FINAL] Total confusion matrix sum: {cm_final.sum().item()}")
        print(f"[DEBUG DG FINAL] Confusion matrix:\n{cm_final}")
        print(f"[DEBUG DG FINAL] Per-class IoU (before mean): {dg_metrics.confusion_matrix.compute_iou_per_class().tolist()}")
        
        return {
            'dg_mIoU': dg_results['mIoU'],
            'dg_loss': dg_results.get('loss', None),
            'xbd_iou_destroyed': xbd_results['iou_destroyed'],
            'xbd_iou_macro': xbd_results['iou_macro'],
            'xbd_loss': xbd_results.get('loss', None),
            **dg_results,
            **{f'xbd_{k}': v for k, v in xbd_results.items()}
        }
    else:
        # DG-only mode (warm-up stage)
        return {
            'dg_mIoU': dg_results['mIoU'],
            'dg_loss': dg_results.get('loss', None),
            **dg_results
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
    max_steps_per_epoch: Optional[int] = None,
    use_curriculum: bool = True,
    warmup_epochs: int = 2,
    warmup_steps_per_epoch: Optional[int] = None,
    validate_xbd_during_warmup: bool = False,
    save_combined_during_warmup: bool = False,
    dg_class_weights: Optional[torch.Tensor] = None,
    # New parameters for enhanced training
    max_grad_norm: Optional[float] = None,
    use_amp: bool = False,
    scheduler: Optional[Any] = None,
    early_stopping: Optional[Any] = None,
    logger: Optional[Any] = None,
    max_val_steps: Optional[int] = None,
    # Config for advanced loss functions
    config: Optional[Dict[str, Any]] = None,
    # Pre-created loss functions (if provided, overrides config-based creation)
    dg_loss_fn: Optional[nn.Module] = None,
    xbd_loss_fn: Optional[nn.Module] = None,
    # Uncertainty-weighted MTL
    uncertainty_mtl: Optional[UncertaintyWeightedMTL] = None,
) -> Dict[str, float]:
    """Main training loop for multi-task segmentation with optional curriculum training.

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
        use_curriculum: Enable two-stage curriculum training
        warmup_epochs: Number of warm-up epochs (Stage A: DG-only)
        warmup_steps_per_epoch: Optional override for DG-only epoch length
        validate_xbd_during_warmup: Run xBD validation during warm-up
        save_combined_during_warmup: Save combined checkpoint during warm-up
        dg_class_weights: Pre-computed class weights tensor for DeepGlobe CE loss
        max_grad_norm: Maximum gradient norm for clipping (None to disable)
        use_amp: Enable Automatic Mixed Precision training
        scheduler: Learning rate scheduler instance (optional)
        early_stopping: Early stopping instance (optional)
        logger: Training logger instance (optional)
        max_val_steps: Maximum validation steps per dataset (None = full validation)
        config: Configuration dictionary for loss function creation
        dg_loss_fn: Pre-created DeepGlobe loss function (overrides config)
        xbd_loss_fn: Pre-created xBD loss function (overrides config)
        uncertainty_mtl: Uncertainty-weighted MTL module for learnable task balancing

    Returns:
        Dictionary with final best scores
    """
    # Set seed for reproducibility
    set_seed(seed)

    # Move model to device
    model = model.to(device)

    # Initialize loss functions
    # Priority: pre-created loss_fn > config-based creation > defaults
    if dg_loss_fn is None:
        if config is not None:
            # Create from config using factory
            dg_loss_fn = create_loss_function("deepglobe", config, device)
            print(f"DeepGlobe loss: {config.get('loss_type_lc', 'ce_dice')}")
        else:
            # Default: CE + 0.5*Dice (Focal OFF by default), with optional class weights
            dg_loss_fn = DeepGlobeLoss(
                use_dice=True,
                dice_weight=0.5,
                use_focal=False,
                focal_weight=0.0,
                dg_use_class_weights=(dg_class_weights is not None),
                dg_class_weights=dg_class_weights
            )
            # Print class weights if used
            if dg_class_weights is not None:
                print(f"\nDG CE class weights: {dg_class_weights.tolist()}")
    else:
        print("Using pre-created DeepGlobe loss function")

    if xbd_loss_fn is None:
        if config is not None:
            # Create from config using factory
            xbd_loss_fn = create_loss_function("xbd", config, device)
            print(f"xBD loss: {config.get('loss_type_dmg', 'ce_dice_focal')}")
        else:
            # Default: CE + 0.5*Dice + 0.5*Focal (Focal ON for rare Destroyed class)
            xbd_loss_fn = XBDLoss(
                use_dice=True,
                dice_weight=0.5,
                use_focal=True,
                focal_weight=0.5,
                focal_gamma=2.0,
                focal_alpha=None
            )
    else:
        print("Using pre-created xBD loss function")

    # Setup uncertainty-weighted MTL if provided
    if uncertainty_mtl is not None:
        uncertainty_mtl = uncertainty_mtl.to(device)
        print(f"Uncertainty-weighted MTL: Enabled (learnable task weights)")
    
    # Initialize optimizer
    # Include uncertainty_mtl parameters if using learnable task weights
    if uncertainty_mtl is not None:
        # Combine model and uncertainty_mtl parameters
        all_params = list(model.parameters()) + list(uncertainty_mtl.parameters())
        optimizer = AdamW(all_params, lr=lr, weight_decay=weight_decay)
        print(f"Optimizer includes {len(list(uncertainty_mtl.parameters()))} uncertainty MTL parameters")
    else:
        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Initialize GradScaler for AMP (PyTorch 2.9+ API)
    scaler = None
    if use_amp:
        scaler = torch.amp.GradScaler('cuda')
        print(f"Mixed Precision (AMP): Enabled")

    # Print gradient clipping status
    if max_grad_norm is not None:
        print(f"Gradient Clipping: Enabled (max_norm={max_grad_norm})")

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
        is_warmup = use_curriculum and epoch <= warmup_epochs
        
        if is_warmup:
            print(f"\n[Stage A warmup] Epoch {epoch}/{num_epochs}")
            
            # Stage A: DeepGlobe-only training
            # If warmup_steps_per_epoch is None but max_steps_per_epoch is set, use it for warmup
            warmup_max_steps = warmup_steps_per_epoch
            if warmup_max_steps is None and max_steps_per_epoch is not None:
                warmup_max_steps = max_steps_per_epoch
            train_metrics = train_one_epoch_dg_only(
                model, dg_train, optimizer,
                dg_loss_fn, device, warmup_max_steps,
                max_grad_norm, scaler
            )
            global_step += train_metrics.get('steps', 0)

            print(f"  Train - DG Loss: {train_metrics['dg_train_loss']:.4f}")

            # Log training loss
            if logger is not None:
                logger.log_scalar("train/deepglobe/loss", train_metrics['dg_train_loss'], epoch)
                # Log learning rate during warmup too
                current_lr = optimizer.param_groups[0]['lr']
                logger.log_learning_rate(current_lr, epoch)

            # Validate (DG-only or full if validate_xbd_during_warmup=True)
            if validate_xbd_during_warmup:
                val_metrics = validate(model, dg_val, xbd_val, device, run_xbd=True, 
                                     max_val_steps=max_val_steps, dg_loss_fn=dg_loss_fn, 
                                     xbd_loss_fn=xbd_loss_fn)
                print(f"  Val - DG mIoU: {val_metrics['dg_mIoU']:.4f}, "
                      f"xBD IoU_destroyed: {val_metrics.get('xbd_iou_destroyed', -1.0):.4f}, "
                      f"xBD macro IoU: {val_metrics.get('xbd_iou_macro', -1.0):.4f}")
            else:
                val_metrics = validate(model, dg_val, xbd_val, device, run_xbd=False, 
                                      max_val_steps=max_val_steps, dg_loss_fn=dg_loss_fn)
                print(f"  Val - DG mIoU: {val_metrics['dg_mIoU']:.4f}")
            
            # Log validation loss during warmup if available
            if logger is not None:
                if 'dg_loss' in val_metrics and val_metrics['dg_loss'] is not None:
                    logger.log_scalar("val/deepglobe/loss", val_metrics['dg_loss'], epoch)
                if validate_xbd_during_warmup and 'xbd_loss' in val_metrics and val_metrics['xbd_loss'] is not None:
                    logger.log_scalar("val/xbd/loss", val_metrics['xbd_loss'], epoch)
            
            # Update best scores
            if val_metrics['dg_mIoU'] > best_scores['dg_mIoU']:
                best_scores['dg_mIoU'] = val_metrics['dg_mIoU']
            
            if validate_xbd_during_warmup:
                if 'xbd_iou_destroyed' in val_metrics and val_metrics['xbd_iou_destroyed'] > best_scores['xbd_iou_destroyed']:
                    best_scores['xbd_iou_destroyed'] = val_metrics['xbd_iou_destroyed']
                if 'xbd_iou_macro' in val_metrics:
                    combined_score = 0.5 * val_metrics['dg_mIoU'] + 0.5 * val_metrics['xbd_iou_macro']
                    if save_combined_during_warmup and combined_score > best_scores['combined']:
                        best_scores['combined'] = combined_score
            
            # Save checkpoints (with warm-up awareness)
            checkpoint_manager.save_checkpoints(
                model, optimizer, epoch, global_step, val_metrics, best_scores,
                is_warmup=True,
                validate_xbd_during_warmup=validate_xbd_during_warmup,
                save_combined_during_warmup=save_combined_during_warmup
            )
        else:
            print(f"\n[Stage B multi-task] Epoch {epoch}/{num_epochs}")
            
            # Stage B: Multi-task alternating training
            train_metrics = train_one_epoch(
                model, dg_train, xbd_train, optimizer,
                dg_loss_fn, xbd_loss_fn, device, max_steps_per_epoch,
                max_grad_norm, scaler, uncertainty_mtl
            )
            global_step += train_metrics.get('steps', 0)

            print(f"  Train - DG Loss: {train_metrics['dg_train_loss']:.4f}, "
                  f"xBD Loss: {train_metrics['xbd_train_loss']:.4f}")

            # Log uncertainty MTL weights if using
            if uncertainty_mtl is not None:
                dg_w = train_metrics.get('task_dg_weight', 1.0)
                xbd_w = train_metrics.get('task_xbd_weight', 1.0)
                print(f"  MTL weights - DG: {dg_w:.4f}, xBD: {xbd_w:.4f}")
                if logger is not None:
                    logger.log_scalar("train/mtl/dg_weight", dg_w, epoch)
                    logger.log_scalar("train/mtl/xbd_weight", xbd_w, epoch)

            # Log training losses
            if logger is not None:
                logger.log_scalar("train/deepglobe/loss", train_metrics['dg_train_loss'], epoch)
                logger.log_scalar("train/xbd/loss", train_metrics['xbd_train_loss'], epoch)

            # Validate (full multi-task)
            val_metrics = validate(model, dg_val, xbd_val, device, run_xbd=True, 
                                 max_val_steps=max_val_steps, dg_loss_fn=dg_loss_fn, 
                                 xbd_loss_fn=xbd_loss_fn)
            
            print(f"  Val - DG mIoU: {val_metrics['dg_mIoU']:.4f}, "
                  f"xBD IoU_destroyed: {val_metrics['xbd_iou_destroyed']:.4f}, "
                  f"xBD macro IoU: {val_metrics['xbd_iou_macro']:.4f}")
            
            # Compute combined score
            combined_score = 0.5 * val_metrics['dg_mIoU'] + 0.5 * val_metrics['xbd_iou_macro']
            print(f"  Combined score: {combined_score:.4f}")

            # Learning rate scheduler step
            if scheduler is not None:
                # For ReduceLROnPlateau, step with metric
                if hasattr(scheduler, 'patience'):  # ReduceLROnPlateau check
                    scheduler.step(combined_score)
                else:
                    scheduler.step()
                # Log current LR
                current_lr = optimizer.param_groups[0]['lr']
                print(f"  Learning rate: {current_lr:.2e}")
                if logger is not None:
                    logger.log_learning_rate(current_lr, epoch)

            # Update best scores BEFORE saving checkpoints (so checkpoint contains correct best_scores)
            if val_metrics['dg_mIoU'] > best_scores['dg_mIoU']:
                best_scores['dg_mIoU'] = val_metrics['dg_mIoU']
            if val_metrics['xbd_iou_destroyed'] > best_scores['xbd_iou_destroyed']:
                best_scores['xbd_iou_destroyed'] = val_metrics['xbd_iou_destroyed']
            if combined_score > best_scores['combined']:
                best_scores['combined'] = combined_score

            # Log metrics if logger provided
            if logger is not None:
                logger.log_val_metrics(val_metrics, epoch, task="deepglobe")
                logger.log_val_metrics({
                    'iou_destroyed': val_metrics['xbd_iou_destroyed'],
                    'iou_macro': val_metrics['xbd_iou_macro']
                }, epoch, task="xbd")
                logger.log_scalar("val/combined_score", combined_score, epoch)
                
                # Log validation losses
                if 'dg_loss' in val_metrics and val_metrics['dg_loss'] is not None:
                    logger.log_scalar("val/deepglobe/loss", val_metrics['dg_loss'], epoch)
                if 'xbd_loss' in val_metrics and val_metrics['xbd_loss'] is not None:
                    logger.log_scalar("val/xbd/loss", val_metrics['xbd_loss'], epoch)

            # Save checkpoints (with updated best_scores)
            checkpoint_manager.save_checkpoints(
                model, optimizer, epoch, global_step, val_metrics, best_scores,
                is_warmup=False,
                validate_xbd_during_warmup=False,
                save_combined_during_warmup=False
            )

            # Early stopping check
            if early_stopping is not None:
                if early_stopping(combined_score, epoch):
                    print(f"\nEarly stopping triggered at epoch {epoch}")
                    break

    # Close logger if provided
    if logger is not None:
        logger.close()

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
        best_scores: Dict[str, float],
        is_warmup: bool = False,
        validate_xbd_during_warmup: bool = False,
        save_combined_during_warmup: bool = False
    ):
        """Save checkpoints if new best scores are achieved.
        
        Args:
            model: Model to save
            optimizer: Optimizer to save
            epoch: Current epoch
            global_step: Current global step
            val_metrics: Current validation metrics
            best_scores: Dictionary tracking best scores
            is_warmup: Whether we're in warm-up stage (DG-only)
            validate_xbd_during_warmup: Whether to validate xBD during warm-up
            save_combined_during_warmup: Whether to save combined checkpoint during warm-up
        """
        # Checkpoint 1: Best DeepGlobe mIoU (always saved)
        if val_metrics['dg_mIoU'] > self.best_dg_miou:
            self.best_dg_miou = val_metrics['dg_mIoU']
            self._save_checkpoint(
                model, optimizer, epoch, global_step, val_metrics, best_scores,
                'best_dg_miou.pth', 'dg_mIoU'
            )
        
        # During warm-up, only save xBD/combined if explicitly enabled
        if is_warmup and not validate_xbd_during_warmup:
            # Skip xBD checkpoints during warm-up (no xBD metrics available)
            return
        
        # Checkpoint 2: Best xBD IoU_destroyed (only if xBD metrics available)
        if 'xbd_iou_destroyed' in val_metrics:
            if val_metrics['xbd_iou_destroyed'] > self.best_xbd_destroyed:
                self.best_xbd_destroyed = val_metrics['xbd_iou_destroyed']
                self._save_checkpoint(
                    model, optimizer, epoch, global_step, val_metrics, best_scores,
                    'best_xbd_destroyed.pth', 'xbd_iou_destroyed'
                )
        
        # Checkpoint 3: Best combined score (only if xBD metrics available and enabled)
        if 'xbd_iou_macro' in val_metrics:
            if not is_warmup or save_combined_during_warmup:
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

