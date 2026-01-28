# src/engine/trainer.py
"""Multi-task training loop with alternating batches."""

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from typing import Dict, Optional, Tuple, Any, Callable, List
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


def log_per_class_metrics(
    logger: Optional[Any],
    metrics: Dict[str, Any],
    prefix: str,
    epoch: int
):
    """Log per-class IoU/Dice metrics if present."""
    if logger is None:
        return

    iou_list = metrics.get("iou_per_class")
    if isinstance(iou_list, (list, tuple)):
        iou_dict = {f"class_{i}": float(v) for i, v in enumerate(iou_list)}
        logger.log_scalars(f"{prefix}/iou_per_class", iou_dict, epoch)

    dice_list = metrics.get("dice_per_class")
    if isinstance(dice_list, (list, tuple)):
        dice_dict = {f"class_{i}": float(v) for i, v in enumerate(dice_list)}
        logger.log_scalars(f"{prefix}/dice_per_class", dice_dict, epoch)


def _log_step_message(pbar: Optional[tqdm], message: str):
    """Write a message without breaking the progress bar."""
    if pbar is not None:
        pbar.write(message)
    else:
        print(message)


def _log_tensor_stats(pbar: Optional[tqdm], name: str, tensor: Optional[torch.Tensor]):
    """Log basic tensor stats for debugging NaN/Inf issues."""
    if tensor is None:
        _log_step_message(pbar, f"[DEBUG] {name}: <None>")
        return
    try:
        with torch.no_grad():
            t = tensor.detach()
            finite_mask = torch.isfinite(t)
            finite_count = int(finite_mask.sum().item())
            total_count = int(t.numel())
            non_finite_count = total_count - finite_count
            if finite_count > 0:
                t_finite = t[finite_mask].float()
                t_min = t_finite.min().item()
                t_max = t_finite.max().item()
                t_mean = t_finite.mean().item()
                t_std = t_finite.std().item()
            else:
                t_min = float("nan")
                t_max = float("nan")
                t_mean = float("nan")
                t_std = float("nan")
            _log_step_message(
                pbar,
                f"[DEBUG] {name}: finite {finite_count}/{total_count} "
                f"(non-finite={non_finite_count}) | "
                f"min={t_min:.6g} max={t_max:.6g} mean={t_mean:.6g} std={t_std:.6g}"
            )
    except Exception as exc:
        _log_step_message(pbar, f"[DEBUG] {name}: failed to compute stats ({exc})")



def _check_loss_finite(loss: torch.Tensor, loss_name: str, step: int, pbar=None) -> bool:
    """Check if loss is finite, log details if not.
    
    Returns:
        True if loss is finite, False if NaN/Inf detected
    """
    if torch.isfinite(loss):
        return True
    
    _log_step_message(
        pbar,
        f"[NaN] {loss_name} is non-finite at step {step}: value={loss.item() if loss.numel() == 1 else 'tensor'}"
    )
    return False


def get_advanced_loss_scale(epoch: int, config: Optional[Dict] = None) -> float:
    """Get the scale factor for advanced losses based on epoch.
    
    This implements delayed enabling with optional warmup ramp:
    - Before enable_after_epochs: return 0.0 (use baseline loss)
    - During warmup_ramp_epochs: linearly ramp from initial_weight_scale to 1.0
    - After warmup: return 1.0 (full advanced loss)
    
    Args:
        epoch: Current training epoch (0-indexed)
        config: Config dict with advanced_losses section
    
    Returns:
        Scale factor in [0.0, 1.0]
    """
    if config is None:
        return 1.0
    
    adv_cfg = config.get("advanced_losses", {})
    enable_after = adv_cfg.get("enable_after_epochs", 0)
    ramp_epochs = adv_cfg.get("warmup_ramp_epochs", 0)
    initial_scale = adv_cfg.get("initial_weight_scale", 0.1)
    
    # Before enabling epoch: use baseline loss
    if epoch < enable_after:
        return 0.0
    
    # Calculate epochs since advanced loss was enabled
    epochs_since_enable = epoch - enable_after
    
    # During warmup ramp: linear interpolation
    if ramp_epochs > 0 and epochs_since_enable < ramp_epochs:
        progress = epochs_since_enable / ramp_epochs
        scale = initial_scale + (1.0 - initial_scale) * progress
        return scale
    
    # After warmup: full weight
    return 1.0


def should_use_advanced_loss(epoch: int, config: Optional[Dict] = None) -> bool:
    """Check if advanced losses should be used for this epoch.
    
    Args:
        epoch: Current training epoch (0-indexed)
        config: Config dict
    
    Returns:
        True if advanced losses should be used (scale > 0)
    """
    return get_advanced_loss_scale(epoch, config) > 0.0


def get_lovasz_ramp_scale(stage_b_epoch_idx: int, config: Optional[Dict] = None) -> float:
    """Get Lovasz scale factor for CE+Dice+Lovasz ramping in Stage B.

    Args:
        stage_b_epoch_idx: Stage B epoch index (0-based)
        config: Config dict with ce_dice_lovasz section

    Returns:
        Scale factor in [0.0, 1.0]
    """
    if config is None:
        return 1.0
    lovasz_cfg = config.get("ce_dice_lovasz", {})
    ramp_epochs = int(lovasz_cfg.get("ramp_epochs", 0) or 0)
    initial_scale = float(lovasz_cfg.get("initial_scale", 0.0) or 0.0)

    if ramp_epochs <= 0:
        return 1.0
    if stage_b_epoch_idx < 0:
        return 0.0
    if stage_b_epoch_idx >= ramp_epochs:
        return 1.0

    progress = stage_b_epoch_idx / ramp_epochs
    return initial_scale + (1.0 - initial_scale) * progress


def apply_lovasz_ramp(
    loss_fn: nn.Module,
    epoch: int,
    warmup_epochs: int,
    config: Optional[Dict] = None,
    task_label: Optional[str] = None,
    log_fn: Optional[Callable[[str], None]] = None
):
    """Apply Lovasz ramp for CE+Dice+Lovasz loss functions."""
    if config is None or loss_fn is None:
        return
    if not hasattr(loss_fn, "set_lovasz_scale"):
        return
    stage_b_epoch_idx = epoch - warmup_epochs - 1
    scale = get_lovasz_ramp_scale(stage_b_epoch_idx, config)
    loss_fn.set_lovasz_scale(scale)
    if log_fn is not None:
        label = task_label or "loss"
        log_fn(f"[LovaszRamp] {label} scale set to {scale:.4f}")


def apply_advanced_loss_scale(
    loss_fn: nn.Module,
    epoch: int,
    config: Optional[Dict] = None,
    task_label: Optional[str] = None,
    log_fn: Optional[Callable[[str], None]] = None
):
    """Apply epoch-based scaling to advanced loss components (if enabled).
    
    This keeps CE anchored while scaling UnifiedFocal/TopKDice/Lovasz.
    """
    if config is None or loss_fn is None:
        return
    adv_cfg = config.get("advanced_losses", {})
    if not adv_cfg.get("scale_by_epoch", False):
        return
    if not hasattr(loss_fn, "set_advanced_scale"):
        return
    # train loop uses 1-indexed epoch; helper expects 0-indexed
    epoch_idx = max(0, epoch - 1)
    scale = get_advanced_loss_scale(epoch_idx, config)
    loss_fn.set_advanced_scale(scale)
    if log_fn is not None:
        label = task_label or "loss"
        log_fn(f"[AdvancedLoss] {label} components scale set to {scale:.4f}")


def _resolve_stage_loss_config(config: Optional[Dict], stage: str) -> Optional[Dict]:
    """Resolve loss config for a specific stage without mutating base config."""
    if config is None:
        return None
    cfg = dict(config)
    stage = stage.lower()

    if stage == "warmup":
        stage_lc = config.get("warmup_loss_type_lc")
        stage_dmg = config.get("warmup_loss_type_dmg")
    else:
        stage_lc = config.get("stage_b_loss_type_lc")
        stage_dmg = config.get("stage_b_loss_type_dmg")

    if stage_lc is not None:
        cfg["loss_type_lc"] = stage_lc
    if stage_dmg is not None:
        cfg["loss_type_dmg"] = stage_dmg

    # If stage overrides are provided, prevent use_advanced_losses from forcing "advanced"
    if stage_lc is not None or stage_dmg is not None:
        use_advanced = (cfg.get("loss_type_lc") == "advanced" or cfg.get("loss_type_dmg") == "advanced")
        cfg["use_advanced_losses"] = use_advanced

    return cfg


def log_encoder_grad_norm(model, task: str, pbar=None) -> Optional[float]:
    """Log gradient norm for encoder after a task's backward pass.
    
    This helps detect multi-task interference where one task dominates
    gradient updates to the shared encoder.
    
    Args:
        model: The multi-task model with an .encoder attribute
        task: Task name for logging ("DG" or "xBD")
        pbar: Progress bar for logging
    
    Returns:
        Gradient norm value (float) or None if no gradients available
    """
    # Get encoder parameters with gradients
    encoder = getattr(model, 'encoder', None)
    if encoder is None:
        return None
    
    encoder_params = [p for p in encoder.parameters() if p.grad is not None]
    
    if not encoder_params:
        return None
    
    # Compute total gradient norm across all encoder parameters
    total_norm = torch.norm(
        torch.stack([torch.norm(p.grad.detach().float()) for p in encoder_params])
    ).item()
    
    _log_step_message(pbar, f"[GradNorm] {task} encoder: {total_norm:.4f}")
    
    return total_norm


class GradientNormTracker:
    """Track gradient norms per task over time.
    
    Useful for detecting:
    - Task dominance (one task has much larger gradients)
    - Gradient explosion/vanishing
    - Training dynamics changes
    """
    
    def __init__(self):
        self.dg_norms = []
        self.xbd_norms = []
    
    def update(self, task: str, norm: float):
        """Record a gradient norm observation."""
        if task.upper() == "DG":
            self.dg_norms.append(norm)
        else:
            self.xbd_norms.append(norm)
    
    def get_summary(self) -> str:
        """Get summary of gradient norms for end of epoch."""
        lines = []
        
        if self.dg_norms:
            import statistics
            dg_mean = statistics.mean(self.dg_norms)
            dg_max = max(self.dg_norms)
            dg_min = min(self.dg_norms)
            lines.append(f"DG encoder grads: mean={dg_mean:.4f}, min={dg_min:.4f}, max={dg_max:.4f}")
        
        if self.xbd_norms:
            import statistics
            xbd_mean = statistics.mean(self.xbd_norms)
            xbd_max = max(self.xbd_norms)
            xbd_min = min(self.xbd_norms)
            lines.append(f"xBD encoder grads: mean={xbd_mean:.4f}, min={xbd_min:.4f}, max={xbd_max:.4f}")
        
        if self.dg_norms and self.xbd_norms:
            # Task ratio - helps detect imbalance
            dg_mean = statistics.mean(self.dg_norms)
            xbd_mean = statistics.mean(self.xbd_norms)
            if xbd_mean > 0:
                ratio = dg_mean / xbd_mean
                lines.append(f"DG/xBD grad ratio: {ratio:.2f}")
                if ratio > 5.0:
                    lines.append("[WARN] DG gradients much larger - possible task dominance!")
                elif ratio < 0.2:
                    lines.append("[WARN] xBD gradients much larger - possible task dominance!")
        
        return "\n  ".join(lines) if lines else "No gradient data"
    
    def reset(self):
        """Reset for new epoch."""
        self.dg_norms = []
        self.xbd_norms = []


def _log_prediction_distribution(
    logits: torch.Tensor,
    target: torch.Tensor,
    task: str,
    step: int,
    num_classes: int,
    ignore_index: Optional[int] = None,
    pbar=None,
    collapse_threshold: float = 0.90
) -> bool:
    """Log prediction vs GT class distribution, detect collapse.
    
    Args:
        logits: Model output [B, C, H, W]
        target: Ground truth [B, H, W]
        task: Task name for logging
        step: Current step
        num_classes: Number of classes
        ignore_index: Class to ignore (e.g., 6 for DeepGlobe)
        pbar: Progress bar for logging
        collapse_threshold: Threshold for collapse warning (default 0.90 = 90%)
    
    Returns:
        True if collapse detected (one class > threshold), False otherwise
    """
    with torch.no_grad():
        pred = torch.argmax(logits, dim=1)  # [B, H, W]
        
        # Flatten predictions
        pred_flat = pred.flatten()
        target_flat = target.flatten()
        
        # Filter ignore_index from GT distribution
        if ignore_index is not None:
            valid_mask = target_flat != ignore_index
            target_valid = target_flat[valid_mask]
        else:
            target_valid = target_flat
        
        # Compute distributions
        pred_dist = torch.bincount(pred_flat, minlength=num_classes)
        gt_dist = torch.bincount(target_valid.clamp(min=0, max=num_classes-1), minlength=num_classes)
        
        # Check for collapse
        pred_total = pred_dist.sum().float()
        if pred_total > 0:
            pred_pct = pred_dist.float() / pred_total
            max_pct = pred_pct.max().item()
            dominant_class = pred_pct.argmax().item()
            
            if max_pct > collapse_threshold:
                _log_step_message(
                    pbar,
                    f"[COLLAPSE WARN] {task} step {step}: class {dominant_class} = {max_pct:.1%} of predictions!"
                )
                _log_step_message(pbar, f"  Pred dist: {pred_dist.tolist()}")
                _log_step_message(pbar, f"  GT dist:   {gt_dist.tolist()}")
                return True
            else:
                # Normal distribution logging (verbose, can be made conditional)
                _log_step_message(
                    pbar,
                    f"[PredDist] {task} step {step}: max={max_pct:.1%} (class {dominant_class})"
                )
        
        return False


def print_sampling_diagnostics(dg_train: DataLoader, xbd_train: DataLoader, config: Optional[Dict] = None):
    """Print sampling configuration diagnostics.
    
    Args:
        dg_train: DeepGlobe training DataLoader
        xbd_train: xBD training DataLoader
        config: Optional config dict for additional context
    """
    print(f"\n{'='*60}")
    print(f"SAMPLING DIAGNOSTICS")
    print(f"{'='*60}")
    
    # Check OHEM settings for DeepGlobe
    dg_ohem = getattr(dg_train, 'ohem_sampler', None)
    if dg_ohem is not None:
        print(f"\n  [DeepGlobe OHEM Sampler]")
        print(f"    Dataset size: {dg_ohem.dataset_size}")
        print(f"    Batch size: {dg_ohem.batch_size}")
        print(f"    Steps per epoch: {dg_ohem.steps_per_epoch}")
        print(f"    Temperature: {dg_ohem.temperature}")
        print(f"    Warmup batches: {dg_ohem.warmup_batches}")
        print(f"    Prob update freq: {dg_ohem.prob_update_frequency}")
        
        # Blend weights
        blend = dg_ohem.blend_weights
        print(f"    Blend weights: rare={blend.get('rare', 0):.1%}, ohem={blend.get('ohem', 0):.1%}, random={blend.get('random', 0):.1%}")
        
        # External probs (rare sampling)
        if dg_ohem.external_probs is not None:
            ext = dg_ohem.external_probs
            print(f"    Rare sampling: ENABLED (probs min={ext.min():.6f}, max={ext.max():.6f}, mean={ext.mean():.6f})")
        else:
            print(f"    Rare sampling: DISABLED")
        
        print(f"    OHEM during warmup: {'DISABLED' if dg_ohem.disable_ohem_during_warmup else 'ENABLED'}")
    else:
        print(f"\n  [DeepGlobe] Standard sampling (no OHEM)")
    
    # Check OHEM settings for xBD
    xbd_ohem = getattr(xbd_train, 'ohem_sampler', None)
    if xbd_ohem is not None:
        print(f"\n  [xBD OHEM Sampler]")
        print(f"    Dataset size: {xbd_ohem.dataset_size}")
        print(f"    Batch size: {xbd_ohem.batch_size}")
        print(f"    Steps per epoch: {xbd_ohem.steps_per_epoch}")
        print(f"    Temperature: {xbd_ohem.temperature}")
        print(f"    Warmup batches: {xbd_ohem.warmup_batches}")
        print(f"    Prob update freq: {xbd_ohem.prob_update_frequency}")
        
        # Blend weights
        blend = xbd_ohem.blend_weights
        print(f"    Blend weights: rare={blend.get('rare', 0):.1%}, ohem={blend.get('ohem', 0):.1%}, random={blend.get('random', 0):.1%}")
        
        # External probs (rare sampling)
        if xbd_ohem.external_probs is not None:
            ext = xbd_ohem.external_probs
            print(f"    Rare sampling: ENABLED (probs min={ext.min():.6f}, max={ext.max():.6f}, mean={ext.mean():.6f})")
        else:
            print(f"    Rare sampling: DISABLED")
        
        print(f"    OHEM during warmup: {'DISABLED' if xbd_ohem.disable_ohem_during_warmup else 'ENABLED'}")
    else:
        print(f"\n  [xBD] Standard/bucket sampling (no OHEM)")
    
    # Config-level info
    if config is not None:
        ohem_cfg = config.get("ohem", {})
        rare_cfg = config.get("rare_sampling", {})
        print(f"\n  [Config Summary]")
        print(f"    OHEM enabled: {ohem_cfg.get('enabled', False)}")
        print(f"    Rare sampling enabled: {rare_cfg.get('enabled', False)}")
        if rare_cfg.get('enabled', False):
            print(f"      DG rare classes: {rare_cfg.get('rare_class_ids_dg', [])}")
            print(f"      xBD rare classes: {rare_cfg.get('rare_class_ids_xbd', [])}")
            blend = rare_cfg.get('blend_weights', {})
            print(f"      Blend: rare={blend.get('rare', 0)}, ohem={blend.get('ohem', 0)}, random={blend.get('random', 0)}")
    
    print(f"{'='*60}\n")


def print_loss_diagnostics(loss_fn: nn.Module, task: str, config: Optional[Dict] = None):
    """Print detailed loss configuration diagnostics.
    
    Args:
        loss_fn: The loss function module
        task: Task name ("deepglobe" or "xbd")
        config: Optional config dict for additional context
    """
    print(f"\n{'='*60}")
    print(f"LOSS DIAGNOSTICS: {task.upper()}")
    print(f"{'='*60}")
    
    loss_class = loss_fn.__class__.__name__
    print(f"  Loss class: {loss_class}")
    
    # Handle DeepGlobeLoss
    if loss_class == "DeepGlobeLoss":
        components = ["CE (weight=1.0)"]
        if hasattr(loss_fn, 'use_dice') and loss_fn.use_dice:
            components.append(f"Dice (weight={loss_fn.dice_weight})")
        if hasattr(loss_fn, 'use_focal') and loss_fn.use_focal:
            components.append(f"Focal (weight={loss_fn.focal_weight})")
        print(f"  Components: {' + '.join(components)}")
        
        # CE class weights
        if hasattr(loss_fn, 'ce_weight') and loss_fn.ce_weight is not None:
            w = loss_fn.ce_weight
            print(f"  CE class weights: ENABLED")
            print(f"    Shape: {w.shape}")
            print(f"    Values: {w.tolist()}")
            print(f"    Min/Max/Mean: {w.min().item():.4f} / {w.max().item():.4f} / {w.mean().item():.4f}")
        else:
            print(f"  CE class weights: DISABLED (uniform)")
    
    # Handle XBDLoss
    elif loss_class == "XBDLoss":
        components = ["CE (weight=1.0)"]
        if hasattr(loss_fn, 'use_dice') and loss_fn.use_dice:
            components.append(f"Dice (weight={loss_fn.dice_weight})")
        if hasattr(loss_fn, 'use_focal') and loss_fn.use_focal:
            components.append(f"Focal (weight={loss_fn.focal_weight})")
        print(f"  Components: {' + '.join(components)}")
        
        if hasattr(loss_fn, 'label_smoothing'):
            print(f"  Label smoothing: {loss_fn.label_smoothing}")
        
        # CE class weights
        if hasattr(loss_fn, 'ce_weight') and loss_fn.ce_weight is not None:
            w = loss_fn.ce_weight
            print(f"  CE class weights: ENABLED")
            print(f"    Shape: {w.shape}")
            print(f"    Values: {w.tolist()}")
            print(f"    Min/Max/Mean: {w.min().item():.4f} / {w.max().item():.4f} / {w.mean().item():.4f}")
        else:
            print(f"  CE class weights: DISABLED (uniform)")

    # Handle CE + Dice + Lovasz
    elif loss_class == "CEDiceLovaszLoss":
        components = ["CE (weight=1.0)"]
        if hasattr(loss_fn, 'dice_weight'):
            components.append(f"Dice (weight={loss_fn.dice_weight})")
        if hasattr(loss_fn, 'lovasz_weight'):
            components.append(f"Lovasz (weight={loss_fn.lovasz_weight})")
        print(f"  Components: {' + '.join(components)}")
        if hasattr(loss_fn, 'lovasz_scale') and loss_fn.lovasz_scale != 1.0:
            print(f"  Lovasz scale: {loss_fn.lovasz_scale:.4f}")
        if hasattr(loss_fn, 'label_smoothing') and loss_fn.label_smoothing > 0:
            print(f"  CE label smoothing: {loss_fn.label_smoothing}")
        if hasattr(loss_fn, 'ce_weight') and loss_fn.ce_weight is not None:
            w = loss_fn.ce_weight
            print(f"  CE class weights: ENABLED")
            print(f"    Shape: {w.shape}")
            print(f"    Values: {w.tolist()}")
            print(f"    Min/Max/Mean: {w.min().item():.4f} / {w.max().item():.4f} / {w.mean().item():.4f}")
        else:
            print(f"  CE class weights: DISABLED (uniform)")
    
    # Handle AdvancedLoss
    elif loss_class == "AdvancedLoss":
        components = []
        if hasattr(loss_fn, 'use_ce') and loss_fn.use_ce:
            components.append(f"CE (weight={getattr(loss_fn, 'ce_weight', 0.0)})")
        if hasattr(loss_fn, 'unified_focal') and loss_fn.unified_focal is not None:
            components.append(f"UnifiedFocal (weight={loss_fn.unified_focal_weight})")
        if hasattr(loss_fn, 'topk_dice') and loss_fn.topk_dice is not None:
            components.append(f"TopKDice (weight={loss_fn.topk_dice_weight})")
        if hasattr(loss_fn, 'lovasz') and loss_fn.lovasz is not None:
            components.append(f"Lovasz (weight={loss_fn.lovasz_weight})")
        print(f"  Components: {' + '.join(components) if components else 'NONE'}")
        if hasattr(loss_fn, 'advanced_scale') and loss_fn.advanced_scale != 1.0:
            print(f"  Advanced components scale: {loss_fn.advanced_scale:.4f}")
        if hasattr(loss_fn, 'use_ce') and loss_fn.use_ce:
            if hasattr(loss_fn, 'ce_label_smoothing') and loss_fn.ce_label_smoothing > 0:
                print(f"  CE label smoothing: {loss_fn.ce_label_smoothing}")
            if hasattr(loss_fn, 'ce_class_weights') and loss_fn.ce_class_weights is not None:
                w = loss_fn.ce_class_weights
                print(f"  CE class weights: ENABLED")
                print(f"    Shape: {w.shape}")
                print(f"    Values: {w.tolist()}")
                print(f"    Min/Max/Mean: {w.min().item():.4f} / {w.max().item():.4f} / {w.mean().item():.4f}")
            else:
                print(f"  CE class weights: DISABLED (uniform)")
        else:
            print(f"  CE anchor: DISABLED (AdvancedLoss without CE)")
    
    else:
        print(f"  Unknown loss class - no detailed diagnostics available")
    
    # Print config-level info if available
    if config is not None:
        loss_type_key = "loss_type_lc" if task.lower() == "deepglobe" else "loss_type_dmg"
        actual_loss_type = config.get(loss_type_key, "unknown")
        print(f"  Config loss_type: {actual_loss_type}")
        
        if config.get("use_advanced_losses", False) and actual_loss_type == "advanced":
            print(f"  NOTE: use_advanced_losses=True forced loss_type to 'advanced'")
    
    print(f"{'='*60}\n")


def log_first_batch_sampling_breakdown(
    batch_data: Tuple,
    dataloader: DataLoader,
    task: str,
    rare_class_ids: Optional[List[int]] = None,
    pbar=None
):
    """Log sampling breakdown for the first batch of an epoch.
    
    This helps verify that the sampler is working as intended by showing:
    - Sample indices distribution
    - Rare class pixel density in the batch
    - OHEM sampler blend weights (if applicable)
    
    Args:
        batch_data: Tuple of (images, masks) or (images, masks, indices)
        dataloader: The DataLoader used to generate this batch
        task: Task name ("DG" or "xBD")
        rare_class_ids: List of class IDs considered "rare"
        pbar: Progress bar for logging
    """
    # Extract batch info
    if len(batch_data) == 3:
        images, masks, indices = batch_data
    else:
        images, masks = batch_data
        indices = None
    
    batch_size = images.shape[0]
    
    _log_step_message(pbar, f"\n[Sampling Breakdown] {task} First Batch")
    _log_step_message(pbar, f"  Batch size: {batch_size}")
    
    # Log sample indices if available
    if indices is not None:
        if len(indices) <= 8:
            _log_step_message(pbar, f"  Sample indices: {indices.tolist() if hasattr(indices, 'tolist') else list(indices)}")
        else:
            _log_step_message(pbar, f"  Sample indices (first 8): {indices[:8].tolist() if hasattr(indices, 'tolist') else list(indices[:8])}")
    
    # Check OHEM sampler info
    ohem = getattr(dataloader, 'ohem_sampler', None)
    if ohem is not None:
        blend = ohem.blend_weights
        _log_step_message(
            pbar,
            f"  OHEM blend: rare={blend.get('rare', 0):.1%}, ohem={blend.get('ohem', 0):.1%}, random={blend.get('random', 0):.1%}"
        )
        current_batch = getattr(ohem, "current_batch", getattr(ohem, "batch_count", None))
        if current_batch is not None:
            _log_step_message(
                pbar,
                f"  OHEM current batch: {current_batch}/{ohem.warmup_batches} (warmup)"
            )
        
        # External probs info
        if ohem.external_probs is not None:
            ext = ohem.external_probs
            _log_step_message(pbar, f"  Rare probs: min={ext.min():.4f}, max={ext.max():.4f}, mean={ext.mean():.4f}")
    else:
        _log_step_message(pbar, f"  Sampler: Standard (no OHEM)")
    
    # Compute rare class pixel density in the batch
    if rare_class_ids is not None and len(rare_class_ids) > 0:
        with torch.no_grad():
            total_pixels = masks.numel()
            rare_pixels = 0
            for cls_id in rare_class_ids:
                rare_pixels += (masks == cls_id).sum().item()
            
            rare_pct = 100.0 * rare_pixels / max(1, total_pixels)
            _log_step_message(
                pbar,
                f"  Rare class pixels: {rare_pixels}/{total_pixels} ({rare_pct:.2f}%) [classes: {rare_class_ids}]"
            )
    
    # Compute full class distribution in batch
    with torch.no_grad():
        # Determine num_classes and ignore_index based on task
        if task.upper() == "DG":
            num_classes = 7
            ignore_index = 6
        else:  # xBD
            num_classes = 5
            ignore_index = None
        
        mask_flat = masks.flatten()
        
        # Filter ignore_index if needed
        if ignore_index is not None:
            valid_mask = mask_flat != ignore_index
            mask_valid = mask_flat[valid_mask]
        else:
            mask_valid = mask_flat
        
        if len(mask_valid) > 0:
            class_dist = torch.bincount(mask_valid.clamp(min=0, max=num_classes-1), minlength=num_classes)
            class_pct = class_dist.float() / class_dist.sum() * 100.0
            
            # Format distribution nicely
            dist_str = ", ".join([f"c{i}:{class_pct[i]:.1f}%" for i in range(num_classes)])
            _log_step_message(pbar, f"  Class dist: {dist_str}")
    
    _log_step_message(pbar, "")


def train_one_epoch_dg_only(
    model: MultiTaskSegmentationModel,
    dg_train: DataLoader,
    optimizer: torch.optim.Optimizer,
    dg_loss_fn: nn.Module,
    device: torch.device,
    max_steps: Optional[int] = None,
    max_grad_norm: Optional[float] = None,
    # Step checkpoint parameters
    step_checkpoint_manager: Optional['StepCheckpointManager'] = None,
    epoch: int = 0,
    start_step: int = 0,
    global_step_offset: int = 0,
    best_scores: Optional[Dict[str, float]] = None,
    scheduler: Optional[Any] = None,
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
        step_checkpoint_manager: Optional manager for step-level checkpointing
        epoch: Current epoch number (for step checkpoint)
        start_step: Step to start from (for mid-epoch resumption)
        global_step_offset: Offset for global step calculation
        best_scores: Best scores dict (for step checkpoint)
        scheduler: Learning rate scheduler (for step checkpoint)

    Returns:
        Dictionary with training losses and step count
    """
    model.train()
    bn_count = freeze_batchnorm(model)  # Freeze BN for small batch sizes

    # Set default epoch length if not provided
    if max_steps is None:
        max_steps = len(dg_train)

    dg_iter = iter(dg_train)
    dg_iter_count = 0
    dg_losses = []

    # Safeguard: clamp start_step to epoch length
    if start_step >= max_steps:
        print(f"  [WARN] start_step ({start_step}) >= max_steps ({max_steps}); clamping to last step")
        start_step = max(0, max_steps - 1)

    # Skip batches if resuming mid-epoch
    if start_step > 0:
        print(f"  [Resuming] Skipping first {start_step} batches...")
        for _ in range(start_step):
            try:
                next(dg_iter)
                dg_iter_count += 1
            except StopIteration:
                dg_iter = iter(dg_train)
                next(dg_iter)
                dg_iter_count += 1

    # Calculate remaining steps
    remaining_steps = max(0, max_steps - start_step)

    # Progress bar for training steps
    pbar = tqdm(
        range(remaining_steps),
        desc=f"Training (DG-only) | Epoch {epoch}",
        unit="step",
        ncols=100
    )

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
        # Actual step in epoch (accounting for resumption)
        actual_step = start_step + step
        step_start = time.time()
        
        # 1. Data Loading
        data_start = time.time()
        try:
            batch_data = next(dg_iter)
        except StopIteration:
            dg_iter = iter(dg_train)
            batch_data = next(dg_iter)
        dg_iter_count += 1
        data_time = time.time() - data_start
        
        # Handle both (images, masks) and (images, masks, indices) formats
        if len(batch_data) == 3:
            images, masks, indices = batch_data
        else:
            images, masks = batch_data
            indices = None
        
        # Log sampling breakdown for first batch of each epoch
        if step == 0:
            # DeepGlobe rare classes: e.g., rangeland (2), water (5) 
            log_first_batch_sampling_breakdown(
                batch_data, dg_train, "DG", 
                rare_class_ids=[2, 5],  # Can be configured
                pbar=pbar
            )
        
        # 2. Data Transfer to GPU
        transfer_start = time.time()
        images = images.to(device)
        masks = masks.to(device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        transfer_time = time.time() - transfer_start

        # Guard against non-finite inputs and invalid mask ids
        if not torch.isfinite(images).all():
            _log_step_message(
                pbar,
                f"[WARN] Non-finite DeepGlobe images at step {actual_step}; replacing with zeros."
            )
            images = torch.nan_to_num(images, nan=0.0, posinf=0.0, neginf=0.0)
        if masks.is_floating_point() and (not torch.isfinite(masks).all()):
            _log_step_message(
                pbar,
                f"[WARN] Non-finite DeepGlobe masks at step {actual_step}; replacing with zeros."
            )
            masks = torch.nan_to_num(masks, nan=0.0, posinf=6.0, neginf=0.0)
        if masks.min() < 0 or masks.max() > 6:
            _log_step_message(
                pbar,
                f"[WARN] DeepGlobe mask out of range at step {actual_step}: "
                f"min={masks.min().item()} max={masks.max().item()} (clipping to [0,6])"
            )
            masks = masks.clamp(min=0, max=6)

        optimizer.zero_grad()

        # 3. Forward Pass
        forward_start = time.time()
        logits = model.forward('deepglobe', images)
        loss = dg_loss_fn(logits, masks)
        
        # Synchronize GPU before timing
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        forward_time = time.time() - forward_start

        # Log prediction distribution every 50 steps to detect collapse
        if actual_step % 50 == 0:
            _log_prediction_distribution(
                logits, masks, "DG", actual_step,
                num_classes=7, ignore_index=6, pbar=pbar
            )

        # Check for NaN/Inf (hard error for pilot safety)
        if not torch.isfinite(loss):
            # Collect detailed diagnostics before failing
            ignore_pixels = (masks == 6).sum().item()
            total_pixels = masks.numel()
            try:
                mask_min = masks.min().item()
                mask_max = masks.max().item()
            except Exception:
                mask_min = None
                mask_max = None
            logits_finite = torch.isfinite(logits).all().item()
            non_finite_logits = (~torch.isfinite(logits)).sum().item()
            print("\n[ERROR] Non-finite DeepGlobe loss diagnostics:")
            print(f"  Step: {actual_step}")
            print(f"  Loss finite: {torch.isfinite(loss).item()}, Logits finite: {logits_finite}")
            print(f"  Non-finite logits count: {non_finite_logits}")
            print(f"  Mask min/max: {mask_min}/{mask_max}")
            print(f"  Ignore pixels: {ignore_pixels}/{total_pixels} "
                  f"({100.0 * ignore_pixels / max(1, total_pixels):.2f}%)")
            if indices is not None:
                print(f"  Sample indices: {indices[:5]}")
                dataset = getattr(dg_train, 'dataset', None)
                if dataset is not None and hasattr(dataset, 'metadata_df'):
                    try:
                        rows = dataset.metadata_df.iloc[indices[:5]]
                        file_paths = rows['file_path'].tolist() if 'file_path' in rows else []
                        mask_paths = rows['mask_path'].tolist() if 'mask_path' in rows else []
                        if file_paths:
                            print(f"  Sample image paths: {file_paths}")
                        if mask_paths:
                            print(f"  Sample mask paths: {mask_paths}")
                    except Exception as e:
                        print(f"  [WARN] Failed to resolve sample paths: {e}")
            raise RuntimeError(
                f"Non-finite DeepGlobe loss detected at step {step}: {loss.item()}. "
                "This indicates a training instability (NaN/Inf). Check data, model, or loss function."
            )

        # 4. Backward Pass
        backward_start = time.time()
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

        # 6. Step Checkpoint (after optimizer step)
        if step_checkpoint_manager is not None and step_checkpoint_manager.should_save(actual_step):
            current_global_step = global_step_offset + actual_step + 1
            step_checkpoint_manager.save_step_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                step_in_epoch=actual_step,
                global_step=current_global_step,
                best_scores=best_scores or {},
                is_warmup=True,
                dg_iter_count=dg_iter_count,
                xbd_iter_count=0,
                log_fn=pbar.write if pbar is not None else None,
            )

        total_time = time.time() - step_start

        avg_dg_loss = sum(dg_losses) / len(dg_losses)
        timing_line = (
            f"Epoch {epoch} | "
            f"DG_loss {avg_dg_loss:.4f} | "
            f"Step {actual_step} | "
            f"Total {total_time:.2f}s | "
            f"Data {data_time:.2f}s ({data_time/total_time*100:.1f}%) | "
            f"Xfer {transfer_time:.2f}s ({transfer_time/total_time*100:.1f}%) | "
            f"Fwd {forward_time:.2f}s ({forward_time/total_time*100:.1f}%) | "
            f"Bwd {backward_time:.2f}s ({backward_time/total_time*100:.1f}%) | "
            f"OHEM {ohem_time:.3f}s ({ohem_time/total_time*100:.1f}%)"
        )

        if torch.cuda.is_available() and total_memory is not None:
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            peak_allocated = torch.cuda.max_memory_allocated() / 1024**3
            utilization_pct = (allocated / total_memory * 100) if total_memory > 0 else 0
            timing_line += (
                f" | GPU {allocated:.2f}G/{total_memory:.0f}G "
                f"(res {reserved:.2f}G, peak {peak_allocated:.2f}G, {utilization_pct:.1f}%)"
            )

        pbar.set_postfix_str(timing_line, refresh=True)
    
    pbar.close()
    
    return {
        'dg_train_loss': sum(dg_losses) / len(dg_losses) if dg_losses else 0.0,
        'steps': remaining_steps,  # Steps actually executed in this call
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
    uncertainty_mtl: Optional[Any] = None,
    # Step checkpoint parameters
    step_checkpoint_manager: Optional['StepCheckpointManager'] = None,
    epoch: int = 0,
    start_step: int = 0,
    global_step_offset: int = 0,
    best_scores: Optional[Dict[str, float]] = None,
    scheduler: Optional[Any] = None,
    # Stage-B debug options
    config: Optional[Dict] = None,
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
        uncertainty_mtl: Uncertainty-weighted MTL module (None to disable)
        step_checkpoint_manager: Optional manager for step-level checkpointing
        epoch: Current epoch number (for step checkpoint)
        start_step: Step to start from (for mid-epoch resumption)
        global_step_offset: Offset for global step calculation
        best_scores: Best scores dict (for step checkpoint)
        scheduler: Learning rate scheduler (for step checkpoint)
        config: Optional config dict for stage_b_debug options

    Returns:
        Dictionary with training losses and step count
    """
    model.train()
    bn_count = freeze_batchnorm(model)  # Freeze BN for small batch sizes

    # =========================================================================
    # Stage-B Debug Options
    # =========================================================================
    stage_b_debug = config.get("stage_b_debug", {}) if config else {}
    debug_enabled = stage_b_debug.get("enabled", False)
    
    # Apply debug overrides
    if debug_enabled:
        print("\n[Stage-B Debug] Debug mode ENABLED")
        
        # Force disable uncertainty MTL if requested
        if stage_b_debug.get("force_disable_uncertainty_mtl", False):
            print("  [Debug] Forcing uncertainty_mtl OFF (using fixed weights)")
            uncertainty_mtl = None
        
        # Get w_dmg override
        w_dmg_override = stage_b_debug.get("w_dmg_override", None)
        if w_dmg_override is not None:
            print(f"  [Debug] xBD weight override: {w_dmg_override}")
        
        # Get task ratio
        task_ratio = stage_b_debug.get("task_ratio", None)
        if task_ratio is not None:
            print(f"  [Debug] Task ratio: {task_ratio}")
    else:
        w_dmg_override = None
        task_ratio = None

    # Set default epoch length if not provided (1:1 alternating)
    if max_steps is None:
        max_steps = 2 * min(len(dg_train), len(xbd_train))

    dg_iter = iter(dg_train)
    xbd_iter = iter(xbd_train)
    dg_iter_count = 0
    xbd_iter_count = 0

    dg_losses = []
    xbd_losses = []
    last_dg_loss = None
    last_xbd_loss = None
    mtl_weights_info = {}  # Track uncertainty MTL weights

    # Check if OHEM is enabled
    dg_ohem = getattr(dg_train, 'ohem_sampler', None)
    xbd_ohem = getattr(xbd_train, 'ohem_sampler', None)

    # Initialize gradient norm tracking (for multi-task dynamics monitoring)
    grad_tracker = GradientNormTracker()
    log_grad_norms = debug_enabled  # Only log detailed grads in debug mode
    grad_log_frequency = 50  # Log every N steps

    # Safeguard: clamp start_step to epoch length
    if start_step >= max_steps:
        print(f"  [WARN] start_step ({start_step}) >= max_steps ({max_steps}); clamping to last step")
        start_step = max(0, max_steps - 1)

    # Skip batches if resuming mid-epoch
    if start_step > 0:
        print(f"  [Resuming] Skipping first {start_step} batches...")
        for i in range(start_step):
            if i % 2 == 0:
                # Skip DG batch
                try:
                    next(dg_iter)
                    dg_iter_count += 1
                except StopIteration:
                    dg_iter = iter(dg_train)
                    next(dg_iter)
                    dg_iter_count += 1
            else:
                # Skip xBD batch
                try:
                    next(xbd_iter)
                    xbd_iter_count += 1
                except StopIteration:
                    xbd_iter = iter(xbd_train)
                    next(xbd_iter)
                    xbd_iter_count += 1

    # Calculate remaining steps
    remaining_steps = max(0, max_steps - start_step)

    # Progress bar for training steps
    pbar = tqdm(
        range(remaining_steps),
        desc=f"Training | Epoch {epoch}",
        unit="step",
        ncols=100
    )
    # Ensure Stage B timing logs don't overwrite Stage A line
    print()

    for step in pbar:
        # Actual step in epoch (accounting for resumption)
        actual_step = start_step + step
        step_start = time.time()
        data_time = 0.0
        transfer_time = 0.0
        forward_time = 0.0
        backward_time = 0.0
        ohem_time = 0.0
        if actual_step % 2 == 0:
            # Even step: DeepGlobe
            data_start = time.time()
            try:
                batch_data = next(dg_iter)
            except StopIteration:
                dg_iter = iter(dg_train)
                batch_data = next(dg_iter)
            dg_iter_count += 1
            data_time = time.time() - data_start

            # Handle both (images, masks) and (images, masks, indices) formats
            if len(batch_data) == 3:
                images, masks, indices = batch_data
            else:
                images, masks = batch_data
                indices = None

            # Log sampling breakdown for first DG batch of each epoch
            if dg_iter_count == 1:
                log_first_batch_sampling_breakdown(
                    batch_data, dg_train, "DG", 
                    rare_class_ids=[2, 5],  # rangeland, water
                    pbar=pbar
                )

            transfer_start = time.time()
            images = images.to(device)
            masks = masks.to(device)
            transfer_time = time.time() - transfer_start

            # Guard against non-finite inputs
            if not torch.isfinite(images).all():
                _log_step_message(
                    pbar,
                    f"[WARN] Non-finite DeepGlobe images at step {actual_step}; replacing with zeros."
                )
                images = torch.nan_to_num(images, nan=0.0, posinf=0.0, neginf=0.0)
            if masks.is_floating_point() and (not torch.isfinite(masks).all()):
                _log_step_message(
                    pbar,
                    f"[WARN] Non-finite DeepGlobe masks at step {actual_step}; replacing with zeros."
                )
                masks = torch.nan_to_num(masks, nan=0.0, posinf=6.0, neginf=0.0)

            optimizer.zero_grad()

            # Forward
            forward_start = time.time()
            logits = model.forward('deepglobe', images)
            dg_loss = dg_loss_fn(logits, masks)

            # Apply uncertainty weighting if enabled
            if uncertainty_mtl is not None:
                log_var_clamped = uncertainty_mtl.log_vars[0].clamp(min=-10.0, max=10.0)
                precision = torch.exp(-log_var_clamped)
                # Clamp intermediate weighted loss to prevent explosion before regularization
                loss = (precision * dg_loss).clamp(max=100.0) + 0.5 * log_var_clamped
            else:
                loss = dg_loss

            forward_time = time.time() - forward_start

            # Log prediction distribution every 50 steps to detect collapse
            if actual_step % 50 == 0:
                _log_prediction_distribution(
                    logits, masks, "DG", actual_step,
                    num_classes=7, ignore_index=6, pbar=pbar
                )

            # Check for NaN/Inf (hard error for pilot safety)
            if not torch.isfinite(loss):
                _log_step_message(pbar, "\n[ERROR] Non-finite DeepGlobe loss diagnostics:")
                _log_step_message(pbar, f"  Step: {actual_step}")
                lr = None
                try:
                    lr = optimizer.param_groups[0].get("lr")
                except Exception:
                    lr = None
                if lr is not None:
                    _log_step_message(pbar, f"  LR: {lr}")
                _log_tensor_stats(pbar, "dg_images", images)
                _log_tensor_stats(pbar, "dg_masks", masks)
                _log_tensor_stats(pbar, "dg_logits", logits)
                _log_tensor_stats(pbar, "dg_loss_raw", dg_loss)
                _log_tensor_stats(pbar, "dg_loss_weighted", loss)
                if uncertainty_mtl is not None:
                    try:
                        log_var = uncertainty_mtl.log_vars[0].detach()
                        log_var_clamped = log_var.clamp(min=-10.0, max=10.0)
                        precision = torch.exp(-log_var_clamped)
                        _log_tensor_stats(pbar, "dg_log_var", log_var)
                        _log_tensor_stats(pbar, "dg_log_var_clamped", log_var_clamped)
                        _log_tensor_stats(pbar, "dg_precision", precision)
                    except Exception as exc:
                        _log_step_message(pbar, f"[DEBUG] Failed to log uncertainty stats: {exc}")
                raise RuntimeError(
                    f"Non-finite DeepGlobe loss detected at step {actual_step}: {loss.item()}. "
                    "This indicates a training instability (NaN/Inf). Check data, model, or loss function."
                )

            # Backward
            backward_start = time.time()
            loss.backward()
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            backward_time = time.time() - backward_start

            # Log gradient norms for multi-task dynamics monitoring
            if log_grad_norms and actual_step % grad_log_frequency == 0:
                dg_norm = log_encoder_grad_norm(model, "DG", pbar)
                if dg_norm is not None:
                    grad_tracker.update("DG", dg_norm)

            dg_losses.append(loss.item())
            last_dg_loss = loss.item()

            # Update OHEM sampler with loss feedback
            ohem_start = time.time()
            if dg_ohem is not None and indices is not None:
                dg_ohem.update_losses(indices, [loss.item()])
            ohem_time = time.time() - ohem_start

            # Update progress bar with current loss (xBD not updated this step)
            avg_dg_loss = sum(dg_losses) / len(dg_losses)

        else:
            # Odd step: xBD
            data_start = time.time()
            try:
                batch_data = next(xbd_iter)
            except StopIteration:
                xbd_iter = iter(xbd_train)
                batch_data = next(xbd_iter)
            xbd_iter_count += 1
            data_time = time.time() - data_start

            # Handle both (images, masks) and (images, masks, indices) formats
            if len(batch_data) == 3:
                images, masks, indices = batch_data
            else:
                images, masks = batch_data
                indices = None

            # Log sampling breakdown for first xBD batch of each epoch
            if xbd_iter_count == 1:
                log_first_batch_sampling_breakdown(
                    batch_data, xbd_train, "xBD", 
                    rare_class_ids=[3, 4],  # major-damage, destroyed
                    pbar=pbar
                )

            transfer_start = time.time()
            images = images.to(device)
            masks = masks.to(device)
            transfer_time = time.time() - transfer_start

            # Guard against non-finite inputs
            if not torch.isfinite(images).all():
                _log_step_message(
                    pbar,
                    f"[WARN] Non-finite xBD images at step {actual_step}; replacing with zeros."
                )
                images = torch.nan_to_num(images, nan=0.0, posinf=0.0, neginf=0.0)
            if masks.is_floating_point() and (not torch.isfinite(masks).all()):
                _log_step_message(
                    pbar,
                    f"[WARN] Non-finite xBD masks at step {actual_step}; replacing with zeros."
                )
                masks = torch.nan_to_num(masks, nan=0.0, posinf=4.0, neginf=0.0)

            optimizer.zero_grad()

            # Forward
            forward_start = time.time()
            logits = model.forward('xbd', images)
            xbd_loss = xbd_loss_fn(logits, masks)

            # Apply uncertainty weighting if enabled
            if uncertainty_mtl is not None:
                log_var_clamped = uncertainty_mtl.log_vars[1].clamp(min=-10.0, max=10.0)
                precision = torch.exp(-log_var_clamped)
                # Clamp intermediate weighted loss to prevent explosion before regularization
                loss = (precision * xbd_loss).clamp(max=100.0) + 0.5 * log_var_clamped
            else:
                loss = xbd_loss

            # Apply w_dmg debug override if set
            if w_dmg_override is not None:
                loss = w_dmg_override * loss

            forward_time = time.time() - forward_start

            # Log prediction distribution every 50 steps to detect collapse
            if actual_step % 50 == 0:
                _log_prediction_distribution(
                    logits, masks, "xBD", actual_step,
                    num_classes=5, ignore_index=None, pbar=pbar
                )

            # Check for NaN/Inf (hard error for pilot safety)
            if not torch.isfinite(loss):
                _log_step_message(pbar, "\n[ERROR] Non-finite xBD loss diagnostics:")
                _log_step_message(pbar, f"  Step: {actual_step}")
                lr = None
                try:
                    lr = optimizer.param_groups[0].get("lr")
                except Exception:
                    lr = None
                if lr is not None:
                    _log_step_message(pbar, f"  LR: {lr}")
                _log_tensor_stats(pbar, "xbd_images", images)
                _log_tensor_stats(pbar, "xbd_masks", masks)
                _log_tensor_stats(pbar, "xbd_logits", logits)
                _log_tensor_stats(pbar, "xbd_loss_raw", xbd_loss)
                _log_tensor_stats(pbar, "xbd_loss_weighted", loss)
                if uncertainty_mtl is not None:
                    try:
                        log_var = uncertainty_mtl.log_vars[1].detach()
                        log_var_clamped = log_var.clamp(min=-10.0, max=10.0)
                        precision = torch.exp(-log_var_clamped)
                        _log_tensor_stats(pbar, "xbd_log_var", log_var)
                        _log_tensor_stats(pbar, "xbd_log_var_clamped", log_var_clamped)
                        _log_tensor_stats(pbar, "xbd_precision", precision)
                    except Exception as exc:
                        _log_step_message(pbar, f"[DEBUG] Failed to log uncertainty stats: {exc}")
                raise RuntimeError(
                    f"Non-finite xBD loss detected at step {actual_step}: {loss.item()}. "
                    "This indicates a training instability (NaN/Inf). Check data, model, or loss function."
                )

            # Backward
            backward_start = time.time()
            loss.backward()
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            backward_time = time.time() - backward_start

            # Log gradient norms for multi-task dynamics monitoring
            if log_grad_norms and actual_step % grad_log_frequency == 0:
                xbd_norm = log_encoder_grad_norm(model, "xBD", pbar)
                if xbd_norm is not None:
                    grad_tracker.update("xBD", xbd_norm)

            xbd_losses.append(loss.item())
            last_xbd_loss = loss.item()

            # Update OHEM sampler with loss feedback
            ohem_start = time.time()
            if xbd_ohem is not None and indices is not None:
                xbd_ohem.update_losses(indices, [loss.item()])
            ohem_time = time.time() - ohem_start

            # Update progress bar with current loss
            avg_xbd_loss = sum(xbd_losses) / len(xbd_losses) if xbd_losses else 0.0
            avg_dg_loss = sum(dg_losses) / len(dg_losses) if dg_losses else 0.0

        # Step Checkpoint (after optimizer step, at end of each step)
        if step_checkpoint_manager is not None and step_checkpoint_manager.should_save(actual_step):
            current_global_step = global_step_offset + actual_step + 1
            step_checkpoint_manager.save_step_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                step_in_epoch=actual_step,
                global_step=current_global_step,
                best_scores=best_scores or {},
                is_warmup=False,
                dg_iter_count=dg_iter_count,
                xbd_iter_count=xbd_iter_count,
                log_fn=pbar.write if pbar is not None else None,
            )

        total_time = time.time() - step_start
        avg_dg_loss = sum(dg_losses) / len(dg_losses) if dg_losses else 0.0
        avg_xbd_loss = sum(xbd_losses) / len(xbd_losses) if xbd_losses else 0.0
        last_dg_display = last_dg_loss if last_dg_loss is not None else avg_dg_loss
        last_xbd_display = last_xbd_loss if last_xbd_loss is not None else avg_xbd_loss
        timing_line = (
            f"Epoch {epoch} | "
            f"DG_loss {avg_dg_loss:.4f} | "
            f"xBD_loss {avg_xbd_loss:.4f} | "
            f"DG_last {last_dg_display:.4f} | "
            f"xBD_last {last_xbd_display:.4f} | "
            f"Step {actual_step} | "
            f"Total {total_time:.2f}s | "
            f"Data {data_time:.2f}s ({data_time/total_time*100:.1f}%) | "
            f"Xfer {transfer_time:.2f}s ({transfer_time/total_time*100:.1f}%) | "
            f"Fwd {forward_time:.2f}s ({forward_time/total_time*100:.1f}%) | "
            f"Bwd {backward_time:.2f}s ({backward_time/total_time*100:.1f}%) | "
            f"OHEM {ohem_time:.3f}s ({ohem_time/total_time*100:.1f}%)"
        )
        pbar.set_postfix_str(timing_line, refresh=True)

    pbar.close()
    print()

    # Get final MTL weights if using uncertainty weighting
    if uncertainty_mtl is not None:
        weights = uncertainty_mtl.get_task_weights()
        mtl_weights_info = {
            'task_dg_weight': weights[0],
            'task_xbd_weight': weights[1],
        }

    # Log gradient norm summary if tracking was enabled
    if log_grad_norms and (grad_tracker.dg_norms or grad_tracker.xbd_norms):
        print(f"\n  [Gradient Norms Summary]")
        print(f"  {grad_tracker.get_summary()}")

    result = {
        'dg_train_loss': sum(dg_losses) / len(dg_losses) if dg_losses else 0.0,
        'xbd_train_loss': sum(xbd_losses) / len(xbd_losses) if xbd_losses else 0.0,
        'steps': remaining_steps,  # Steps actually executed in this call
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
    optimizer: Optional[torch.optim.Optimizer] = None,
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
    # Step checkpoint parameters
    step_checkpoint_enabled: bool = False,
    step_checkpoint_interval: int = 50,
    # Step resumption state (if resuming mid-epoch)
    resume_step_state: Optional[Dict[str, Any]] = None,
    # Epoch-level resumption (from latest.pth)
    start_epoch: int = 1,
    start_global_step: int = 0,
    best_scores: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Main training loop for multi-task segmentation with optional curriculum training.

    Args:
        model: Multi-task segmentation model
        dg_train: DeepGlobe training DataLoader
        dg_val: DeepGlobe validation DataLoader
        xbd_train: xBD training DataLoader
        xbd_val: xBD validation DataLoader
        optimizer: Optional optimizer instance (if provided, used as-is)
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
        scheduler: Learning rate scheduler instance (optional)
        early_stopping: Early stopping instance (optional)
        logger: Training logger instance (optional)
        max_val_steps: Maximum validation steps per dataset (None = full validation)
        config: Configuration dictionary for loss function creation
        dg_loss_fn: Pre-created DeepGlobe loss function (overrides config)
        xbd_loss_fn: Pre-created xBD loss function (overrides config)
        uncertainty_mtl: Uncertainty-weighted MTL module for learnable task balancing
        step_checkpoint_enabled: Enable step-level checkpointing for power outage recovery
        step_checkpoint_interval: Save step checkpoint every N steps (default: 50)
        resume_step_state: State dict for resuming mid-epoch (from step checkpoint)
        start_epoch: Epoch to start from when resuming from latest.pth
        start_global_step: Global step to start from when resuming from latest.pth
        best_scores: Best score tracking from checkpoint (optional)

    Returns:
        Dictionary with final best scores
    """
    # Set seed for reproducibility
    set_seed(seed)

    log_per_class = False
    if config is not None:
        log_per_class = config.get("logging", {}).get("log_per_class_metrics", False)

    # Move model to device
    model = model.to(device)

    # Initialize loss functions
    # Priority: pre-created loss_fn > config-based creation > defaults
    warmup_cfg = _resolve_stage_loss_config(config, "warmup") if config is not None else None
    stage_b_cfg = _resolve_stage_loss_config(config, "stage_b") if config is not None else None

    if dg_loss_fn is None:
        if config is not None:
            warmup_dg_loss_fn = create_loss_function("deepglobe", warmup_cfg, device)
            stage_b_dg_loss_fn = create_loss_function("deepglobe", stage_b_cfg, device)
            print(f"DeepGlobe warmup loss: {warmup_cfg.get('loss_type_lc', 'ce_dice')}")
            print(f"DeepGlobe stage B loss: {stage_b_cfg.get('loss_type_lc', 'ce_dice')}")
        else:
            warmup_dg_loss_fn = DeepGlobeLoss(
                use_dice=True,
                dice_weight=0.5,
                use_focal=False,
                focal_weight=0.0,
                dg_use_class_weights=(dg_class_weights is not None),
                dg_class_weights=dg_class_weights
            )
            stage_b_dg_loss_fn = warmup_dg_loss_fn
            if dg_class_weights is not None:
                print(f"\nDG CE class weights: {dg_class_weights.tolist()}")
    else:
        warmup_dg_loss_fn = dg_loss_fn
        stage_b_dg_loss_fn = dg_loss_fn
        print("Using pre-created DeepGlobe loss function")

    if xbd_loss_fn is None:
        if config is not None:
            warmup_xbd_loss_fn = create_loss_function("xbd", warmup_cfg, device)
            stage_b_xbd_loss_fn = create_loss_function("xbd", stage_b_cfg, device)
            print(f"xBD warmup loss: {warmup_cfg.get('loss_type_dmg', 'ce_dice_focal')}")
            print(f"xBD stage B loss: {stage_b_cfg.get('loss_type_dmg', 'ce_dice_focal')}")
        else:
            warmup_xbd_loss_fn = XBDLoss(
                use_dice=True,
                dice_weight=0.5,
                use_focal=True,
                focal_weight=0.5,
                focal_gamma=2.0,
                focal_alpha=None
            )
            stage_b_xbd_loss_fn = warmup_xbd_loss_fn
    else:
        warmup_xbd_loss_fn = xbd_loss_fn
        stage_b_xbd_loss_fn = xbd_loss_fn
        print("Using pre-created xBD loss function")

    # Print detailed loss diagnostics for debugging
    print_loss_diagnostics(warmup_dg_loss_fn, "deepglobe", warmup_cfg)
    if validate_xbd_during_warmup:
        print_loss_diagnostics(warmup_xbd_loss_fn, "xbd", warmup_cfg)
    print_loss_diagnostics(stage_b_dg_loss_fn, "deepglobe", stage_b_cfg)
    print_loss_diagnostics(stage_b_xbd_loss_fn, "xbd", stage_b_cfg)

    # Print sampling diagnostics
    print_sampling_diagnostics(dg_train, xbd_train, config)

    # Setup uncertainty-weighted MTL if provided
    if uncertainty_mtl is not None:
        uncertainty_mtl = uncertainty_mtl.to(device)
        print(f"\n{'='*60}")
        print(f"UNCERTAINTY-WEIGHTED MTL: ENABLED")
        print(f"{'='*60}")
        print(f"  Learnable task weights: Yes")
        if hasattr(uncertainty_mtl, 'log_vars'):
            log_vars = uncertainty_mtl.log_vars.detach()
            precisions = torch.exp(-log_vars)
            print(f"  Initial log_vars: {log_vars.tolist()}")
            print(f"  Initial precisions (exp(-log_var)): {precisions.tolist()}")
        print(f"{'='*60}\n")
    else:
        print(f"\nUncertainty-weighted MTL: DISABLED (using fixed task weights)")
    
    # Initialize optimizer (unless provided)
    # Include uncertainty_mtl parameters if using learnable task weights
    if optimizer is None:
        if uncertainty_mtl is not None:
            all_params = list(model.parameters()) + list(uncertainty_mtl.parameters())
            optimizer = AdamW(all_params, lr=lr, weight_decay=weight_decay)
            print(f"Optimizer includes {len(list(uncertainty_mtl.parameters()))} uncertainty MTL parameters")
        else:
            optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        print("Using provided optimizer")

    # Print gradient clipping status
    if max_grad_norm is not None:
        print(f"Gradient Clipping: Enabled (max_norm={max_grad_norm})")

    # Initialize checkpoint manager
    checkpoint_manager = CheckpointManager(checkpoint_dir)

    # Initialize step checkpoint manager for power outage recovery
    step_checkpoint_manager = None
    if step_checkpoint_enabled:
        step_checkpoint_manager = StepCheckpointManager(
            checkpoint_dir=checkpoint_dir,
            save_interval=step_checkpoint_interval,
            enabled=True
        )
        print(f"Step Checkpoint: Enabled (every {step_checkpoint_interval} steps)")

    # Training loop
    global_step = max(0, int(start_global_step))
    start_epoch = max(1, int(start_epoch))
    start_step = 0  # For mid-epoch resumption
    resume_global_step_base = None

    # Initialize to -1.0 (ensures 0.0 metrics trigger first save)
    if best_scores is None:
        best_scores = {
            'dg_mIoU': -1.0,
            'xbd_iou_destroyed': -1.0,
            'combined': -1.0
        }

    # Handle mid-epoch resumption from step checkpoint
    if resume_step_state is not None:
        start_epoch = max(1, int(resume_step_state['epoch']))
        start_step = max(0, int(resume_step_state['step_in_epoch']) + 1)  # Resume from next step
        global_step = resume_step_state['global_step']
        resume_global_step_base = max(0, global_step - start_step)
        best_scores = resume_step_state.get('best_scores', best_scores)
        print(f"[Resuming from step checkpoint] Epoch {start_epoch}, step {start_step}")
    elif start_epoch > 1:
        print(f"[Resuming from checkpoint] Starting at epoch {start_epoch}")

    if start_epoch > num_epochs:
        print(f"[WARN] start_epoch ({start_epoch}) > num_epochs ({num_epochs})")

    # Log BN freeze status once at the start
    model.train()
    bn_count = freeze_batchnorm(model)
    print(f"BatchNorm frozen: {bn_count} layers set to eval()")

    for epoch in range(start_epoch, num_epochs + 1):
        # Determine start_step for this epoch (only non-zero for resumed epoch)
        epoch_start_step = start_step if epoch == start_epoch else 0
        if resume_global_step_base is not None and epoch == start_epoch:
            epoch_global_step_offset = resume_global_step_base
        else:
            epoch_global_step_offset = global_step
        is_warmup = use_curriculum and epoch <= warmup_epochs
        if is_warmup:
            active_dg_loss_fn = warmup_dg_loss_fn
            active_xbd_loss_fn = warmup_xbd_loss_fn
            active_cfg = warmup_cfg
        else:
            active_dg_loss_fn = stage_b_dg_loss_fn
            active_xbd_loss_fn = stage_b_xbd_loss_fn
            active_cfg = stage_b_cfg

        # Optionally scale advanced loss components by epoch (CE stays anchored)
        apply_advanced_loss_scale(active_dg_loss_fn, epoch, active_cfg, task_label="DG", log_fn=print)
        apply_advanced_loss_scale(active_xbd_loss_fn, epoch, active_cfg, task_label="xBD", log_fn=print)
        # Ramp Lovasz during Stage B for CE+Dice+Lovasz
        if not is_warmup:
            apply_lovasz_ramp(active_dg_loss_fn, epoch, warmup_epochs, active_cfg, task_label="DG", log_fn=print)
            apply_lovasz_ramp(active_xbd_loss_fn, epoch, warmup_epochs, active_cfg, task_label="xBD", log_fn=print)
        
        if is_warmup:
            print(f"\n[Stage A warmup] Epoch {epoch}/{num_epochs}")

            # Stage A: DeepGlobe-only training
            # If warmup_steps_per_epoch is None but max_steps_per_epoch is set, use it for warmup
            warmup_max_steps = warmup_steps_per_epoch
            if warmup_max_steps is None and max_steps_per_epoch is not None:
                warmup_max_steps = max_steps_per_epoch
            train_metrics = train_one_epoch_dg_only(
                model, dg_train, optimizer,
                active_dg_loss_fn, device, warmup_max_steps,
                max_grad_norm,
                step_checkpoint_manager=step_checkpoint_manager,
                epoch=epoch,
                start_step=epoch_start_step,
                global_step_offset=epoch_global_step_offset,
                best_scores=best_scores,
                scheduler=scheduler,
            )
            global_step += train_metrics.get('steps', 0)

            print(f"  Train - DG Loss: {train_metrics['dg_train_loss']:.4f}")

            # Log training loss
            if logger is not None:
                logger.log_scalar("train/deepglobe/loss", train_metrics['dg_train_loss'], epoch)
                # Log learning rate during warmup too
                current_lr = optimizer.param_groups[0]['lr']
                logger.log_learning_rate(current_lr, epoch)

            # Clear GPU cache before validation to prevent OOM
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Validate (DG-only or full if validate_xbd_during_warmup=True)
            if validate_xbd_during_warmup:
                val_metrics = validate(model, dg_val, xbd_val, device, run_xbd=True,
                                     max_val_steps=max_val_steps, dg_loss_fn=active_dg_loss_fn,
                                     xbd_loss_fn=active_xbd_loss_fn)
                print(f"  Val - DG mIoU: {val_metrics['dg_mIoU']:.4f}, "
                      f"xBD IoU_destroyed: {val_metrics.get('xbd_iou_destroyed', -1.0):.4f}, "
                      f"xBD macro IoU: {val_metrics.get('xbd_iou_macro', -1.0):.4f}")
            else:
                val_metrics = validate(model, dg_val, xbd_val, device, run_xbd=False,
                                      max_val_steps=max_val_steps, dg_loss_fn=active_dg_loss_fn)
                print(f"  Val - DG mIoU: {val_metrics['dg_mIoU']:.4f}")

            # Log validation loss during warmup if available
            if logger is not None:
                if 'dg_loss' in val_metrics and val_metrics['dg_loss'] is not None:
                    logger.log_scalar("val/deepglobe/loss", val_metrics['dg_loss'], epoch)
                if validate_xbd_during_warmup and 'xbd_loss' in val_metrics and val_metrics['xbd_loss'] is not None:
                    logger.log_scalar("val/xbd/loss", val_metrics['xbd_loss'], epoch)
                if log_per_class:
                    log_per_class_metrics(logger, val_metrics, "val/deepglobe", epoch)
                    if validate_xbd_during_warmup:
                        xbd_iou = val_metrics.get("xbd_iou_per_class")
                        xbd_dice = val_metrics.get("xbd_dice_per_class")
                        if isinstance(xbd_iou, (list, tuple)):
                            logger.log_scalars(
                                "val/xbd/iou_per_class",
                                {f"class_{i}": float(v) for i, v in enumerate(xbd_iou)},
                                epoch
                            )
                        if isinstance(xbd_dice, (list, tuple)):
                            logger.log_scalars(
                                "val/xbd/dice_per_class",
                                {f"class_{i}": float(v) for i, v in enumerate(xbd_dice)},
                                epoch
                            )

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

            # CRITICAL FIX: Step LR scheduler during Stage A warmup
            # Without this, LR warmup never advances and LR stays at warmup_start_lr
            if scheduler is not None:
                # For ReduceLROnPlateau, step with DG mIoU metric during warmup
                if hasattr(scheduler, 'patience'):  # ReduceLROnPlateau check
                    scheduler.step(val_metrics['dg_mIoU'])
                else:
                    scheduler.step()
                current_lr = optimizer.param_groups[0]['lr']
                print(f"  Learning rate: {current_lr:.2e}")
                if logger is not None:
                    logger.log_learning_rate(current_lr, epoch)

            # Save checkpoint (single checkpoint mode - always overwrites latest.pth)
            checkpoint_manager.save_checkpoint(
        model, optimizer, epoch, global_step, val_metrics, best_scores,
        scheduler=scheduler
            )

            # Delete step checkpoint after successful epoch completion
            if step_checkpoint_manager is not None:
                step_checkpoint_manager.delete_step_checkpoint()

        else:
            print(f"\n[Stage B multi-task] Epoch {epoch}/{num_epochs}")

            # Stage B: Multi-task alternating training
            train_metrics = train_one_epoch(
                model, dg_train, xbd_train, optimizer,
                active_dg_loss_fn, active_xbd_loss_fn, device, max_steps_per_epoch,
                max_grad_norm, uncertainty_mtl,
                step_checkpoint_manager=step_checkpoint_manager,
                epoch=epoch,
                start_step=epoch_start_step,
                global_step_offset=epoch_global_step_offset,
                best_scores=best_scores,
                scheduler=scheduler,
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

            # Clear GPU cache before validation to prevent OOM
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Validate (full multi-task)
            val_metrics = validate(model, dg_val, xbd_val, device, run_xbd=True,
                                 max_val_steps=max_val_steps, dg_loss_fn=active_dg_loss_fn,
                                 xbd_loss_fn=active_xbd_loss_fn)
            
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
                if log_per_class:
                    log_per_class_metrics(logger, val_metrics, "val/deepglobe", epoch)
                    xbd_iou = val_metrics.get("xbd_iou_per_class")
                    xbd_dice = val_metrics.get("xbd_dice_per_class")
                    if isinstance(xbd_iou, (list, tuple)):
                        logger.log_scalars(
                            "val/xbd/iou_per_class",
                            {f"class_{i}": float(v) for i, v in enumerate(xbd_iou)},
                            epoch
                        )
                    if isinstance(xbd_dice, (list, tuple)):
                        logger.log_scalars(
                            "val/xbd/dice_per_class",
                            {f"class_{i}": float(v) for i, v in enumerate(xbd_dice)},
                            epoch
                        )

            # Save checkpoint (single checkpoint mode - always overwrites latest.pth)
            checkpoint_manager.save_checkpoint(
                model, optimizer, epoch, global_step, val_metrics, best_scores,
                scheduler=scheduler
            )

            # Delete step checkpoint after successful epoch completion
            if step_checkpoint_manager is not None:
                step_checkpoint_manager.delete_step_checkpoint()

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
    """Manages checkpoint saving with single checkpoint mode (always overwrites latest.pth)."""

    def __init__(self, checkpoint_dir: Path):
        """Initialize checkpoint manager.

        Args:
            checkpoint_dir: Directory to save checkpoints
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        global_step: int,
        val_metrics: Dict[str, float],
        best_scores: Dict[str, float],
        scheduler: Optional[Any] = None
    ):
        """Save checkpoint to latest.pth (overwrites previous checkpoint).

        Args:
            model: Model to save
            optimizer: Optimizer to save
            epoch: Current epoch
            global_step: Current global step
            val_metrics: Current validation metrics
            best_scores: Dictionary tracking best scores
            scheduler: Optional learning rate scheduler
        """
        checkpoint_path = self.checkpoint_dir / 'latest.pth'

        checkpoint = {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': epoch,
            'global_step': global_step,
            'best_scores': best_scores,
            'val_metrics': val_metrics,
        }

        if scheduler is not None:
            checkpoint['scheduler_state_dict'] = scheduler.state_dict()

        torch.save(checkpoint, checkpoint_path)
        print(f"  Saved checkpoint: latest.pth (epoch {epoch}, global_step {global_step})")


class StepCheckpointManager:
    """Manages step-level checkpointing for mid-epoch recovery (e.g., power outages).

    Saves a single overwriting checkpoint every N steps with all state
    needed to resume training exactly where it left off.
    """

    def __init__(
        self,
        checkpoint_dir: Path,
        save_interval: int = 50,
        enabled: bool = False
    ):
        """Initialize step checkpoint manager.

        Args:
            checkpoint_dir: Directory to save step checkpoint
            save_interval: Save checkpoint every N steps
            enabled: Whether step checkpointing is enabled
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.save_interval = save_interval
        self.enabled = enabled
        self.checkpoint_path = self.checkpoint_dir / "step_checkpoint.pth"

    def should_save(self, step: int) -> bool:
        """Check if we should save at this step.

        Args:
            step: Current step in epoch (0-indexed)

        Returns:
            True if checkpoint should be saved
        """
        if not self.enabled:
            return False
        # Save at intervals, but not at step 0
        return step > 0 and (step + 1) % self.save_interval == 0

    def save_step_checkpoint(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any],
        epoch: int,
        step_in_epoch: int,
        global_step: int,
        best_scores: Dict[str, float],
        is_warmup: bool,
        dg_iter_count: int,
        xbd_iter_count: int = 0,
        log_fn: Optional[Callable[[str], None]] = None,
    ):
        """Save step-level checkpoint with all resumption data.

        This checkpoint contains everything needed to resume training
        at exactly this step within the epoch.

        Args:
            model: Model to save
            optimizer: Optimizer to save
            scheduler: Optional learning rate scheduler
            epoch: Current epoch number
            step_in_epoch: Current step within the epoch
            global_step: Total training steps
            best_scores: Dictionary tracking best scores
            is_warmup: Whether in warmup stage
            dg_iter_count: Number of batches consumed from DeepGlobe dataloader
            xbd_iter_count: Number of batches consumed from xBD dataloader
        """
        import random
        import numpy as np

        # Capture random states for reproducibility
        random_states = {
            'torch_rng_state': torch.get_rng_state(),
            'torch_cuda_rng_state': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            'numpy_rng_state': np.random.get_state(),
            'python_rng_state': random.getstate(),
        }

        checkpoint = {
            # Model and optimizer
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),

            # Training position
            'epoch': epoch,
            'step_in_epoch': step_in_epoch,
            'global_step': global_step,
            'is_warmup': is_warmup,

            # Best scores
            'best_scores': best_scores,

            # Scheduler state
            'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,

            # DataLoader position (for approximate resumption)
            'dg_iter_count': dg_iter_count,
            'xbd_iter_count': xbd_iter_count,

            # Random states
            'random_states': random_states,

            # Metadata
            'is_step_checkpoint': True,
        }

        torch.save(checkpoint, self.checkpoint_path)
        message = (
            f"  [Step Checkpoint] Saved at epoch {epoch}, "
            f"step {step_in_epoch + 1} (global_step {global_step})"
        )
        if log_fn is not None:
            log_fn(message)
        else:
            print(message)

    def load_step_checkpoint(self) -> Optional[Dict]:
        """Load step checkpoint if it exists.

        Returns:
            Checkpoint dict if exists, None otherwise
        """
        if not self.checkpoint_path.exists():
            return None

        checkpoint = torch.load(self.checkpoint_path, map_location='cpu')

        # Verify it's a step checkpoint
        if not checkpoint.get('is_step_checkpoint', False):
            print(f"  [Warning] Checkpoint at {self.checkpoint_path} is not a step checkpoint")
            return None

        return checkpoint

    def delete_step_checkpoint(self):
        """Delete step checkpoint after epoch completes successfully."""
        if self.checkpoint_path.exists():
            self.checkpoint_path.unlink()
            print(f"  [Step Checkpoint] Deleted after successful epoch completion")

