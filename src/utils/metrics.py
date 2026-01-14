# src/utils/metrics.py
"""
Segmentation metrics for multi-class tasks using confusion matrix accumulation.

This module provides efficient, stable metric computation for:
- Land Cover (DeepGlobe): 7 classes with ignore_index=6 (Unknown/Void)
- Damage (xBD): 5 classes (Background, No Damage, Minor, Major, Destroyed)
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


class ConfusionMatrix:
    """Accumulates confusion matrix for multi-class segmentation.
    
    This class efficiently accumulates confusion matrices across batches
    for stable metric computation.
    """
    
    def __init__(self, num_classes: int, ignore_index: Optional[int] = None, device: str = 'cpu'):
        """Initialize confusion matrix accumulator.
        
        Args:
            num_classes: Number of classes (including background).
            ignore_index: Class index to ignore in metric computation (e.g., 6 for DeepGlobe Unknown/Void).
            device: Device to store confusion matrix on.
        """
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.device = device
        self.confusion_matrix = torch.zeros(
            (num_classes, num_classes),
            dtype=torch.int64,
            device=device
        )
        self._warned_empty = False  # Flag to print warning only once
    
    def update(self, pred: torch.Tensor, target: torch.Tensor):
        """Update confusion matrix with predictions and targets.
        
        Args:
            pred: Predicted class indices [N, H, W] or [N*H*W]
            target: Ground truth class indices [N, H, W] or [N*H*W]
        """
        # Flatten tensors
        pred_flat = pred.flatten()
        target_flat = target.flatten()
        
        # Filter out ignore_index if specified
        # CRITICAL: Only filter based on target (ground truth) ignore_index.
        # If model predicts ignore_index on valid GT pixels, it counts as an error.
        # ignore_index is a property of ground-truth labels, not predictions.
        if self.ignore_index is not None:
            valid_mask = target_flat != self.ignore_index
            pred_flat = pred_flat[valid_mask]
            target_flat = target_flat[valid_mask]
        
        # Safety check: warn if no valid pixels remain after filtering
        if pred_flat.numel() == 0:
            if not self._warned_empty:
                print(f"[WARN] ConfusionMatrix.update(): 0 valid pixels after ignore filtering (ignore_index={self.ignore_index}).")
                self._warned_empty = True
            return  # Nothing to accumulate
        
        # Ensure predictions are in valid range
        pred_flat = torch.clamp(pred_flat, 0, self.num_classes - 1)
        target_flat = torch.clamp(target_flat, 0, self.num_classes - 1)
        
        # Compute confusion matrix indices
        indices = self.num_classes * target_flat + pred_flat
        confusion_vector = torch.bincount(
            indices,
            minlength=self.num_classes * self.num_classes
        )
        
        # Reshape and accumulate
        confusion_matrix_batch = confusion_vector.reshape(
            self.num_classes, self.num_classes
        )
        self.confusion_matrix += confusion_matrix_batch.to(self.device)
    
    def reset(self):
        """Reset confusion matrix to zeros."""
        self.confusion_matrix.zero_()
        self._warned_empty = False  # Reset warning flag
    
    def compute_iou_per_class(self) -> torch.Tensor:
        """Compute IoU (Intersection over Union) per class.
        
        Returns:
            Tensor of shape [num_classes] with IoU for each class.
            Classes with no true positives will have IoU = 0.
        """
        # True positives (diagonal)
        tp = torch.diag(self.confusion_matrix).float()
        
        # False positives (column sums minus diagonal)
        fp = self.confusion_matrix.sum(dim=0).float() - tp
        
        # False negatives (row sums minus diagonal)
        fn = self.confusion_matrix.sum(dim=1).float() - tp
        
        # IoU = TP / (TP + FP + FN)
        union = tp + fp + fn
        iou = torch.where(union > 0, tp / union, torch.zeros_like(tp))
        
        return iou
    
    def compute_dice_per_class(self) -> torch.Tensor:
        """Compute Dice coefficient per class.
        
        Returns:
            Tensor of shape [num_classes] with Dice for each class.
            Classes with no true positives will have Dice = 0.
        """
        # True positives (diagonal)
        tp = torch.diag(self.confusion_matrix).float()
        
        # False positives (column sums minus diagonal)
        fp = self.confusion_matrix.sum(dim=0).float() - tp
        
        # False negatives (row sums minus diagonal)
        fn = self.confusion_matrix.sum(dim=1).float() - tp
        
        # Dice = 2*TP / (2*TP + FP + FN)
        denominator = 2 * tp + fp + fn
        dice = torch.where(denominator > 0, 2 * tp / denominator, torch.zeros_like(tp))
        
        return dice
    
    def compute_pixel_accuracy(self) -> float:
        """Compute overall pixel accuracy.
        
        Returns:
            Pixel accuracy as float (0-1).
        """
        correct = torch.diag(self.confusion_matrix).sum().float()
        total = self.confusion_matrix.sum().float()
        
        if total == 0:
            return 0.0
        
        return (correct / total).item()
    
    def get_confusion_matrix(self) -> torch.Tensor:
        """Get the accumulated confusion matrix.
        
        Returns:
            Confusion matrix tensor of shape [num_classes, num_classes].
        """
        return self.confusion_matrix.clone()


def compute_metrics_from_confusion(
    confusion_matrix: torch.Tensor
) -> Dict[str, torch.Tensor]:
    """Compute all metrics from a confusion matrix.
    
    Args:
        confusion_matrix: Confusion matrix tensor [num_classes, num_classes].
    
    Returns:
        Dictionary with 'iou_per_class' and 'dice_per_class' tensors.
    """
    cm = ConfusionMatrix(confusion_matrix.shape[0])
    cm.confusion_matrix = confusion_matrix
    return {
        'iou_per_class': cm.compute_iou_per_class(),
        'dice_per_class': cm.compute_dice_per_class(),
    }


# ============================================================================
# Land Cover (DeepGlobe) Metrics
# ============================================================================

def compute_land_cover_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int = 7,
    ignore_index: int = 6,
    confusion_matrix: Optional[ConfusionMatrix] = None
) -> Dict[str, float]:
    """Compute Land Cover (DeepGlobe) segmentation metrics.
    
    Computes:
    - per-class IoU
    - mIoU (mean IoU, excluding ignore_index)
    - Dice (macro, excluding ignore_index)
    - pixel accuracy
    
    Args:
        pred: Predicted class indices [N, H, W] or [N*H*W]
        target: Ground truth class indices [N, H, W] or [N*H*W]
        num_classes: Number of classes (default: 7 for DeepGlobe)
        ignore_index: Class index to ignore (default: 6 for Unknown/Void)
        confusion_matrix: Optional pre-initialized ConfusionMatrix to update
    
    Returns:
        Dictionary with metric values:
        - 'iou_per_class': List of IoU per class (excluding ignore_index in mean)
        - 'mIoU': Mean IoU across valid classes
        - 'dice_macro': Macro Dice coefficient
        - 'pixel_accuracy': Overall pixel accuracy
    """
    if confusion_matrix is None:
        confusion_matrix = ConfusionMatrix(num_classes, ignore_index, device=pred.device)
    
    confusion_matrix.update(pred, target)
    
    # Compute per-class metrics
    iou_per_class = confusion_matrix.compute_iou_per_class()
    dice_per_class = confusion_matrix.compute_dice_per_class()
    
    # Exclude ignore_index from mean computation
    valid_classes = list(range(num_classes))
    if ignore_index is not None and ignore_index < num_classes:
        valid_classes.remove(ignore_index)
    
    valid_iou = iou_per_class[valid_classes]
    valid_dice = dice_per_class[valid_classes]
    
    # Compute mean metrics (excluding ignore_index)
    mIoU = valid_iou.mean().item()
    dice_macro = valid_dice.mean().item()
    pixel_accuracy = confusion_matrix.compute_pixel_accuracy()
    
    return {
        'iou_per_class': iou_per_class.cpu().tolist(),
        'mIoU': mIoU,
        'dice_macro': dice_macro,
        'pixel_accuracy': pixel_accuracy,
    }


# ============================================================================
# Damage (xBD) Metrics
# ============================================================================

def compute_damage_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int = 5,
    confusion_matrix: Optional[ConfusionMatrix] = None
) -> Dict[str, float]:
    """Compute Damage (xBD) segmentation metrics.
    
    Computes:
    - per-class IoU and Dice
    - macro IoU and macro Dice
    - explicit IoU/Dice for class 3 (Major) and class 4 (Destroyed)
    
    Args:
        pred: Predicted class indices [N, H, W] or [N*H*W]
        target: Ground truth class indices [N, H, W] or [N*H*W]
        num_classes: Number of classes (default: 5 for xBD)
        confusion_matrix: Optional pre-initialized ConfusionMatrix to update
    
    Returns:
        Dictionary with metric values:
        - 'iou_per_class': List of IoU per class
        - 'dice_per_class': List of Dice per class
        - 'iou_macro': Macro IoU (mean across all classes)
        - 'dice_macro': Macro Dice (mean across all classes)
        - 'iou_major': IoU for class 3 (Major Damage)
        - 'dice_major': Dice for class 3 (Major Damage)
        - 'iou_destroyed': IoU for class 4 (Destroyed)
        - 'dice_destroyed': Dice for class 4 (Destroyed)
    """
    if confusion_matrix is None:
        confusion_matrix = ConfusionMatrix(num_classes, ignore_index=None, device=pred.device)
    
    confusion_matrix.update(pred, target)
    
    # Compute per-class metrics
    iou_per_class = confusion_matrix.compute_iou_per_class()
    dice_per_class = confusion_matrix.compute_dice_per_class()
    
    # Macro metrics (mean across all classes)
    iou_macro = iou_per_class.mean().item()
    dice_macro = dice_per_class.mean().item()
    
    # Explicit metrics for important classes
    iou_major = iou_per_class[3].item() if num_classes > 3 else 0.0
    dice_major = dice_per_class[3].item() if num_classes > 3 else 0.0
    iou_destroyed = iou_per_class[4].item() if num_classes > 4 else 0.0
    dice_destroyed = dice_per_class[4].item() if num_classes > 4 else 0.0
    
    return {
        'iou_per_class': iou_per_class.cpu().tolist(),
        'dice_per_class': dice_per_class.cpu().tolist(),
        'iou_macro': iou_macro,
        'dice_macro': dice_macro,
        'iou_major': iou_major,
        'dice_major': dice_major,
        'iou_destroyed': iou_destroyed,
        'dice_destroyed': dice_destroyed,
    }


# ============================================================================
# Utility Functions
# ============================================================================

def get_predicted_classes(logits: torch.Tensor) -> torch.Tensor:
    """Get predicted class indices from logits.
    
    Args:
        logits: Model output logits [N, C, H, W]
    
    Returns:
        Predicted class indices [N, H, W]
    """
    return torch.argmax(logits, dim=1)


def compute_metrics_batch(
    logits: torch.Tensor,
    target: torch.Tensor,
    task: str,
    num_classes: int,
    ignore_index: Optional[int] = None,
    confusion_matrix: Optional[ConfusionMatrix] = None
) -> Dict[str, float]:
    """Compute metrics for a batch of predictions.
    
    Convenience function that handles logits -> predictions conversion.
    
    Args:
        logits: Model output logits [N, C, H, W]
        target: Ground truth class indices [N, H, W]
        task: Task name ('Land_Cover' or 'Damage')
        num_classes: Number of classes
        ignore_index: Class index to ignore (for Land_Cover, default: 6)
        confusion_matrix: Optional pre-initialized ConfusionMatrix to update
    
    Returns:
        Dictionary with task-specific metrics.
    """
    pred = get_predicted_classes(logits)
    
    if task.lower() in ['land_cover', 'deepglobe']:
        if ignore_index is None:
            ignore_index = 6
        return compute_land_cover_metrics(
            pred, target, num_classes, ignore_index, confusion_matrix
        )
    elif task.lower() in ['damage', 'xbd']:
        return compute_damage_metrics(
            pred, target, num_classes, confusion_matrix
        )
    else:
        raise ValueError(f"Unknown task: {task}. Expected 'Land_Cover' or 'Damage'.")


# ============================================================================
# Metric Accumulator Classes
# ============================================================================

class MetricAccumulator:
    """Accumulates metrics across batches for a single task."""
    
    def __init__(self, task: str, num_classes: int, ignore_index: Optional[int] = None):
        """Initialize metric accumulator.
        
        Args:
            task: Task name ('Land_Cover' or 'Damage')
            num_classes: Number of classes
            ignore_index: Class index to ignore (for Land_Cover)
        """
        self.task = task
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.confusion_matrix = ConfusionMatrix(
            num_classes, ignore_index, device='cpu'
        )
    
    def update(self, logits: torch.Tensor, target: torch.Tensor):
        """Update metrics with a batch.
        
        Args:
            logits: Model output logits [N, C, H, W]
            target: Ground truth class indices [N, H, W]
        """
        # Shape assertions for debugging
        assert logits.dim() == 4, f"Expected logits [N,C,H,W], got {logits.shape}"
        assert target.dim() == 3, f"Expected masks [N,H,W], got {target.shape}"
        assert logits.shape[0] == target.shape[0], f"Batch size mismatch: logits {logits.shape[0]} vs target {target.shape[0]}"
        assert logits.shape[2:] == target.shape[1:], f"Spatial size mismatch: logits {logits.shape[2:]} vs target {target.shape[1:]}"
        
        pred = get_predicted_classes(logits)
        self.confusion_matrix.update(pred.cpu(), target.cpu())
    
    def compute(self) -> Dict[str, float]:
        """Compute and return accumulated metrics.
        
        Returns:
            Dictionary with task-specific metrics.
        """
        # Compute directly from accumulated confusion matrix (do not update it)
        iou_per_class = self.confusion_matrix.compute_iou_per_class()
        dice_per_class = self.confusion_matrix.compute_dice_per_class()
        
        if self.task.lower() in ['land_cover', 'deepglobe']:
            # Exclude ignore_index from mean computation
            valid_classes = list(range(self.num_classes))
            if self.ignore_index is not None and self.ignore_index < self.num_classes:
                valid_classes.remove(self.ignore_index)
            
            valid_iou = iou_per_class[valid_classes]
            valid_dice = dice_per_class[valid_classes]
            
            # Compute mean metrics (excluding ignore_index)
            mIoU = valid_iou.mean().item()
            dice_macro = valid_dice.mean().item()
            pixel_accuracy = self.confusion_matrix.compute_pixel_accuracy()
            
            return {
                'iou_per_class': iou_per_class.cpu().tolist(),
                'mIoU': mIoU,
                'dice_macro': dice_macro,
                'pixel_accuracy': pixel_accuracy,
            }
        elif self.task.lower() in ['damage', 'xbd']:
            # Macro metrics (mean across all classes)
            iou_macro = iou_per_class.mean().item()
            dice_macro = dice_per_class.mean().item()
            
            # Explicit metrics for important classes
            iou_major = iou_per_class[3].item() if self.num_classes > 3 else 0.0
            dice_major = dice_per_class[3].item() if self.num_classes > 3 else 0.0
            iou_destroyed = iou_per_class[4].item() if self.num_classes > 4 else 0.0
            dice_destroyed = dice_per_class[4].item() if self.num_classes > 4 else 0.0
            
            return {
                'iou_per_class': iou_per_class.cpu().tolist(),
                'dice_per_class': dice_per_class.cpu().tolist(),
                'iou_macro': iou_macro,
                'dice_macro': dice_macro,
                'iou_major': iou_major,
                'dice_major': dice_major,
                'iou_destroyed': iou_destroyed,
                'dice_destroyed': dice_destroyed,
            }
        else:
            raise ValueError(f"Unknown task: {self.task}")
    
    def reset(self):
        """Reset accumulated metrics."""
        self.confusion_matrix.reset()



