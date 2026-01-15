# src/losses/losses.py
"""Loss functions for multi-task segmentation.

Rationale for Dice + Focal Loss:
- Dice Loss: Complements CrossEntropy by directly optimizing the IoU metric, which is
  the primary evaluation metric for segmentation tasks. Helps with class imbalance
  by focusing on overlap rather than pixel-wise accuracy.
- Focal Loss: Addresses severe class imbalance (e.g., rare "Destroyed" class in xBD
  dataset). Down-weights easy examples and focuses learning on hard, misclassified
  examples. Particularly important for xBD where "Destroyed" buildings are <5% of pixels.
- Combined approach: CE provides stable gradients, Dice optimizes IoU directly,
  Focal handles rare classes. Default weights (CE + 0.5*Dice + 0.5*Focal for xBD)
  balance these complementary objectives.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict
import math


class SoftDiceLoss(nn.Module):
    """Multi-class Soft Dice Loss (differentiable).
    
    Computes Dice coefficient using softmax probabilities and averages over
    valid classes (excluding ignore_index).
    """
    
    def __init__(self, ignore_index: int = None, smooth: float = 1e-6):
        """Initialize SoftDiceLoss.
        
        Args:
            ignore_index: Class index to ignore in loss computation
            smooth: Smoothing term to avoid division by zero
        """
        super().__init__()
        self.ignore_index = ignore_index
        self.smooth = smooth
    
    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute Dice loss.
        
        Args:
            logits: Model output [B, C, H, W]
            target: Ground truth [B, H, W] with class indices
        
        Returns:
            Scalar loss tensor (1 - dice_coefficient)
        """
        # Cast target to long for safety
        target = target.long()
        
        # Get softmax probabilities
        probs = F.softmax(logits, dim=1)  # [B, C, H, W]
        num_classes = probs.shape[1]
        
        # Validate non-ignore pixels and prepare target for one_hot
        if self.ignore_index is not None:
            valid_mask_bool = (target != self.ignore_index)
            if valid_mask_bool.any():
                t = target[valid_mask_bool]
                if (t.min() < 0) or (t.max() >= num_classes):
                    raise ValueError(f"Target has invalid class ids: min={t.min().item()} max={t.max().item()} C={num_classes}")
            target_for_oh = target.clone()
            target_for_oh[~valid_mask_bool] = 0  # Clamp ignore pixels to 0 (will be masked out anyway)
            valid_mask = valid_mask_bool.float()  # [B, H, W]
        else:
            if (target.min() < 0) or (target.max() >= num_classes):
                raise ValueError(f"Target has invalid class ids: min={target.min().item()} max={target.max().item()} C={num_classes}")
            target_for_oh = target
            valid_mask = torch.ones_like(target, dtype=torch.float)  # [B, H, W]
        
        # Create one-hot encoding for validated target
        target_one_hot = F.one_hot(target_for_oh, num_classes).permute(0, 3, 1, 2).float()  # [B, C, H, W]
        
        # Apply valid mask to exclude ignore_index pixels
        valid_mask_expanded = valid_mask.unsqueeze(1)  # [B, 1, H, W]
        probs = probs * valid_mask_expanded
        target_one_hot = target_one_hot * valid_mask_expanded
        
        # Flatten spatial dimensions
        probs_flat = probs.view(probs.shape[0], probs.shape[1], -1)  # [B, C, H*W]
        target_flat = target_one_hot.view(target_one_hot.shape[0], target_one_hot.shape[1], -1)  # [B, C, H*W]
        
        # Compute intersection and union per class
        intersection = (probs_flat * target_flat).sum(dim=2)  # [B, C]
        union = probs_flat.sum(dim=2) + target_flat.sum(dim=2)  # [B, C]
        
        # Compute Dice per class
        dice_per_class = (2.0 * intersection + self.smooth) / (union + self.smooth)  # [B, C]
        
        # Compute which classes are present in target (after masking ignore pixels)
        target_sum_per_class = target_flat.sum(dim=2)  # [B, C]
        present = (target_sum_per_class > 0).float()   # [B, C]

        # Exclude ignore_index class from averaging (if it's a real class id)
        if self.ignore_index is not None and 0 <= self.ignore_index < num_classes:
            present[:, self.ignore_index] = 0.0

        # Average dice over present classes only (per-sample), then batch mean
        dice_per_class = dice_per_class * present
        denom = present.sum(dim=1).clamp_min(1.0)  # avoid divide by zero
        dice = dice_per_class.sum(dim=1) / denom
        
        # Return 1 - dice (loss) averaged over batch
        return (1.0 - dice).mean()


class FocalLoss(nn.Module):
    """Multi-class Focal Loss for handling class imbalance.
    
    Focal loss is computed as: focal = alpha * (1 - pt)^gamma * ce
    where pt is the probability of the true class.
    """
    
    def __init__(self, gamma: float = 2.0, alpha: float = None, ignore_index: int = None):
        """Initialize FocalLoss.
        
        Args:
            gamma: Focusing parameter (higher gamma = more focus on hard examples)
            alpha: Weighting factor (None = no alpha weighting, float = scalar weight)
            ignore_index: Class index to ignore in loss computation
        """
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.ignore_index = ignore_index
    
    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute Focal loss.
        
        Args:
            logits: Model output [B, C, H, W]
            target: Ground truth [B, H, W] with class indices
        
        Returns:
            Scalar loss tensor
        """
        # Cast target to long for safety
        target = target.long()
        
        # Create valid mask for ignore_index pixels
        if self.ignore_index is not None:
            valid_mask = (target != self.ignore_index)  # [B, H, W]
        else:
            valid_mask = torch.ones_like(target, dtype=torch.bool)  # [B, H, W]
        
        # For ignore_index pixels, we need to compute CE but then mask them out
        # Use a temporary target where ignore_index is replaced with a valid class for CE computation
        # (we'll mask the result anyway, so the value doesn't matter)
        target_for_ce = target.clone()
        if self.ignore_index is not None:
            # Replace ignore_index with 0 temporarily (will be masked out anyway)
            target_for_ce[~valid_mask] = 0
        
        # Compute cross-entropy loss per pixel (reduction='none')
        ce_loss = F.cross_entropy(logits, target_for_ce, reduction='none')  # [B, H, W]
        
        # Get probabilities of true class: pt = exp(-ce)
        pt = torch.exp(-ce_loss)  # [B, H, W] - probability of true class
        
        # Compute focal loss: (1 - pt)^gamma * ce
        focal_loss = ((1.0 - pt) ** self.gamma) * ce_loss  # [B, H, W]
        
        # Apply alpha if provided (scalar weight)
        if self.alpha is not None:
            focal_loss = self.alpha * focal_loss
        
        # Mask out ignore_index pixels and compute mean over valid pixels only
        focal_loss = focal_loss * valid_mask.float()  # [B, H, W]
        valid_count = valid_mask.float().sum()
        if valid_count > 0:
            return focal_loss.sum() / valid_count
        else:
            # No valid pixels, return zero loss
            return torch.tensor(0.0, device=logits.device, dtype=logits.dtype, requires_grad=True)


def compute_dg_class_weights(
    class_percentages: Dict[int, float],
    scheme: str = "log_inv",
    k: float = 1.02,
    device: Optional[torch.device] = None
) -> torch.Tensor:
    """Compute DeepGlobe class weights from class percentages.
    
    Args:
        class_percentages: Dict mapping class_id (0-6) to percentage (0-100)
        scheme: Weight computation scheme ("log_inv" or "inv_norm")
        k: Parameter for log_inv scheme
        device: Device to create tensor on (None = CPU)
    
    Returns:
        Weight tensor of shape [7] with weights for classes 0-6
        Weight[6] is set to 0.0 (ignore_index, won't affect loss)
    """
    num_classes = 7
    weights = torch.zeros(num_classes, dtype=torch.float32, device=device)
    
    # Extract percentages for classes 0-5 (ignore class 6)
    p_values = []
    eps = 1e-6  # Epsilon for clamping and division safety
    for c in range(6):
        p_c = class_percentages.get(c, 0.0) / 100.0  # Convert percentage to fraction
        p_c = max(p_c, eps)  # Clamp to avoid division edge cases
        p_values.append(p_c)
    
    if scheme == "log_inv":
        # Log inverse: w_c = 1 / log(k + p_c)
        # Using math.log for Python float computation, then convert to tensor
        raw_weights = [1.0 / math.log(k + p_c) for p_c in p_values]
    elif scheme == "inv_norm":
        # Inverse frequency with clipping
        raw_weights = [1.0 / (p_c + eps) for p_c in p_values]
        # Clip max weight to 5.0
        raw_weights = [min(w, 5.0) for w in raw_weights]
    else:
        raise ValueError(f"Unknown weight scheme: {scheme}")
    
    # Normalize weights: divide by mean so average weight is ~1
    mean_weight = sum(raw_weights) / len(raw_weights)
    normalized_weights = [w / mean_weight for w in raw_weights]
    
    # Assign to tensor (classes 0-5)
    for c in range(6):
        weights[c] = float(normalized_weights[c])
    
    # Set weight[6] = 0.0 (ignore_index, won't affect loss)
    weights[6] = 0.0
    
    return weights


class DeepGlobeLoss(nn.Module):
    """Combined loss for DeepGlobe task.
    
    Default: CE + 0.5*Dice (Focal OFF by default)
    Supports class-weighted CrossEntropy for handling class imbalance.
    """
    
    def __init__(
        self,
        use_dice: bool = True,
        dice_weight: float = 0.5,
        use_focal: bool = False,
        focal_weight: float = 0.0,
        focal_gamma: float = 2.0,
        focal_alpha: float = None,
        dg_use_class_weights: bool = True,
        dg_class_weights: Optional[torch.Tensor] = None,
        dg_weight_scheme: str = "log_inv",
        dg_weight_k: float = 1.02
    ):
        """Initialize DeepGlobeLoss.
        
        Args:
            use_dice: Whether to include Dice loss
            dice_weight: Weight for Dice loss component
            use_focal: Whether to include Focal loss
            focal_weight: Weight for Focal loss component
            focal_gamma: Gamma parameter for Focal loss
            focal_alpha: Alpha parameter for Focal loss (None = no alpha)
            dg_use_class_weights: Whether to use class weights for CE loss
            dg_class_weights: Explicit class weights tensor (length 7). If None, weights
                             are computed from dg_class_percentages using dg_weight_scheme
            dg_weight_scheme: Weight computation scheme ("log_inv" or "inv_norm")
            dg_weight_k: Parameter for log_inv scheme (used in 1/log(k + p_c))
        """
        super().__init__()
        self.use_dice = use_dice
        self.dice_weight = dice_weight
        self.use_focal = use_focal
        self.focal_weight = focal_weight
        self.dg_use_class_weights = dg_use_class_weights
        self.dg_weight_scheme = dg_weight_scheme
        self.dg_weight_k = dg_weight_k
        
        # Safety checks for class weights
        if dg_class_weights is not None:
            # Assert: must be a 1D tensor of length 7
            assert isinstance(dg_class_weights, torch.Tensor), \
                f"dg_class_weights must be a torch.Tensor, got {type(dg_class_weights)}"
            assert dg_class_weights.dim() == 1, \
                f"dg_class_weights must be 1D tensor, got shape {dg_class_weights.shape}"
            assert dg_class_weights.shape[0] == 7, \
                f"dg_class_weights must have length 7, got length {dg_class_weights.shape[0]}"
            
            # Ensure weight[6] == 0.0 (ignore_index=6)
            if dg_class_weights[6].item() != 0.0:
                dg_class_weights = dg_class_weights.clone()
                dg_class_weights[6] = 0.0
        
        # Store class weights as registered buffer (device-safe, moves with model.to(device))
        # Only register buffer when we have a real tensor (registering None is unsafe)
        if dg_use_class_weights and dg_class_weights is not None:
            self.register_buffer("ce_weight", dg_class_weights)
        else:
            self.ce_weight = None
        
        # Initialize loss components (CE will use functional API with weight parameter)
        if self.use_dice:
            self.dice_loss = SoftDiceLoss(ignore_index=6)
        
        if self.use_focal:
            self.focal_loss = FocalLoss(gamma=focal_gamma, alpha=focal_alpha, ignore_index=6)
    
    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute combined loss.
        
        Args:
            logits: Model output [B, 7, H, W]
            target: Ground truth [B, H, W] with values in [0..6]
        
        Returns:
            Scalar loss tensor
        """
        # Use functional cross-entropy with weight parameter (device-safe via registered buffer)
        # self.ce_weight is a registered buffer, so it automatically moves with model.to(device)
        ce_loss = F.cross_entropy(logits, target, weight=self.ce_weight, ignore_index=6)
        loss = ce_loss
        
        if self.use_dice:
            loss = loss + self.dice_weight * self.dice_loss(logits, target)
        
        if self.use_focal:
            loss = loss + self.focal_weight * self.focal_loss(logits, target)
        
        return loss


class XBDLoss(nn.Module):
    """Combined loss for xBD task.
    
    Default: CE + 0.5*Dice + 0.5*Focal (Focal ON for rare Destroyed class)
    """
    
    def __init__(
        self,
        use_dice: bool = True,
        dice_weight: float = 0.5,
        use_focal: bool = True,
        focal_weight: float = 0.5,
        focal_gamma: float = 2.0,
        focal_alpha: float = None
    ):
        """Initialize XBDLoss.
        
        Args:
            use_dice: Whether to include Dice loss
            dice_weight: Weight for Dice loss component
            use_focal: Whether to include Focal loss
            focal_weight: Weight for Focal loss component
            focal_gamma: Gamma parameter for Focal loss
            focal_alpha: Alpha parameter for Focal loss (None = no alpha)
        """
        super().__init__()
        self.use_dice = use_dice
        self.dice_weight = dice_weight
        self.use_focal = use_focal
        self.focal_weight = focal_weight
        
        # Initialize loss components
        self.ce_loss = nn.CrossEntropyLoss()
        
        if self.use_dice:
            self.dice_loss = SoftDiceLoss(ignore_index=None)
        
        if self.use_focal:
            self.focal_loss = FocalLoss(gamma=focal_gamma, alpha=focal_alpha, ignore_index=None)
    
    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute combined loss.
        
        Args:
            logits: Model output [B, 5, H, W]
            target: Ground truth [B, H, W] with values in [0..4]
        
        Returns:
            Scalar loss tensor
        """
        loss = self.ce_loss(logits, target)
        
        if self.use_dice:
            loss = loss + self.dice_weight * self.dice_loss(logits, target)
        
        if self.use_focal:
            loss = loss + self.focal_weight * self.focal_loss(logits, target)
        
        return loss
