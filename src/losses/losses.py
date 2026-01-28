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
from typing import Optional, Dict, List, Tuple, Union
import math


class SoftDiceLoss(nn.Module):
    """Multi-class Soft Dice Loss (differentiable).
    
    Computes Dice coefficient using softmax probabilities and averages over
    valid classes (excluding ignore_index).
    """
    
    def __init__(self, ignore_index: int = None, smooth: float = 1e-4):
        """Initialize SoftDiceLoss.

        Args:
            ignore_index: Class index to ignore in loss computation
            smooth: Smoothing term to avoid division by zero (1e-4 for AMP compatibility)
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
        # Clamp to valid range [0, 1] to prevent any numerical edge cases
        loss = (1.0 - dice).mean()
        return loss.clamp(min=0.0, max=1.0)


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

        # Clamp ce_loss for numerical stability (prevents Inf/NaN with AMP float16)
        # This must happen BEFORE any use of ce_loss to prevent NaN propagation
        ce_loss = ce_loss.clamp(max=100.0)

        # Get probabilities of true class: pt = exp(-ce)
        # Extra safety clamp for exp() to prevent underflow
        pt = torch.exp(-ce_loss.clamp(max=50.0))  # [B, H, W] - probability of true class

        # Compute focal loss: (1 - pt)^gamma * ce
        focal_loss = ((1.0 - pt) ** self.gamma) * ce_loss  # [B, H, W]
        
        # Apply alpha if provided (scalar weight)
        if self.alpha is not None:
            if isinstance(self.alpha, torch.Tensor):
                alpha_vec = self.alpha.to(logits.device)
                alpha_vec = alpha_vec.view(-1)
                # Gather per-pixel alpha weights
                alpha_per_pixel = alpha_vec[target_for_ce.view(-1)].view_as(target_for_ce)
                focal_loss = focal_loss * alpha_per_pixel
            else:
                focal_loss = self.alpha * focal_loss
        
        # Mask out ignore_index pixels and compute mean over valid pixels only
        focal_loss = focal_loss * valid_mask.float()  # [B, H, W]
        valid_count = valid_mask.float().sum()
        if valid_count > 0:
            result = focal_loss.sum() / valid_count
            # Clamp final output to prevent extreme values with AMP float16
            return result.clamp(max=100.0)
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


def compute_xbd_class_weights(
    class_percentages: Dict[int, float],
    scheme: str = "log_inv",
    k: float = 1.02,
    max_weight: float = 5.0,
    device: Optional[torch.device] = None
) -> torch.Tensor:
    """Compute xBD class weights from class percentages (classes 0-4)."""
    num_classes = 5
    weights = torch.zeros(num_classes, dtype=torch.float32, device=device)

    p_values = []
    eps = 1e-6
    for c in range(num_classes):
        p_c = class_percentages.get(c, 0.0) / 100.0
        p_c = max(p_c, eps)
        p_values.append(p_c)

    if scheme == "log_inv":
        raw_weights = [1.0 / math.log(k + p_c) for p_c in p_values]
    elif scheme == "inv_norm":
        raw_weights = [1.0 / (p_c + eps) for p_c in p_values]
    else:
        raise ValueError(f"Unknown weight scheme: {scheme}")

    raw_weights = [min(w, max_weight) for w in raw_weights]
    mean_weight = sum(raw_weights) / len(raw_weights)
    normalized_weights = [w / mean_weight for w in raw_weights]

    for c in range(num_classes):
        weights[c] = float(normalized_weights[c])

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
            # Use larger smooth value (1e-4) for AMP float16 compatibility
            self.dice_loss = SoftDiceLoss(ignore_index=6, smooth=1e-4)

        if self.use_focal:
            self.focal_loss = FocalLoss(gamma=focal_gamma, alpha=focal_alpha, ignore_index=6)
    
    def forward(
        self, 
        logits: torch.Tensor, 
        target: torch.Tensor,
        return_components: bool = False
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute combined loss.
        
        Args:
            logits: Model output [B, 7, H, W]
            target: Ground truth [B, H, W] with values in [0..6]
            return_components: If True, return dict with individual loss components
                               {'ce': ..., 'dice': ..., 'focal': ..., 'total': ...}
        
        Returns:
            If return_components=False: Scalar loss tensor
            If return_components=True: Dict with 'ce', 'dice', 'focal', 'total' keys
        """
        components = {}
        
        # Guard: if all pixels are ignore_index, skip CE/Dice to avoid NaN.
        # Use a zero loss connected to logits for a valid backward pass.
        if (target != 6).sum() == 0:
            zero_loss = logits.sum() * 0.0
            if return_components:
                return {'ce': zero_loss, 'dice': zero_loss, 'focal': zero_loss, 'total': zero_loss}
            return zero_loss

        # Use functional cross-entropy with weight parameter (device-safe via registered buffer)
        # self.ce_weight is a registered buffer, so it automatically moves with model.to(device)
        ce_loss = F.cross_entropy(logits, target, weight=self.ce_weight, ignore_index=6)
        # Clamp CE loss to prevent Inf/NaN with AMP float16
        ce_loss = ce_loss.clamp(max=100.0)
        components['ce'] = ce_loss
        loss = ce_loss

        if self.use_dice:
            dice_loss = self.dice_loss(logits, target)
            # Clamp dice loss component
            dice_loss = dice_loss.clamp(max=100.0)
            components['dice'] = dice_loss
            loss = loss + self.dice_weight * dice_loss
        else:
            components['dice'] = torch.tensor(0.0, device=logits.device)

        if self.use_focal:
            focal_loss = self.focal_loss(logits, target)
            # Clamp focal loss component
            focal_loss = focal_loss.clamp(max=100.0)
            components['focal'] = focal_loss
            loss = loss + self.focal_weight * focal_loss
        else:
            components['focal'] = torch.tensor(0.0, device=logits.device)

        # Final safety clamp on combined loss
        total_loss = loss.clamp(max=100.0)
        components['total'] = total_loss
        
        if return_components:
            return components
        return total_loss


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
        focal_alpha: float = None,
        class_weights: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.1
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
        self.label_smoothing = label_smoothing

        if class_weights is not None:
            if not isinstance(class_weights, torch.Tensor):
                raise TypeError(f"class_weights must be a torch.Tensor, got {type(class_weights)}")
            if class_weights.dim() != 1 or class_weights.shape[0] != 5:
                raise ValueError(f"class_weights must be shape [5], got {class_weights.shape}")
            self.register_buffer("ce_weight", class_weights)
        else:
            self.ce_weight = None

        # Initialize loss components (CE computed in forward for weight support)

        if self.use_dice:
            # Use larger smooth value (1e-4) for AMP float16 compatibility
            self.dice_loss = SoftDiceLoss(ignore_index=None, smooth=1e-4)

        if self.use_focal:
            self.focal_loss = FocalLoss(gamma=focal_gamma, alpha=focal_alpha, ignore_index=None)

    def forward(
        self, 
        logits: torch.Tensor, 
        target: torch.Tensor,
        return_components: bool = False
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute combined loss.

        Args:
            logits: Model output [B, 5, H, W]
            target: Ground truth [B, H, W] with values in [0..4]
            return_components: If True, return dict with individual loss components
                               {'ce': ..., 'dice': ..., 'focal': ..., 'total': ...}

        Returns:
            If return_components=False: Scalar loss tensor
            If return_components=True: Dict with 'ce', 'dice', 'focal', 'total' keys
        """
        components = {}
        
        ce_loss = F.cross_entropy(
            logits,
            target,
            weight=self.ce_weight,
            label_smoothing=self.label_smoothing
        )
        # Clamp CE loss to prevent Inf/NaN with AMP float16
        ce_loss = ce_loss.clamp(max=100.0)
        components['ce'] = ce_loss
        loss = ce_loss

        if self.use_dice:
            dice_loss = self.dice_loss(logits, target)
            # Clamp dice loss component
            dice_loss = dice_loss.clamp(max=100.0)
            components['dice'] = dice_loss
            loss = loss + self.dice_weight * dice_loss
        else:
            components['dice'] = torch.tensor(0.0, device=logits.device)

        if self.use_focal:
            focal_loss = self.focal_loss(logits, target)
            # Clamp focal loss component
            focal_loss = focal_loss.clamp(max=100.0)
            components['focal'] = focal_loss
            loss = loss + self.focal_weight * focal_loss
        else:
            components['focal'] = torch.tensor(0.0, device=logits.device)

        # Final safety clamp on combined loss
        total_loss = loss.clamp(max=100.0)
        components['total'] = total_loss
        
        if return_components:
            return components
        return total_loss


class CEDiceLovaszLoss(nn.Module):
    """Combined CE + Dice + Lovasz loss with optional Lovasz ramp.

    Intended for Stage B once predictions are stable. Lovasz can be ramped
    from 0.0 to full weight to avoid early instability.
    """

    def __init__(
        self,
        num_classes: int,
        ignore_index: Optional[int] = None,
        dice_weight: float = 0.5,
        lovasz_weight: float = 0.3,
        lovasz_classes: str = "present",
        class_weights: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0
    ):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.dice_weight = dice_weight
        self.lovasz_weight = lovasz_weight
        self.label_smoothing = float(label_smoothing or 0.0)
        self.lovasz_scale = 1.0

        if class_weights is not None:
            if not isinstance(class_weights, torch.Tensor):
                raise TypeError(f"class_weights must be a torch.Tensor, got {type(class_weights)}")
            if class_weights.dim() != 1 or class_weights.shape[0] != num_classes:
                raise ValueError(f"class_weights must be shape [{num_classes}], got {class_weights.shape}")
            self.register_buffer("ce_weight", class_weights)
        else:
            self.ce_weight = None

        self.dice_loss = SoftDiceLoss(ignore_index=ignore_index, smooth=1e-4)
        from .lovasz import LovaszSoftmaxLoss
        self.lovasz = LovaszSoftmaxLoss(classes=lovasz_classes, ignore_index=ignore_index)

    def set_lovasz_scale(self, scale: float):
        """Set scaling factor for Lovasz component (0.0..1.0)."""
        try:
            scale_value = float(scale)
        except Exception as exc:
            raise TypeError(f"lovasz_scale must be a float, got {scale}") from exc
        self.lovasz_scale = max(0.0, scale_value)

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        return_components: bool = False
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        components = {}
        loss = torch.tensor(0.0, device=logits.device, dtype=logits.dtype)

        if self.ignore_index is not None and (target != self.ignore_index).sum() == 0:
            zero_loss = logits.sum() * 0.0
            if return_components:
                return {'ce': zero_loss, 'dice': zero_loss, 'lovasz': zero_loss, 'total': zero_loss}
            return zero_loss

        ce_loss = F.cross_entropy(
            logits,
            target,
            weight=self.ce_weight,
            ignore_index=self.ignore_index if self.ignore_index is not None else -100,
            label_smoothing=self.label_smoothing
        )
        ce_loss = ce_loss.clamp(max=100.0)
        components['ce'] = ce_loss
        loss = loss + ce_loss

        dice_loss = self.dice_loss(logits, target).clamp(max=100.0)
        components['dice'] = dice_loss
        loss = loss + self.dice_weight * dice_loss

        if self.lovasz is not None and self.lovasz_scale > 0.0:
            lovasz_loss = self.lovasz(logits, target).clamp(max=100.0)
            components['lovasz'] = lovasz_loss
            loss = loss + (self.lovasz_weight * self.lovasz_scale) * lovasz_loss
        else:
            components['lovasz'] = torch.tensor(0.0, device=logits.device)

        total_loss = loss.clamp(max=100.0)
        components['total'] = total_loss
        if return_components:
            return components
        return total_loss


# =============================================================================
# Advanced Loss Functions (Phase 2 Enhancements)
# =============================================================================

class UnifiedFocalLoss(nn.Module):
    """Unified Focal Loss with asymmetric focusing for improved class imbalance handling.

    Based on: "Unified Focal Loss for Dense Object Detection" (2021)

    This loss combines ideas from focal loss and asymmetric loss to provide
    better handling of class imbalance through:
    - Focal term: (1 - pt)^gamma to focus on hard examples
    - Asymmetric term: delta parameter for precision/recall trade-off

    The loss is computed as:
        L = -alpha * (1 - pt)^gamma * log(pt)  for positive samples
        L = -(1 - alpha) * pt^gamma * log(1 - pt)  for negative samples

    With asymmetric focusing controlled by delta.

    Args:
        alpha: Weight for positive class (default: 0.25)
        gamma: Focusing parameter (default: 2.0)
        delta: Asymmetry parameter (0.5 = symmetric, >0.5 = precision focus)
        ignore_index: Class to ignore in loss computation
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        delta: float = 0.6,
        ignore_index: Optional[int] = None
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.delta = delta
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute Unified Focal Loss.

        Args:
            logits: Model output [B, C, H, W]
            target: Ground truth [B, H, W] with class indices

        Returns:
            Scalar loss tensor
        """
        target = target.long()
        num_classes = logits.shape[1]

        # Get softmax probabilities
        probs = F.softmax(logits, dim=1)  # [B, C, H, W]

        # Create valid mask for ignore_index
        if self.ignore_index is not None:
            valid_mask = (target != self.ignore_index)
        else:
            valid_mask = torch.ones_like(target, dtype=torch.bool)

        # Prepare target for one-hot encoding
        target_for_oh = target.clone()
        if self.ignore_index is not None:
            target_for_oh[~valid_mask] = 0

        # One-hot encode target
        target_one_hot = F.one_hot(target_for_oh, num_classes).permute(0, 3, 1, 2).float()  # [B, C, H, W]

        # Compute focal weights
        # For positive samples: weight = (1 - p)^gamma
        # For negative samples: weight = p^gamma (asymmetric with delta)

        # Positive focal weight
        positive_weight = (1.0 - probs) ** self.gamma  # [B, C, H, W]

        # Negative focal weight (asymmetric)
        negative_weight = probs ** (self.gamma * self.delta)  # [B, C, H, W]

        # Compute log probabilities (clamped for numerical stability with AMP float16)
        # Using 1e-5 with max bound to prevent extreme log values that cause gradient overflow
        # log(1e-5) = -11.5, which is less extreme than log(1e-4) = -9.2
        log_probs = torch.log(probs.clamp(min=1e-5, max=1.0))
        log_1_minus_probs = torch.log((1.0 - probs).clamp(min=1e-5, max=1.0))

        # Compute loss per pixel per class
        # Positive: -alpha * (1-p)^gamma * log(p)
        positive_loss = -self.alpha * positive_weight * log_probs * target_one_hot

        # Negative: -(1-alpha) * p^(gamma*delta) * log(1-p)
        negative_loss = -(1.0 - self.alpha) * negative_weight * log_1_minus_probs * (1.0 - target_one_hot)

        # Combine
        loss = positive_loss + negative_loss  # [B, C, H, W]

        # Sum over classes
        loss = loss.sum(dim=1)  # [B, H, W]

        # Apply valid mask
        loss = loss * valid_mask.float()

        # Mean over valid pixels
        valid_count = valid_mask.float().sum()
        if valid_count > 0:
            result = loss.sum() / valid_count
            # Clamp final output to prevent extreme values with AMP float16
            return result.clamp(max=100.0)
        else:
            return torch.tensor(0.0, device=logits.device, dtype=logits.dtype, requires_grad=True)


class TopKDiceLoss(nn.Module):
    """TopK Dice Loss focusing on the hardest K% of pixels.

    Based on: "TopK Dice Loss for Medical Image Segmentation" (BMVC 2024)

    This loss computes Dice only on the top-K% hardest pixels (those with
    lowest confidence on the true class), which helps focus learning on
    the most challenging regions of the image.

    Args:
        k: Fraction of pixels to consider (0.0-1.0, default: 0.3 = 30% hardest)
        ignore_index: Class to ignore in loss computation
        smooth: Smoothing term for Dice computation
    """

    def __init__(
        self,
        k: float = 0.3,
        ignore_index: Optional[int] = None,
        smooth: float = 1e-4  # 1e-4 for AMP float16 compatibility
    ):
        super().__init__()
        if not 0.0 < k <= 1.0:
            raise ValueError(f"k must be in (0, 1], got {k}")
        self.k = k
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute TopK Dice Loss.

        Args:
            logits: Model output [B, C, H, W]
            target: Ground truth [B, H, W] with class indices

        Returns:
            Scalar loss tensor (1 - dice_coefficient)
        """
        target = target.long()
        B, C, H, W = logits.shape

        # Get softmax probabilities
        probs = F.softmax(logits, dim=1)  # [B, C, H, W]

        # Create valid mask
        if self.ignore_index is not None:
            valid_mask = (target != self.ignore_index)  # [B, H, W]
        else:
            valid_mask = torch.ones_like(target, dtype=torch.bool)

        # Get probability of true class for each pixel
        # Gather the probability at the target class
        target_for_gather = target.clone()
        if self.ignore_index is not None:
            target_for_gather[~valid_mask] = 0

        target_expanded = target_for_gather.unsqueeze(1)  # [B, 1, H, W]
        pt = torch.gather(probs, dim=1, index=target_expanded).squeeze(1)  # [B, H, W]

        # Flatten spatial dimensions
        pt_flat = pt.view(B, -1)  # [B, H*W]
        valid_flat = valid_mask.view(B, -1)  # [B, H*W]

        # Compute number of pixels to select per sample
        valid_counts = valid_flat.sum(dim=1)  # [B]
        k_counts = (valid_counts * self.k).long().clamp(min=1)  # [B]

        # Create hardness mask: select top-K% hardest pixels (lowest pt)
        # For simplicity, we use a per-batch approach
        hardness_mask = torch.zeros_like(pt_flat, dtype=torch.bool)  # [B, H*W]

        for b in range(B):
            if valid_counts[b] > 0:
                # Get valid pixel confidences
                valid_indices = valid_flat[b].nonzero(as_tuple=True)[0]
                valid_pt = pt_flat[b, valid_indices]

                # Select top-K hardest (lowest confidence)
                k_count = k_counts[b].item()
                if k_count > 0 and len(valid_pt) > 0:
                    k_count = min(k_count, len(valid_pt))
                    _, hardest_local_indices = torch.topk(valid_pt, k=k_count, largest=False)
                    hardest_global_indices = valid_indices[hardest_local_indices]
                    hardness_mask[b, hardest_global_indices] = True

        # Reshape mask back to spatial
        hardness_mask = hardness_mask.view(B, H, W)  # [B, H, W]

        # Prepare one-hot target
        target_for_oh = target.clone()
        if self.ignore_index is not None:
            target_for_oh[~valid_mask] = 0
        target_one_hot = F.one_hot(target_for_oh, C).permute(0, 3, 1, 2).float()  # [B, C, H, W]

        # Apply hardness mask
        mask_expanded = hardness_mask.unsqueeze(1).float()  # [B, 1, H, W]
        probs_masked = probs * mask_expanded
        target_masked = target_one_hot * mask_expanded

        # Compute Dice on masked pixels
        probs_flat = probs_masked.view(B, C, -1)  # [B, C, H*W]
        target_flat = target_masked.view(B, C, -1)  # [B, C, H*W]

        intersection = (probs_flat * target_flat).sum(dim=2)  # [B, C]
        union = probs_flat.sum(dim=2) + target_flat.sum(dim=2)  # [B, C]

        dice_per_class = (2.0 * intersection + self.smooth) / (union + self.smooth)  # [B, C]

        # Average over present classes
        target_sum = target_flat.sum(dim=2)  # [B, C]
        present = (target_sum > 0).float()

        if self.ignore_index is not None and 0 <= self.ignore_index < C:
            present[:, self.ignore_index] = 0.0

        dice_per_class = dice_per_class * present
        denom = present.sum(dim=1).clamp(min=1.0)
        dice = dice_per_class.sum(dim=1) / denom

        # Clamp to valid range [0, 1] to prevent any numerical edge cases
        loss = (1.0 - dice).mean()
        return loss.clamp(min=0.0, max=1.0)


class UncertaintyWeightedMTL(nn.Module):
    """Uncertainty-weighted multi-task learning loss.

    Based on: Kendall & Gal (2017) "Multi-Task Learning Using Uncertainty
    to Weigh Losses for Scene Geometry and Semantics"

    Learns task-specific log variance (log_sigma^2) parameters that
    automatically balance task losses. Higher uncertainty = lower weight.

    Loss formula:
        L = sum_i [ 1/(2*sigma_i^2) * L_i + log(sigma_i) ]
          = sum_i [ exp(-log_var_i) * L_i + 0.5 * log_var_i ]

    where log_var_i = log(sigma_i^2) is the learnable parameter.

    Args:
        num_tasks: Number of tasks to balance (default: 2)
        init_log_var: Initial value for log variance parameters
    """

    def __init__(self, num_tasks: int = 2, init_log_var: float = 0.0):
        super().__init__()

        # Learnable log variance for each task
        # Initialize to init_log_var (0 means sigma = 1, equal initial weights)
        self.log_vars = nn.Parameter(torch.full((num_tasks,), init_log_var))
        self.num_tasks = num_tasks

    def forward(
        self,
        losses: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute uncertainty-weighted combined loss.

        Args:
            losses: List of task losses [L_1, L_2, ...]

        Returns:
            combined_loss: Weighted sum of losses
            weights_info: Dict with current weights for logging
        """
        if len(losses) != self.num_tasks:
            raise ValueError(f"Expected {self.num_tasks} losses, got {len(losses)}")

        combined_loss = torch.tensor(0.0, device=losses[0].device, dtype=losses[0].dtype)
        weights_info = {}

        for i, (loss, log_var) in enumerate(zip(losses, self.log_vars)):
            # Clamp log_var to prevent exp() overflow/underflow with AMP float16
            # Range [-10, 10] gives precision in [exp(-10), exp(10)] ≈ [4.5e-5, 22026]
            log_var_clamped = log_var.clamp(min=-10.0, max=10.0)

            # Precision = 1 / sigma^2 = exp(-log_var)
            precision = torch.exp(-log_var_clamped)

            # Weighted loss + regularization
            # L_i = precision * loss + 0.5 * log_var
            weighted_loss = precision * loss + 0.5 * log_var_clamped
            combined_loss = combined_loss + weighted_loss

            # Log for monitoring (use clamped values for safety)
            weights_info[f'task_{i}_precision'] = precision.item()
            weights_info[f'task_{i}_log_var'] = log_var_clamped.item()
            weights_info[f'task_{i}_sigma'] = torch.exp(0.5 * log_var_clamped).item()

        return combined_loss, weights_info

    def get_task_weights(self) -> List[float]:
        """Get current task weights (precisions)."""
        with torch.no_grad():
            return [torch.exp(-lv.clamp(min=-10.0, max=10.0)).item() for lv in self.log_vars]


class AdvancedLoss(nn.Module):
    """Advanced composite loss combining CE, UnifiedFocal, TopKDice, and Lovász.

    This loss provides state-of-the-art performance for semantic segmentation
    by combining three complementary loss functions:

    1. UnifiedFocalLoss: Handles class imbalance with asymmetric focusing
    2. TopKDiceLoss: Focuses on hardest pixels for better boundary learning
    3. LovászSoftmaxLoss: Direct IoU optimization for metric alignment

    Combined loss:
        L = w_ce * L_ce + w_focal * L_unified_focal + w_topk * L_topk_dice + w_lovasz * L_lovasz

    This loss should be used for fine-tuning after initial convergence with
    simpler losses (CE + Dice), or when dealing with challenging datasets
    with severe class imbalance.

    Args:
        num_classes: Number of classes
        ignore_index: Class to ignore in loss computation
        use_ce: Whether to include CrossEntropy anchor term
        ce_weight: Weight for CrossEntropy term
        ce_class_weights: Optional class weights for CE (tensor length = num_classes)
        ce_label_smoothing: Optional label smoothing for CE (xBD only)
        use_unified_focal: Whether to include UnifiedFocalLoss
        unified_focal_alpha: Alpha for UnifiedFocalLoss
        unified_focal_gamma: Gamma for UnifiedFocalLoss
        unified_focal_delta: Delta (asymmetry) for UnifiedFocalLoss
        unified_focal_weight: Weight for UnifiedFocalLoss
        use_topk_dice: Whether to include TopKDiceLoss
        topk_k: K fraction for TopKDiceLoss
        topk_dice_weight: Weight for TopKDiceLoss
        use_lovasz: Whether to include LovászSoftmaxLoss
        lovasz_classes: "all" or "present" for LovászSoftmaxLoss
        lovasz_weight: Weight for LovászSoftmaxLoss
    """

    def __init__(
        self,
        num_classes: int,
        ignore_index: Optional[int] = None,
        use_ce: bool = True,
        ce_weight: float = 0.5,
        ce_class_weights: Optional[torch.Tensor] = None,
        ce_label_smoothing: float = 0.0,
        use_unified_focal: bool = True,
        unified_focal_alpha: float = 0.25,
        unified_focal_gamma: float = 2.0,
        unified_focal_delta: float = 0.6,
        unified_focal_weight: float = 0.5,
        use_topk_dice: bool = True,
        topk_k: float = 0.3,
        topk_dice_weight: float = 0.5,
        use_lovasz: bool = True,
        lovasz_classes: str = "present",
        lovasz_weight: float = 0.3,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.ignore_index = ignore_index

        # Store weights
        self.use_ce = use_ce
        self.ce_weight = ce_weight
        self.unified_focal_weight = unified_focal_weight
        self.topk_dice_weight = topk_dice_weight
        self.lovasz_weight = lovasz_weight
        self.advanced_scale = 1.0

        # Initialize loss components
        self.ce_label_smoothing = float(ce_label_smoothing or 0.0)
        self.unified_focal = None
        self.topk_dice = None
        self.lovasz = None

        if self.use_ce:
            if ce_class_weights is not None:
                if not isinstance(ce_class_weights, torch.Tensor):
                    raise TypeError(f"ce_class_weights must be a torch.Tensor, got {type(ce_class_weights)}")
                if ce_class_weights.dim() != 1 or ce_class_weights.shape[0] != num_classes:
                    raise ValueError(
                        f"ce_class_weights must be shape [{num_classes}], got {ce_class_weights.shape}"
                    )
                self.register_buffer("ce_class_weights", ce_class_weights)
            else:
                self.ce_class_weights = None

        if use_unified_focal:
            self.unified_focal = UnifiedFocalLoss(
                alpha=unified_focal_alpha,
                gamma=unified_focal_gamma,
                delta=unified_focal_delta,
                ignore_index=ignore_index
            )

        if use_topk_dice:
            self.topk_dice = TopKDiceLoss(
                k=topk_k,
                ignore_index=ignore_index
            )

        if use_lovasz:
            # Import here to avoid circular imports
            from .lovasz import LovaszSoftmaxLoss
            self.lovasz = LovaszSoftmaxLoss(
                classes=lovasz_classes,
                ignore_index=ignore_index
            )

    def set_advanced_scale(self, scale: float):
        """Set scaling factor for advanced components (focal/dice/lovasz only)."""
        try:
            scale_value = float(scale)
        except Exception as exc:
            raise TypeError(f"advanced_scale must be a float, got {scale}") from exc
        self.advanced_scale = max(0.0, scale_value)

    def forward(
        self, 
        logits: torch.Tensor, 
        target: torch.Tensor,
        return_components: bool = False
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute combined advanced loss.

        Args:
            logits: Model output [B, C, H, W]
            target: Ground truth [B, H, W] with class indices
            return_components: If True, return dict with individual loss components
                               {'unified_focal': ..., 'topk_dice': ..., 'lovasz': ..., 'total': ...}

        Returns:
            If return_components=False: Scalar loss tensor
            If return_components=True: Dict with loss component keys
        """
        components = {}
        loss = torch.tensor(0.0, device=logits.device, dtype=logits.dtype)

        if self.use_ce:
            if self.ignore_index is not None and (target != self.ignore_index).sum() == 0:
                ce_loss = logits.sum() * 0.0
            else:
                ce_loss = F.cross_entropy(
                    logits,
                    target,
                    weight=self.ce_class_weights,
                    ignore_index=self.ignore_index if self.ignore_index is not None else -100,
                    label_smoothing=self.ce_label_smoothing
                )
                ce_loss = ce_loss.clamp(max=100.0)
            components['ce'] = ce_loss
            loss = loss + self.ce_weight * ce_loss
        else:
            components['ce'] = torch.tensor(0.0, device=logits.device)

        advanced_scale = self.advanced_scale

        if self.unified_focal is not None:
            if advanced_scale > 0.0:
                focal_loss = self.unified_focal(logits, target)
                # Clamp each component to prevent Inf/NaN with AMP float16
                focal_loss = focal_loss.clamp(max=100.0)
                components['unified_focal'] = focal_loss
                loss = loss + (self.unified_focal_weight * advanced_scale) * focal_loss
            else:
                components['unified_focal'] = torch.tensor(0.0, device=logits.device)
        else:
            components['unified_focal'] = torch.tensor(0.0, device=logits.device)

        if self.topk_dice is not None:
            if advanced_scale > 0.0:
                topk_loss = self.topk_dice(logits, target)
                topk_loss = topk_loss.clamp(max=100.0)
                components['topk_dice'] = topk_loss
                loss = loss + (self.topk_dice_weight * advanced_scale) * topk_loss
            else:
                components['topk_dice'] = torch.tensor(0.0, device=logits.device)
        else:
            components['topk_dice'] = torch.tensor(0.0, device=logits.device)

        if self.lovasz is not None:
            if advanced_scale > 0.0:
                lovasz_loss = self.lovasz(logits, target)
                lovasz_loss = lovasz_loss.clamp(max=100.0)
                components['lovasz'] = lovasz_loss
                loss = loss + (self.lovasz_weight * advanced_scale) * lovasz_loss
            else:
                components['lovasz'] = torch.tensor(0.0, device=logits.device)
        else:
            components['lovasz'] = torch.tensor(0.0, device=logits.device)

        # Final safety clamp on combined loss
        total_loss = loss.clamp(max=100.0)
        components['total'] = total_loss
        
        if return_components:
            return components
        return total_loss


def create_loss_function(
    task: str,
    config: Dict,
    device: Optional[torch.device] = None
) -> nn.Module:
    """Factory function to create loss function from config.

    Args:
        task: Task name ("deepglobe" or "xbd")
        config: Configuration dictionary
        device: Device to create tensors on

    Returns:
        Loss function module

    Raises:
        ValueError: If task or loss_type is not recognized
    """
    task = task.lower()
    
    # =========================================================================
    # VALIDATION: Check for loss configuration ambiguity
    # =========================================================================
    use_advanced_flag = config.get("use_advanced_losses", False)
    loss_type_lc = config.get("loss_type_lc", "ce_dice").lower()
    loss_type_dmg = config.get("loss_type_dmg", "ce_dice_focal").lower()
    
    # Check for conflicting configuration
    if use_advanced_flag:
        if task == "deepglobe" and loss_type_lc != "advanced":
            print(f"[WARN] use_advanced_losses=True but loss_type_lc='{loss_type_lc}'. "
                  f"Overriding to 'advanced'. Set loss_type_lc='advanced' explicitly to silence this warning.")
        if task == "xbd" and loss_type_dmg != "advanced":
            print(f"[WARN] use_advanced_losses=True but loss_type_dmg='{loss_type_dmg}'. "
                  f"Overriding to 'advanced'. Set loss_type_dmg='advanced' explicitly to silence this warning.")
    
    # Check for class weights + advanced loss conflict
    dg_use_class_weights = config.get("dg_use_class_weights", False)
    xbd_use_class_weights = config.get("xbd_use_class_weights", False)
    
    effective_loss_type_lc = "advanced" if use_advanced_flag else loss_type_lc
    effective_loss_type_dmg = "advanced" if use_advanced_flag else loss_type_dmg
    
    adv_cfg = config.get("advanced_losses", {})
    adv_use_ce = adv_cfg.get("use_ce", True)
    if task == "deepglobe" and effective_loss_type_lc == "advanced" and dg_use_class_weights and not adv_use_ce:
        print("[WARN] AdvancedLoss CE anchor is disabled, so dg_use_class_weights=True will be IGNORED. "
              "Enable advanced_losses.use_ce or use loss_type_lc='ce_dice'/'ce_dice_focal' for class weights.")
    if task == "xbd" and effective_loss_type_dmg == "advanced" and xbd_use_class_weights and not adv_use_ce:
        print("[WARN] AdvancedLoss CE anchor is disabled, so xbd_use_class_weights=True will be IGNORED. "
              "Enable advanced_losses.use_ce or use loss_type_dmg='ce_dice'/'ce_dice_focal' for class weights.")

    if task == "deepglobe":
        loss_type = effective_loss_type_lc
        ignore_index = 6  # DeepGlobe ignore class
        num_classes = 7
        # Get class weights if available
        dg_class_weights = None
        if config.get("dg_use_class_weights", False):
            dg_class_weights = compute_dg_class_weights(
                config.get("dg_class_percentages", {}),
                scheme=config.get("dg_weight_scheme", "log_inv"),
                k=config.get("dg_weight_k", 1.02),
                device=device
            )
    elif task == "xbd":
        loss_type = effective_loss_type_dmg
        ignore_index = None  # xBD has no ignore class
        num_classes = 5
        dg_class_weights = None
        xbd_class_weights = None
        if config.get("xbd_use_class_weights", False):
            xbd_class_weights = compute_xbd_class_weights(
                config.get("xbd_class_percentages", {}),
                scheme=config.get("xbd_weight_scheme", "log_inv"),
                k=config.get("xbd_weight_k", 1.02),
                max_weight=config.get("xbd_weight_clip", 5.0),
                device=device
            )
    else:
        raise ValueError(f"Unknown task: {task}. Expected 'deepglobe' or 'xbd'.")

    loss_type = loss_type.lower()

    if loss_type == "ce_dice":
        # Basic CE + Dice loss
        if task == "deepglobe":
            return DeepGlobeLoss(
                use_dice=True,
                dice_weight=config.get("dice_weight", 0.5),
                use_focal=False,
                focal_weight=0.0,
                dg_use_class_weights=(dg_class_weights is not None),
                dg_class_weights=dg_class_weights
            )
        else:  # xbd
            return XBDLoss(
                use_dice=True,
                dice_weight=config.get("dice_weight", 0.5),
                use_focal=False,
                focal_weight=0.0,
                class_weights=xbd_class_weights,
                label_smoothing=config.get("xbd_label_smoothing", 0.1)
            )

    elif loss_type == "ce_dice_lovasz":
        # CE + Dice + Lovasz loss (with optional Lovasz ramp)
        ce_dice_lovasz_cfg = config.get("ce_dice_lovasz", {})
        lovasz_weight = ce_dice_lovasz_cfg.get("lovasz_weight", 0.3)
        lovasz_classes = ce_dice_lovasz_cfg.get("lovasz_classes", "present")
        if task == "deepglobe":
            return CEDiceLovaszLoss(
                num_classes=num_classes,
                ignore_index=ignore_index,
                dice_weight=config.get("dice_weight", 0.5),
                lovasz_weight=lovasz_weight,
                lovasz_classes=lovasz_classes,
                class_weights=dg_class_weights,
                label_smoothing=0.0
            )
        else:  # xbd
            return CEDiceLovaszLoss(
                num_classes=num_classes,
                ignore_index=ignore_index,
                dice_weight=config.get("dice_weight", 0.5),
                lovasz_weight=lovasz_weight,
                lovasz_classes=lovasz_classes,
                class_weights=xbd_class_weights,
                label_smoothing=config.get("xbd_label_smoothing", 0.1)
            )

    elif loss_type == "ce_dice_focal":
        # CE + Dice + Focal loss
        if task == "deepglobe":
            return DeepGlobeLoss(
                use_dice=True,
                dice_weight=config.get("dice_weight", 0.5),
                use_focal=True,
                focal_weight=0.5,
                focal_gamma=config.get("focal_gamma", 2.0),
                focal_alpha=config.get("focal_alpha", None),
                dg_use_class_weights=(dg_class_weights is not None),
                dg_class_weights=dg_class_weights
            )
        else:  # xbd
            return XBDLoss(
                use_dice=True,
                dice_weight=config.get("dice_weight", 0.5),
                use_focal=True,
                focal_weight=0.5,
                focal_gamma=config.get("focal_gamma", 2.0),
                focal_alpha=(
                    xbd_class_weights if config.get("xbd_use_focal_alpha", False) else config.get("focal_alpha", None)
                ),
                class_weights=xbd_class_weights,
                label_smoothing=config.get("xbd_label_smoothing", 0.1)
            )

    elif loss_type == "advanced":
        # Advanced loss with UnifiedFocal + TopKDice + Lovász
        adv_config = config.get("advanced_losses", {})
        ce_label_smoothing = float(adv_config.get("ce_label_smoothing", 0.0) or 0.0)
        if task == "xbd" and ce_label_smoothing == 0.0:
            ce_label_smoothing = float(config.get("xbd_label_smoothing", 0.0) or 0.0)
        return AdvancedLoss(
            num_classes=num_classes,
            ignore_index=ignore_index,
            use_ce=adv_config.get("use_ce", True),
            ce_weight=adv_config.get("ce_weight", 0.5),
            ce_class_weights=dg_class_weights if task == "deepglobe" else xbd_class_weights,
            ce_label_smoothing=ce_label_smoothing,
            use_unified_focal=adv_config.get("use_unified_focal", True),
            unified_focal_alpha=adv_config.get("unified_focal_alpha", 0.25),
            unified_focal_gamma=adv_config.get("unified_focal_gamma", 2.0),
            unified_focal_delta=adv_config.get("unified_focal_delta", 0.6),
            unified_focal_weight=adv_config.get("unified_focal_weight", 0.5),
            use_topk_dice=adv_config.get("use_topk_dice", True),
            topk_k=adv_config.get("topk_k", 0.3),
            topk_dice_weight=adv_config.get("topk_dice_weight", 0.5),
            use_lovasz=adv_config.get("use_lovasz", True),
            lovasz_classes=adv_config.get("lovasz_classes", "present"),
            lovasz_weight=adv_config.get("lovasz_weight", 0.3),
        )

    else:
        raise ValueError(
            f"Unknown loss_type: {loss_type}. "
            f"Expected 'ce_dice', 'ce_dice_focal', or 'advanced'."
        )
