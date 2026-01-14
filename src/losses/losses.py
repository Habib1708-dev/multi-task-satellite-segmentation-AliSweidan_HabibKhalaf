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
        # Get softmax probabilities
        probs = F.softmax(logits, dim=1)  # [B, C, H, W]
        num_classes = probs.shape[1]
        
        # Create one-hot encoding for target
        target_one_hot = F.one_hot(target, num_classes).permute(0, 3, 1, 2).float()  # [B, C, H, W]
        
        # Mask out ignore_index if specified
        if self.ignore_index is not None:
            valid_mask = (target != self.ignore_index).unsqueeze(1).float()  # [B, 1, H, W]
            probs = probs * valid_mask
            target_one_hot = target_one_hot * valid_mask
        
        # Flatten spatial dimensions
        probs_flat = probs.view(probs.shape[0], probs.shape[1], -1)  # [B, C, H*W]
        target_flat = target_one_hot.view(target_one_hot.shape[0], target_one_hot.shape[1], -1)  # [B, C, H*W]
        
        # Compute intersection and union per class
        intersection = (probs_flat * target_flat).sum(dim=2)  # [B, C]
        union = probs_flat.sum(dim=2) + target_flat.sum(dim=2)  # [B, C]
        
        # Compute Dice per class
        dice_per_class = (2.0 * intersection + self.smooth) / (union + self.smooth)  # [B, C]
        
        # Average over valid classes
        if self.ignore_index is not None:
            # Exclude ignore_index class and only consider classes that have pixels in the target
            class_mask = torch.ones_like(dice_per_class)  # [B, C]
            class_mask[:, self.ignore_index] = 0  # Exclude ignore_index class
            valid_classes = (target_flat.sum(dim=2) > 0).float() * class_mask  # [B, C]
            dice_per_class = dice_per_class * valid_classes
            dice = dice_per_class.sum(dim=1) / (valid_classes.sum(dim=1) + self.smooth)  # [B]
        else:
            # Only consider classes that have pixels in the target
            valid_classes = (target_flat.sum(dim=2) > 0).float()  # [B, C]
            dice_per_class = dice_per_class * valid_classes
            dice = dice_per_class.sum(dim=1) / (valid_classes.sum(dim=1) + self.smooth)  # [B]
        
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
        # Compute cross-entropy loss per pixel (reduction='none')
        ce_loss = F.cross_entropy(logits, target, reduction='none', ignore_index=self.ignore_index)  # [B, H, W]
        
        # Get probabilities of true class
        probs = F.softmax(logits, dim=1)  # [B, C, H, W]
        target_one_hot = F.one_hot(target, num_classes=probs.shape[1]).permute(0, 3, 1, 2)  # [B, C, H, W]
        pt = (probs * target_one_hot).sum(dim=1)  # [B, H, W] - probability of true class
        
        # Compute focal weight: (1 - pt)^gamma
        focal_weight = (1.0 - pt) ** self.gamma  # [B, H, W]
        
        # Apply alpha if provided
        if self.alpha is not None:
            focal_weight = self.alpha * focal_weight
        
        # Compute focal loss
        focal_loss = focal_weight * ce_loss  # [B, H, W]
        
        # Mask out ignore_index pixels
        if self.ignore_index is not None:
            valid_mask = (target != self.ignore_index).float()  # [B, H, W]
            focal_loss = focal_loss * valid_mask
            # Average over valid pixels only
            return focal_loss.sum() / (valid_mask.sum() + 1e-6)
        else:
            return focal_loss.mean()


class DeepGlobeLoss(nn.Module):
    """Combined loss for DeepGlobe task.
    
    Default: CE + 0.5*Dice (Focal OFF by default)
    """
    
    def __init__(
        self,
        use_dice: bool = True,
        dice_weight: float = 0.5,
        use_focal: bool = False,
        focal_weight: float = 0.0,
        focal_gamma: float = 2.0,
        focal_alpha: float = None
    ):
        """Initialize DeepGlobeLoss.
        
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
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=6)
        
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
        loss = self.ce_loss(logits, target)
        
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
