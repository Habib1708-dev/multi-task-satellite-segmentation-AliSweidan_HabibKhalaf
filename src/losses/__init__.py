"""Loss functions for multi-task segmentation.

Available losses:
- DeepGlobeLoss: Combined CE + Dice for land cover segmentation
- XBDLoss: Combined CE + Dice + Focal for damage assessment
- SoftDiceLoss: Differentiable Dice loss
- FocalLoss: Focal loss for class imbalance
- UnifiedFocalLoss: Asymmetric focal loss
- TopKDiceLoss: Dice loss on hardest K% pixels
- UncertaintyWeightedMTL: Learnable multi-task weighting
- LovaszSoftmaxLoss: Direct IoU optimization
- AdvancedLoss: Combined UnifiedFocal + TopKDice + Lovász

Factory function:
- create_loss_function: Create loss from config
"""

from .losses import (
    DeepGlobeLoss,
    XBDLoss,
    SoftDiceLoss,
    FocalLoss,
    UnifiedFocalLoss,
    TopKDiceLoss,
    UncertaintyWeightedMTL,
    AdvancedLoss,
    compute_dg_class_weights,
    create_loss_function,
)

from .lovasz import (
    LovaszSoftmaxLoss,
    LovaszHingeLoss,
)

__all__ = [
    # Task-specific composite losses
    'DeepGlobeLoss',
    'XBDLoss',
    # Base losses
    'SoftDiceLoss',
    'FocalLoss',
    # Advanced losses
    'UnifiedFocalLoss',
    'TopKDiceLoss',
    'UncertaintyWeightedMTL',
    'LovaszSoftmaxLoss',
    'LovaszHingeLoss',
    'AdvancedLoss',
    # Utilities
    'compute_dg_class_weights',
    'create_loss_function',
]
