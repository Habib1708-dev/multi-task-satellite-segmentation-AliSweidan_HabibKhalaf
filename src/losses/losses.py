# src/losses/losses.py
"""Loss functions for multi-task segmentation."""

import torch
import torch.nn as nn


class DeepGlobeLoss(nn.Module):
    """CrossEntropyLoss for DeepGlobe with ignore_index=6."""
    
    def __init__(self):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(ignore_index=6)
    
    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute loss.
        
        Args:
            logits: Model output [B, 7, H, W]
            target: Ground truth [B, H, W] with values in [0..6]
        
        Returns:
            Scalar loss tensor
        """
        return self.criterion(logits, target)


class XBDLoss(nn.Module):
    """CrossEntropyLoss for xBD (no ignore index)."""
    
    def __init__(self):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss()
    
    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute loss.
        
        Args:
            logits: Model output [B, 5, H, W]
            target: Ground truth [B, H, W] with values in [0..4]
        
        Returns:
            Scalar loss tensor
        """
        return self.criterion(logits, target)

