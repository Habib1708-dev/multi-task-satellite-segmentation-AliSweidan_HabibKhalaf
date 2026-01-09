# src/models/stems.py
"""Input stems for multi-task segmentation model.

StemA: Processes 3-channel RGB inputs (DeepGlobe)
StemB: Processes 6-channel pre+post inputs (xBD)
"""

import torch
import torch.nn as nn


class StemA(nn.Module):
    """Input stem for 3-channel RGB images (DeepGlobe).
    
    Architecture:
        Conv2d(3, 64, kernel_size=3, padding=1) + BatchNorm + ReLU
    
    Input: [B, 3, H, W]
    Output: [B, 64, H, W]
    """
    
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 64, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor of shape [B, 3, H, W]
            
        Returns:
            Feature map of shape [B, 64, H, W]
        """
        assert x.shape[1] == 3, f"StemA expects 3-channel input, got {x.shape[1]} channels"
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class StemB(nn.Module):
    """Input stem for 6-channel pre+post images (xBD).
    
    Architecture:
        Conv2d(6, 64, kernel_size=3, padding=1) + BatchNorm + ReLU
    
    Input: [B, 6, H, W]
    Output: [B, 64, H, W]
    """
    
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(6, 64, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor of shape [B, 6, H, W]
            
        Returns:
            Feature map of shape [B, 64, H, W]
        """
        assert x.shape[1] == 6, f"StemB expects 6-channel input, got {x.shape[1]} channels"
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


def test_stems():
    """Test function to verify stem output shapes."""
    # Test parameters
    batch_size = 2
    height = 512
    width = 512
    
    # Detect device (CPU/GPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running tests on device: {device}")
    
    # Test StemA (3-channel input)
    stem_a = StemA().to(device)
    stem_a.eval()
    x_a = torch.randn(batch_size, 3, height, width, device=device)
    out_a = stem_a(x_a)
    
    expected_shape = (batch_size, 64, height, width)
    assert out_a.shape == expected_shape, (
        f"StemA output shape mismatch: expected {expected_shape}, got {out_a.shape}"
    )
    print(f"✓ StemA test passed: input {x_a.shape} -> output {out_a.shape}")
    
    # Test StemB (6-channel input)
    stem_b = StemB().to(device)
    stem_b.eval()
    x_b = torch.randn(batch_size, 6, height, width, device=device)
    out_b = stem_b(x_b)
    
    assert out_b.shape == expected_shape, (
        f"StemB output shape mismatch: expected {expected_shape}, got {out_b.shape}"
    )
    print(f"✓ StemB test passed: input {x_b.shape} -> output {out_b.shape}")
    
    print("\nAll stem tests passed! ✓")


if __name__ == "__main__":
    test_stems()

