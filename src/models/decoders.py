# src/models/decoders.py
"""U-Net style decoders for multi-task segmentation.

UNetResNet50Decoder + HeadA → 7 logits channels (DeepGlobe)
UNetResNet50Decoder + HeadB → 5 logits channels (xBD)
"""

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class DecoderBlock(nn.Module):
    """Upsampling block with skip connection.
    
    Architecture:
        Interpolate (2×) → Concatenate with skip → Conv2d → GroupNorm → ReLU → Conv2d → GroupNorm → ReLU
    
    Uses bilinear interpolation + conv instead of ConvTranspose2d to avoid checkerboard artifacts.
    Uses GroupNorm instead of BatchNorm for stability with small batch sizes.
    """
    
    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        num_groups: int = 32
    ):
        """Initialize decoder block.
        
        Args:
            in_channels: Number of input channels (from previous decoder stage)
            skip_channels: Number of channels from skip connection
            out_channels: Number of output channels
            num_groups: Number of groups for GroupNorm (default: 32)
        """
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels + skip_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.gn1 = nn.GroupNorm(num_groups, out_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.gn2 = nn.GroupNorm(num_groups, out_channels)
        self.relu2 = nn.ReLU(inplace=True)
    
    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor from previous decoder stage
            skip: Skip connection tensor from encoder
            
        Returns:
            Upsampled feature map
        """
        # Upsample input using bilinear interpolation (smoother than ConvTranspose2d)
        x = F.interpolate(
            x, size=skip.shape[2:], mode='bilinear', align_corners=False
        )
        
        # Concatenate with skip connection
        x = torch.cat([x, skip], dim=1)
        
        # Two conv blocks
        x = self.conv1(x)
        x = self.gn1(x)
        x = self.relu1(x)
        x = self.conv2(x)
        x = self.gn2(x)
        x = self.relu2(x)
        
        return x


class UNetResNet50Decoder(nn.Module):
    """U-Net decoder that takes ResNet50 skip features and upsamples to original input size.
    
    Uses skip connections from encoder stages: c5, c4, c3, c2, c1.
    Output size is dynamically determined from input features (c1 is at H/4, so output is 4× that).
    """
    
    def __init__(self, num_groups: int = 32):
        """Initialize UNetResNet50Decoder.
        
        Args:
            num_groups: Number of groups for GroupNorm (default: 32)
        """
        super().__init__()
        
        # Decoder path: c5 -> c4 -> c3 -> c2 -> c1
        # Starting from c5 (2048 channels, H/32 × W/32)
        self.up1 = DecoderBlock(2048, 1024, 1024, num_groups)  # c5 + c4 -> 1024 channels
        self.up2 = DecoderBlock(1024, 512, 512, num_groups)    # + c3 -> 512 channels
        self.up3 = DecoderBlock(512, 256, 256, num_groups)     # + c2 -> 256 channels
        self.up4 = DecoderBlock(256, 64, 64, num_groups)       # + c1 -> 64 channels
        
        # Final upsampling from H/4 to H (4× upsampling)
        # Input is 64 channels at H/4 × W/4, need to upsample 4× to original size
        self.final_conv1 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
        self.final_gn1 = nn.GroupNorm(num_groups, 64)
        self.final_relu1 = nn.ReLU(inplace=True)
        self.final_conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
        self.final_gn2 = nn.GroupNorm(num_groups, 64)
        self.final_relu2 = nn.ReLU(inplace=True)
    
    def forward(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Forward pass through decoder.
        
        Args:
            features: Dictionary with keys ['c1', 'c2', 'c3', 'c4', 'c5'] from encoder
            
        Returns:
            Feature map of shape [B, 64, H, W] where H and W are 4× the spatial size of c1
        """
        c1 = features['c1']  # [B, 64, H/4, W/4]
        c2 = features['c2']  # [B, 256, H/4, W/4]
        c3 = features['c3']  # [B, 512, H/8, W/8]
        c4 = features['c4']  # [B, 1024, H/16, W/16]
        c5 = features['c5']  # [B, 2048, H/32, W/32]
        
        # Infer target output size from c1 (which is at H/4)
        target_h = c1.shape[2] * 4
        target_w = c1.shape[3] * 4
        
        # Decoder path with skip connections
        x = self.up1(c5, c4)      # [B, 1024, H/16, W/16]
        x = self.up2(x, c3)       # [B, 512, H/8, W/8]
        x = self.up3(x, c2)       # [B, 256, H/4, W/4]
        x = self.up4(x, c1)       # [B, 64, H/4, W/4]
        
        # Final upsampling to original input size (4× upsampling)
        x = F.interpolate(
            x, size=(target_h, target_w), mode='bilinear', align_corners=False
        )
        
        # Apply final conv blocks for refinement
        x = self.final_conv1(x)
        x = self.final_gn1(x)
        x = self.final_relu1(x)
        x = self.final_conv2(x)
        x = self.final_gn2(x)
        x = self.final_relu2(x)
        
        # Basic shape validation (no hardcoded size)
        assert x.dim() == 4, f"Expected 4D output [B, C, H, W], got {x.dim()}D"
        assert x.shape[1] == 64, f"Expected 64 output channels, got {x.shape[1]}"
        assert x.shape[2] == target_h and x.shape[3] == target_w, (
            f"Output spatial size mismatch: expected {target_h}×{target_w}, "
            f"got {x.shape[2]}×{x.shape[3]}"
        )
        
        return x


class HeadA(nn.Module):
    """Classification head for DeepGlobe task (7 classes).
    
    Input: [B, 64, H, W] (dynamic size)
    Output: [B, 7, H, W] (same spatial size as input)
    """
    
    def __init__(self):
        """Initialize HeadA."""
        super().__init__()
        self.head = nn.Conv2d(64, 7, kernel_size=1, bias=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Feature map of shape [B, 64, H, W] (dynamic size)
            
        Returns:
            Logits of shape [B, 7, H, W] (same spatial size as input)
        """
        assert x.dim() == 4, f"Expected 4D input [B, C, H, W], got {x.dim()}D"
        assert x.shape[1] == 64, f"Expected 64 input channels, got {x.shape[1]}"
        
        input_spatial = x.shape[2:]
        x = self.head(x)  # [B, 7, H, W]
        
        assert x.shape[1] == 7, f"Expected 7 output channels, got {x.shape[1]}"
        assert x.shape[2:] == input_spatial, (
            f"Spatial dimensions should be preserved: input {input_spatial}, output {x.shape[2:]}"
        )
        
        return x


class HeadB(nn.Module):
    """Classification head for xBD task (5 classes).
    
    Input: [B, 64, H, W] (dynamic size)
    Output: [B, 5, H, W] (same spatial size as input)
    """
    
    def __init__(self):
        """Initialize HeadB."""
        super().__init__()
        self.head = nn.Conv2d(64, 5, kernel_size=1, bias=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Feature map of shape [B, 64, H, W] (dynamic size)
            
        Returns:
            Logits of shape [B, 5, H, W] (same spatial size as input)
        """
        assert x.dim() == 4, f"Expected 4D input [B, C, H, W], got {x.dim()}D"
        assert x.shape[1] == 64, f"Expected 64 input channels, got {x.shape[1]}"
        
        input_spatial = x.shape[2:]
        x = self.head(x)  # [B, 5, H, W]
        
        assert x.shape[1] == 5, f"Expected 5 output channels, got {x.shape[1]}"
        assert x.shape[2:] == input_spatial, (
            f"Spatial dimensions should be preserved: input {input_spatial}, output {x.shape[2:]}"
        )
        
        return x


def test_decoders():
    """Test function to verify decoder and head output shapes with different input sizes."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running decoder tests on device: {device}")
    
    batch_size = 2
    
    # Test with 512×512 input
    print("\n=== Testing with 512×512 input ===")
    test_size_512(batch_size, device)
    
    # Test with 256×256 input (smaller tile size)
    print("\n=== Testing with 256×256 input ===")
    test_size_256(batch_size, device)
    
    print("\nAll decoder tests passed! ✓")


def test_size_512(batch_size: int, device: torch.device):
    """Test decoder with 512×512 input size."""
    height = 512
    width = 512
    
    # Create mock encoder features for 512×512 input
    # c1 is at H/4 = 128, c2 at H/4 = 128, c3 at H/8 = 64, etc.
    features = {
        'c1': torch.randn(batch_size, 64, 128, 128, device=device),
        'c2': torch.randn(batch_size, 256, 128, 128, device=device),
        'c3': torch.randn(batch_size, 512, 64, 64, device=device),
        'c4': torch.randn(batch_size, 1024, 32, 32, device=device),
        'c5': torch.randn(batch_size, 2048, 16, 16, device=device)
    }
    
    # Test UNetResNet50Decoder + HeadA
    decoder = UNetResNet50Decoder().to(device)
    head_a = HeadA().to(device)
    
    decoder.eval()
    head_a.eval()
    
    with torch.no_grad():
        decoder_out = decoder(features)
        assert decoder_out.shape == (batch_size, 64, height, width), (
            f"Decoder output shape mismatch: expected {(batch_size, 64, height, width)}, "
            f"got {decoder_out.shape}"
        )
        print(f"✓ Decoder output: {decoder_out.shape}")
        
        logits_a = head_a(decoder_out)
        assert logits_a.shape == (batch_size, 7, height, width), (
            f"HeadA output shape mismatch: expected {(batch_size, 7, height, width)}, "
            f"got {logits_a.shape}"
        )
        print(f"✓ HeadA output: {logits_a.shape}")
    
    # Test UNetResNet50Decoder + HeadB
    head_b = HeadB().to(device)
    head_b.eval()
    
    with torch.no_grad():
        logits_b = head_b(decoder_out)
        assert logits_b.shape == (batch_size, 5, height, width), (
            f"HeadB output shape mismatch: expected {(batch_size, 5, height, width)}, "
            f"got {logits_b.shape}"
        )
        print(f"✓ HeadB output: {logits_b.shape}")


def test_size_256(batch_size: int, device: torch.device):
    """Test decoder with 256×256 input size."""
    height = 256
    width = 256
    
    # Create mock encoder features for 256×256 input
    # c1 is at H/4 = 64, c2 at H/4 = 64, c3 at H/8 = 32, etc.
    features = {
        'c1': torch.randn(batch_size, 64, 64, 64, device=device),
        'c2': torch.randn(batch_size, 256, 64, 64, device=device),
        'c3': torch.randn(batch_size, 512, 32, 32, device=device),
        'c4': torch.randn(batch_size, 1024, 16, 16, device=device),
        'c5': torch.randn(batch_size, 2048, 8, 8, device=device)
    }
    
    # Test UNetResNet50Decoder + HeadA
    decoder = UNetResNet50Decoder().to(device)
    head_a = HeadA().to(device)
    
    decoder.eval()
    head_a.eval()
    
    with torch.no_grad():
        decoder_out = decoder(features)
        assert decoder_out.shape == (batch_size, 64, height, width), (
            f"Decoder output shape mismatch: expected {(batch_size, 64, height, width)}, "
            f"got {decoder_out.shape}"
        )
        print(f"✓ Decoder output: {decoder_out.shape}")
        
        logits_a = head_a(decoder_out)
        assert logits_a.shape == (batch_size, 7, height, width), (
            f"HeadA output shape mismatch: expected {(batch_size, 7, height, width)}, "
            f"got {logits_a.shape}"
        )
        print(f"✓ HeadA output: {logits_a.shape}")
    
    # Test UNetResNet50Decoder + HeadB
    head_b = HeadB().to(device)
    head_b.eval()
    
    with torch.no_grad():
        logits_b = head_b(decoder_out)
        assert logits_b.shape == (batch_size, 5, height, width), (
            f"HeadB output shape mismatch: expected {(batch_size, 5, height, width)}, "
            f"got {logits_b.shape}"
        )
        print(f"✓ HeadB output: {logits_b.shape}")


if __name__ == "__main__":
    test_decoders()
