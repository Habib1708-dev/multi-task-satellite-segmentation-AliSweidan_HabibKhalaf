"""U-Net style decoders for multi-task segmentation.

DecoderA + HeadA → 7 logits channels (DeepGlobe)
DecoderB + HeadB → 5 logits channels (xBD)
"""

import torch
import torch.nn as nn


class DecoderBlock(nn.Module):
    """Upsampling block with skip connection.
    
    Architecture:
        Upsample (2×) → Concatenate with skip → Conv2d → BatchNorm → ReLU → Conv2d → BatchNorm → ReLU
    """
    
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        """Initialize decoder block.
        
        Args:
            in_channels: Number of input channels (from previous decoder stage)
            skip_channels: Number of channels from skip connection
            out_channels: Number of output channels
        """
        super().__init__()
        self.upsample = nn.ConvTranspose2d(
            in_channels, in_channels, kernel_size=2, stride=2, bias=False
        )
        self.conv1 = nn.Conv2d(
            in_channels + skip_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)
    
    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor from previous decoder stage
            skip: Skip connection tensor from encoder
            
        Returns:
            Upsampled feature map
        """
        # Upsample input
        x = self.upsample(x)
        
        # Ensure spatial dimensions match (handle potential size mismatches)
        if x.shape[2:] != skip.shape[2:]:
            x = torch.nn.functional.interpolate(
                x, size=skip.shape[2:], mode='bilinear', align_corners=False
            )
        
        # Concatenate with skip connection
        x = torch.cat([x, skip], dim=1)
        
        # Two conv blocks
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        
        return x


class DecoderA(nn.Module):
    """U-Net decoder for DeepGlobe task (7 classes).
    
    Takes ResNet50 skip features and upsamples back to 512×512.
    Uses skip connections from encoder stages: c5, c4, c3, c2, c1.
    """
    
    def __init__(self):
        """Initialize DecoderA."""
        super().__init__()
        
        # Decoder path: c5 -> c4 -> c3 -> c2 -> c1
        # Starting from c5 (2048 channels, H/32 × W/32)
        self.up1 = DecoderBlock(2048, 1024, 1024)  # c5 + c4 -> 1024 channels
        self.up2 = DecoderBlock(1024, 512, 512)    # + c3 -> 512 channels
        self.up3 = DecoderBlock(512, 256, 256)     # + c2 -> 256 channels
        self.up4 = DecoderBlock(256, 64, 64)       # + c1 -> 64 channels
        
        # Final upsampling from H/4 to H (512×512)
        # Input is 64 channels at H/4 × W/4 (128×128), need to upsample 4×
        self.final_upsample = nn.Sequential(
            nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        """Forward pass through decoder.
        
        Args:
            features: Dictionary with keys ['c1', 'c2', 'c3', 'c4', 'c5'] from encoder
            
        Returns:
            Feature map of shape [B, 64, 512, 512]
        """
        c1 = features['c1']  # [B, 64, 128, 128]
        c2 = features['c2']  # [B, 256, 128, 128]
        c3 = features['c3']  # [B, 512, 64, 64]
        c4 = features['c4']  # [B, 1024, 32, 32]
        c5 = features['c5']  # [B, 2048, 16, 16]
        
        # Decoder path with skip connections
        x = self.up1(c5, c4)      # [B, 1024, 32, 32]
        x = self.up2(x, c3)       # [B, 512, 64, 64]
        x = self.up3(x, c2)       # [B, 256, 128, 128]
        x = self.up4(x, c1)       # [B, 64, 128, 128]
        
        # Final upsampling to 512×512
        x = self.final_upsample(x)  # [B, 64, 512, 512]
        
        # Ensure output shape is correct
        assert x.shape[2] == 512 and x.shape[3] == 512, (
            f"DecoderA output spatial size mismatch: expected 512×512, got {x.shape[2]}×{x.shape[3]}"
        )
        assert x.shape[1] == 64, f"DecoderA output channel mismatch: expected 64, got {x.shape[1]}"
        
        return x


class DecoderB(nn.Module):
    """U-Net decoder for xBD task (5 classes).
    
    Takes ResNet50 skip features and upsamples back to 512×512.
    Uses skip connections from encoder stages: c5, c4, c3, c2, c1.
    """
    
    def __init__(self):
        """Initialize DecoderB."""
        super().__init__()
        
        # Decoder path: c5 -> c4 -> c3 -> c2 -> c1
        # Starting from c5 (2048 channels, H/32 × W/32)
        self.up1 = DecoderBlock(2048, 1024, 1024)  # c5 + c4 -> 1024 channels
        self.up2 = DecoderBlock(1024, 512, 512)    # + c3 -> 512 channels
        self.up3 = DecoderBlock(512, 256, 256)     # + c2 -> 256 channels
        self.up4 = DecoderBlock(256, 64, 64)       # + c1 -> 64 channels
        
        # Final upsampling from H/4 to H (512×512)
        # Input is 64 channels at H/4 × W/4 (128×128), need to upsample 4×
        self.final_upsample = nn.Sequential(
            nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        """Forward pass through decoder.
        
        Args:
            features: Dictionary with keys ['c1', 'c2', 'c3', 'c4', 'c5'] from encoder
            
        Returns:
            Feature map of shape [B, 64, 512, 512]
        """
        c1 = features['c1']  # [B, 64, 128, 128]
        c2 = features['c2']  # [B, 256, 128, 128]
        c3 = features['c3']  # [B, 512, 64, 64]
        c4 = features['c4']  # [B, 1024, 32, 32]
        c5 = features['c5']  # [B, 2048, 16, 16]
        
        # Decoder path with skip connections
        x = self.up1(c5, c4)      # [B, 1024, 32, 32]
        x = self.up2(x, c3)       # [B, 512, 64, 64]
        x = self.up3(x, c2)       # [B, 256, 128, 128]
        x = self.up4(x, c1)       # [B, 64, 128, 128]
        
        # Final upsampling to 512×512
        x = self.final_upsample(x)  # [B, 64, 512, 512]
        
        # Ensure output shape is correct
        assert x.shape[2] == 512 and x.shape[3] == 512, (
            f"DecoderB output spatial size mismatch: expected 512×512, got {x.shape[2]}×{x.shape[3]}"
        )
        assert x.shape[1] == 64, f"DecoderB output channel mismatch: expected 64, got {x.shape[1]}"
        
        return x


class HeadA(nn.Module):
    """Classification head for DeepGlobe task (7 classes).
    
    Input: [B, 64, 512, 512]
    Output: [B, 7, 512, 512]
    """
    
    def __init__(self):
        """Initialize HeadA."""
        super().__init__()
        self.head = nn.Conv2d(64, 7, kernel_size=1, bias=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Feature map of shape [B, 64, 512, 512]
            
        Returns:
            Logits of shape [B, 7, 512, 512]
        """
        assert x.dim() == 4, f"Expected 4D input [B, C, H, W], got {x.dim()}D"
        assert x.shape[1] == 64, f"Expected 64 input channels, got {x.shape[1]}"
        assert x.shape[2] == 512 and x.shape[3] == 512, (
            f"Expected spatial size 512×512, got {x.shape[2]}×{x.shape[3]}"
        )
        
        x = self.head(x)  # [B, 7, 512, 512]
        
        assert x.shape[1] == 7, f"Expected 7 output channels, got {x.shape[1]}"
        assert x.shape[2] == 512 and x.shape[3] == 512, (
            f"Expected output spatial size 512×512, got {x.shape[2]}×{x.shape[3]}"
        )
        
        return x


class HeadB(nn.Module):
    """Classification head for xBD task (5 classes).
    
    Input: [B, 64, 512, 512]
    Output: [B, 5, 512, 512]
    """
    
    def __init__(self):
        """Initialize HeadB."""
        super().__init__()
        self.head = nn.Conv2d(64, 5, kernel_size=1, bias=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Feature map of shape [B, 64, 512, 512]
            
        Returns:
            Logits of shape [B, 5, 512, 512]
        """
        assert x.dim() == 4, f"Expected 4D input [B, C, H, W], got {x.dim()}D"
        assert x.shape[1] == 64, f"Expected 64 input channels, got {x.shape[1]}"
        assert x.shape[2] == 512 and x.shape[3] == 512, (
            f"Expected spatial size 512×512, got {x.shape[2]}×{x.shape[3]}"
        )
        
        x = self.head(x)  # [B, 5, 512, 512]
        
        assert x.shape[1] == 5, f"Expected 5 output channels, got {x.shape[1]}"
        assert x.shape[2] == 512 and x.shape[3] == 512, (
            f"Expected output spatial size 512×512, got {x.shape[2]}×{x.shape[3]}"
        )
        
        return x


def test_decoders():
    """Test function to verify decoder and head output shapes."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running decoder tests on device: {device}")
    
    batch_size = 2
    height = 512
    width = 512
    
    # Create mock encoder features
    features = {
        'c1': torch.randn(batch_size, 64, 128, 128, device=device),
        'c2': torch.randn(batch_size, 256, 128, 128, device=device),
        'c3': torch.randn(batch_size, 512, 64, 64, device=device),
        'c4': torch.randn(batch_size, 1024, 32, 32, device=device),
        'c5': torch.randn(batch_size, 2048, 16, 16, device=device)
    }
    
    # Test DecoderA + HeadA
    decoder_a = DecoderA().to(device)
    head_a = HeadA().to(device)
    
    decoder_a.eval()
    head_a.eval()
    
    with torch.no_grad():
        decoder_out_a = decoder_a(features)
        assert decoder_out_a.shape == (batch_size, 64, height, width), (
            f"DecoderA output shape mismatch: expected {(batch_size, 64, height, width)}, "
            f"got {decoder_out_a.shape}"
        )
        print(f"✓ DecoderA output: {decoder_out_a.shape}")
        
        logits_a = head_a(decoder_out_a)
        assert logits_a.shape == (batch_size, 7, height, width), (
            f"HeadA output shape mismatch: expected {(batch_size, 7, height, width)}, "
            f"got {logits_a.shape}"
        )
        print(f"✓ HeadA output: {logits_a.shape}")
    
    # Test DecoderB + HeadB
    decoder_b = DecoderB().to(device)
    head_b = HeadB().to(device)
    
    decoder_b.eval()
    head_b.eval()
    
    with torch.no_grad():
        decoder_out_b = decoder_b(features)
        assert decoder_out_b.shape == (batch_size, 64, height, width), (
            f"DecoderB output shape mismatch: expected {(batch_size, 64, height, width)}, "
            f"got {decoder_out_b.shape}"
        )
        print(f"✓ DecoderB output: {decoder_out_b.shape}")
        
        logits_b = head_b(decoder_out_b)
        assert logits_b.shape == (batch_size, 5, height, width), (
            f"HeadB output shape mismatch: expected {(batch_size, 5, height, width)}, "
            f"got {logits_b.shape}"
        )
        print(f"✓ HeadB output: {logits_b.shape}")
    
    print("\nAll decoder tests passed! ✓")


if __name__ == "__main__":
    test_decoders()

