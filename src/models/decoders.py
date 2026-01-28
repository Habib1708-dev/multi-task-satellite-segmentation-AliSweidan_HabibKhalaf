# src/models/decoders.py
"""Decoder architectures for multi-task segmentation.

Supported decoders:
- UNetResNet50Decoder: U-Net style decoder with skip connections
- FPNDecoder: Feature Pyramid Network decoder with multi-scale fusion

Decoder + SegHead → logits channels (DeepGlobe: 7, xBD: 5)
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def safe_group_norm_groups(num_groups: int, num_channels: int) -> int:
    """Compute safe number of groups for GroupNorm.
    
    Ensures num_channels % groups == 0 by reducing groups if necessary.
    Guarantees groups >= 1 (never returns 0).
    
    Args:
        num_groups: Desired number of groups
        num_channels: Number of channels
        
    Returns:
        Safe number of groups (guaranteed to divide num_channels, minimum 1)
    """
    if num_channels <= 0:
        raise ValueError(f"num_channels must be positive, got {num_channels}")
    
    groups = min(num_groups, num_channels)
    # Reduce groups until it divides num_channels (but never go below 1)
    while num_channels % groups != 0 and groups > 1:
        groups -= 1
    return max(1, groups)  # Guard: ensure groups is at least 1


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
        
        # Compute safe group size (same for both GroupNorm layers)
        groups = safe_group_norm_groups(num_groups, out_channels)
        
        self.conv1 = nn.Conv2d(
            in_channels + skip_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.gn1 = nn.GroupNorm(groups, out_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.gn2 = nn.GroupNorm(groups, out_channels)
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
    Output size is determined from features['input_hw'] if provided, otherwise inferred from c1.
    """
    
    def __init__(self, num_groups: int = 32):
        """Initialize UNetResNet50Decoder.
        
        Args:
            num_groups: Number of groups for GroupNorm (default: 32)
        """
        super().__init__()
        
        # Compute safe group sizes for final convs
        groups_final = safe_group_norm_groups(num_groups, 64)
        
        # Decoder path: c5 -> c4 -> c3 -> c2 -> c1
        # Starting from c5 (2048 channels, H/32 × W/32)
        self.up1 = DecoderBlock(2048, 1024, 1024, num_groups)  # c5 + c4 -> 1024 channels
        self.up2 = DecoderBlock(1024, 512, 512, num_groups)    # + c3 -> 512 channels
        self.up3 = DecoderBlock(512, 256, 256, num_groups)     # + c2 -> 256 channels
        self.up4 = DecoderBlock(256, 64, 64, num_groups)       # + c1 -> 64 channels
        
        # Final upsampling from H/4 to H (4× upsampling)
        # Input is 64 channels at H/4 × W/4, need to upsample 4× to original size
        self.final_conv1 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
        self.final_gn1 = nn.GroupNorm(groups_final, 64)
        self.final_relu1 = nn.ReLU(inplace=True)
        self.final_conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False)
        self.final_gn2 = nn.GroupNorm(groups_final, 64)
        self.final_relu2 = nn.ReLU(inplace=True)
    
    def forward(
        self,
        features: Dict[str, torch.Tensor],
        target_size: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        """Forward pass through decoder.
        
        Args:
            features: Dictionary with keys ['c1', 'c2', 'c3', 'c4', 'c5'] from encoder.
                      Optionally contains 'input_hw' as (H, W) tuple.
            target_size: Optional target output size (H, W). If None, uses features['input_hw']
                         or infers from c1 (assumes c1 is at H/4).
        
        Returns:
            Feature map of shape [B, 64, H, W] where H and W are the target size
        """
        c1 = features['c1']  # [B, 64, H/4, W/4]
        c2 = features['c2']  # [B, 256, H/4, W/4]
        c3 = features['c3']  # [B, 512, H/8, W/8]
        c4 = features['c4']  # [B, 1024, H/16, W/16]
        c5 = features['c5']  # [B, 2048, H/32, W/32]
        
        # Determine target output size
        if target_size is not None:
            target_h, target_w = target_size
        elif 'input_hw' in features:
            target_h, target_w = features['input_hw']
        else:
            # Fallback: infer from c1 (assumes c1 is at H/4)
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
        
        return x


class SegHead(nn.Module):
    """Unified segmentation head for any number of classes.
    
    Input: [B, 64, H, W] (dynamic size)
    Output: [B, num_classes, H, W] (same spatial size as input)
    """
    
    def __init__(self, num_classes: int):
        """Initialize segmentation head.
        
        Args:
            num_classes: Number of output classes (logits channels)
        """
        super().__init__()
        self.num_classes = num_classes
        self.head = nn.Conv2d(64, num_classes, kernel_size=1, bias=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Feature map of shape [B, 64, H, W] (dynamic size)
            
        Returns:
            Logits of shape [B, num_classes, H, W] (same spatial size as input)
        """
        return self.head(x)


# Backward compatibility classes
class HeadA(SegHead):
    """Classification head for DeepGlobe task (7 classes)."""
    def __init__(self):
        super().__init__(num_classes=7)


class HeadB(SegHead):
    """Classification head for xBD task (5 classes)."""
    def __init__(self):
        super().__init__(num_classes=5)


class FPNDecoder(nn.Module):
    """Feature Pyramid Network (FPN) decoder with lateral connections.

    FPN builds a multi-scale feature pyramid using lateral connections
    and top-down pathway. All pyramid levels are fused to produce the
    final output at full resolution.

    Architecture:
        c5 (bottleneck) → P5
        P5 + c4 (lateral) → P4
        P4 + c3 (lateral) → P3
        P3 + c2 (lateral) → P2
        P2 + c1 (lateral) → P1

        All P levels → Upsample to full resolution → Concatenate → Fuse → Output

    Advantages over U-Net:
    - Better multi-scale feature fusion
    - Improved boundary detection
    - More efficient use of encoder features

    Args:
        encoder_channels: Dict with c1-c5 channel dimensions (default: ResNet50 channels)
        fpn_channels: Output channels for each FPN level (default: 256)
        num_groups: Number of groups for GroupNorm (default: 32)
    """

    def __init__(
        self,
        encoder_channels: Optional[Dict[str, int]] = None,
        fpn_channels: int = 256,
        num_groups: int = 32
    ):
        """Initialize FPN decoder.

        Args:
            encoder_channels: Channel dimensions for each encoder stage
            fpn_channels: Number of channels in FPN levels
            num_groups: Groups for GroupNorm
        """
        super().__init__()

        # Default to ResNet50 channels if not specified
        if encoder_channels is None:
            encoder_channels = {
                'c1': 64, 'c2': 256, 'c3': 512, 'c4': 1024, 'c5': 2048
            }

        self.fpn_channels = fpn_channels
        self.encoder_channels = encoder_channels

        # Lateral connections (1x1 conv to reduce channels)
        self.lateral_c5 = nn.Conv2d(encoder_channels['c5'], fpn_channels, kernel_size=1)
        self.lateral_c4 = nn.Conv2d(encoder_channels['c4'], fpn_channels, kernel_size=1)
        self.lateral_c3 = nn.Conv2d(encoder_channels['c3'], fpn_channels, kernel_size=1)
        self.lateral_c2 = nn.Conv2d(encoder_channels['c2'], fpn_channels, kernel_size=1)
        self.lateral_c1 = nn.Conv2d(encoder_channels['c1'], fpn_channels, kernel_size=1)

        # Safe group norm calculation
        groups = safe_group_norm_groups(num_groups, fpn_channels)

        # Feature refinement blocks (3x3 conv after merging)
        self.refine_p5 = self._make_refine_block(fpn_channels, groups)
        self.refine_p4 = self._make_refine_block(fpn_channels, groups)
        self.refine_p3 = self._make_refine_block(fpn_channels, groups)
        self.refine_p2 = self._make_refine_block(fpn_channels, groups)
        self.refine_p1 = self._make_refine_block(fpn_channels, groups)

        # Final fusion: concatenate all levels and reduce to 64 channels
        fusion_in_channels = fpn_channels * 5  # All 5 levels concatenated
        groups_128 = safe_group_norm_groups(num_groups, 128)
        groups_64 = safe_group_norm_groups(num_groups, 64)

        self.fusion = nn.Sequential(
            nn.Conv2d(fusion_in_channels, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups_128, 128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups_64, 64),
            nn.ReLU(inplace=True)
        )

    def _make_refine_block(self, channels: int, groups: int) -> nn.Sequential:
        """Create a refinement block for FPN level."""
        return nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.ReLU(inplace=True)
        )

    def forward(
        self,
        features: Dict[str, torch.Tensor],
        target_size: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        """Forward pass through FPN decoder.

        Args:
            features: Dictionary with keys ['c1', 'c2', 'c3', 'c4', 'c5'] from encoder.
                      Optionally contains 'input_hw' as (H, W) tuple.
            target_size: Optional target output size (H, W).

        Returns:
            Feature map of shape [B, 64, H, W]
        """
        c1 = features['c1']
        c2 = features['c2']
        c3 = features['c3']
        c4 = features['c4']
        c5 = features['c5']

        # Determine target size
        if target_size is not None:
            target_h, target_w = target_size
        elif 'input_hw' in features:
            target_h, target_w = features['input_hw']
        else:
            # Fallback: infer from c1 (assumes c1 is at H/4)
            target_h = c1.shape[2] * 4
            target_w = c1.shape[3] * 4

        # Build top-down pathway with lateral connections
        # P5: Bottleneck (smallest spatial, deepest features)
        p5 = self.lateral_c5(c5)
        p5 = self.refine_p5(p5)

        # P4: Upsample P5 + lateral from c4
        p4 = F.interpolate(p5, size=c4.shape[2:], mode='bilinear', align_corners=False)
        p4 = p4 + self.lateral_c4(c4)
        p4 = self.refine_p4(p4)

        # P3: Upsample P4 + lateral from c3
        p3 = F.interpolate(p4, size=c3.shape[2:], mode='bilinear', align_corners=False)
        p3 = p3 + self.lateral_c3(c3)
        p3 = self.refine_p3(p3)

        # P2: Upsample P3 + lateral from c2
        p2 = F.interpolate(p3, size=c2.shape[2:], mode='bilinear', align_corners=False)
        p2 = p2 + self.lateral_c2(c2)
        p2 = self.refine_p2(p2)

        # P1: Upsample P2 + lateral from c1
        p1 = F.interpolate(p2, size=c1.shape[2:], mode='bilinear', align_corners=False)
        p1 = p1 + self.lateral_c1(c1)
        p1 = self.refine_p1(p1)

        # Upsample all levels to target size and concatenate
        p1_up = F.interpolate(p1, size=(target_h, target_w), mode='bilinear', align_corners=False)
        p2_up = F.interpolate(p2, size=(target_h, target_w), mode='bilinear', align_corners=False)
        p3_up = F.interpolate(p3, size=(target_h, target_w), mode='bilinear', align_corners=False)
        p4_up = F.interpolate(p4, size=(target_h, target_w), mode='bilinear', align_corners=False)
        p5_up = F.interpolate(p5, size=(target_h, target_w), mode='bilinear', align_corners=False)

        # Fuse all scales
        fused = torch.cat([p1_up, p2_up, p3_up, p4_up, p5_up], dim=1)
        output = self.fusion(fused)  # [B, 64, H, W]

        return output


def create_decoder(
    decoder_type: str = 'unet',
    encoder_channels: Optional[Dict[str, int]] = None,
    num_groups: int = 32,
    fpn_channels: int = 256
) -> nn.Module:
    """Factory function to create decoder by type.

    Args:
        decoder_type: Type of decoder ('unet' or 'fpn')
        encoder_channels: Channel dimensions from encoder (for FPN)
        num_groups: Groups for GroupNorm
        fpn_channels: Channels for FPN levels

    Returns:
        Decoder module

    Raises:
        ValueError: If decoder_type is not recognized
    """
    decoder_type = decoder_type.lower()

    if decoder_type == 'unet':
        return UNetResNet50Decoder(num_groups=num_groups)
    elif decoder_type == 'fpn':
        return FPNDecoder(
            encoder_channels=encoder_channels,
            fpn_channels=fpn_channels,
            num_groups=num_groups
        )
    else:
        raise ValueError(
            f"Unknown decoder type: {decoder_type}. "
            f"Supported types: 'unet', 'fpn'"
        )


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
    
    # Test GroupNorm safety with odd channel sizes
    print("\n=== Testing GroupNorm safety ===")
    test_groupnorm_safety(device)
    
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
        'c5': torch.randn(batch_size, 2048, 16, 16, device=device),
        'input_hw': (height, width)
    }
    
    # Test UNetResNet50Decoder + SegHead
    decoder = UNetResNet50Decoder().to(device)
    head_a = SegHead(7).to(device)
    head_b = SegHead(5).to(device)
    
    decoder.eval()
    head_a.eval()
    head_b.eval()
    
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
        'c5': torch.randn(batch_size, 2048, 8, 8, device=device),
        'input_hw': (height, width)
    }
    
    # Test UNetResNet50Decoder + SegHead
    decoder = UNetResNet50Decoder().to(device)
    head_a = SegHead(7).to(device)
    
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


def test_groupnorm_safety(device: torch.device):
    """Test that GroupNorm works with various channel sizes."""
    batch_size = 2
    height = 64
    width = 64
    
    # Test with channels that don't divide evenly by 32
    test_channels = [33, 50, 100, 200, 300]
    
    for channels in test_channels:
        block = DecoderBlock(64, 64, channels, num_groups=32).to(device)
        block.eval()
        
        x = torch.randn(batch_size, 64, height, width, device=device)
        skip = torch.randn(batch_size, 64, height, width, device=device)
        
        with torch.no_grad():
            out = block(x, skip)
            assert out.shape == (batch_size, channels, height, width), (
                f"DecoderBlock failed with {channels} channels"
            )
        print(f"✓ GroupNorm safe with {channels} channels")


if __name__ == "__main__":
    test_decoders()
