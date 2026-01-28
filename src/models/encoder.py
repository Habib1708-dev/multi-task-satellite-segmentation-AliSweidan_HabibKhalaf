# src/models/encoder.py
"""Encoder architectures with multi-scale feature extraction for segmentation.

Supported encoders:
- ResNet50: Classic encoder with ImageNet pretrained weights
- EfficientNet-B4: Modern encoder with better accuracy/parameter ratio
"""

import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights
from typing import Dict, Optional

# Try to import timm for EfficientNet
try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False


class EncoderResNet50(nn.Module):
    """ResNet50 encoder that outputs multi-scale features for U-Net skip connections.
    
    Extracts features at:
    - c1: After maxpool (64 channels, H/4 x W/4)
    - c2: After layer1 (256 channels, H/4 x W/4)
    - c3: After layer2 (512 channels, H/8 x W/8)
    - c4: After layer3 (1024 channels, H/16 x W/16)
    - c5: After layer4 (2048 channels, H/32 x W/32)
    
    Input: [B, 64, H, W] (from stem)
    Output: dict with keys ['c1', 'c2', 'c3', 'c4', 'c5']
    """
    
    def __init__(self, pretrained: bool = True):
        """Initialize ResNet50 encoder.
        
        Args:
            pretrained: If True, load ImageNet pretrained weights.
        """
        super().__init__()
        
        # Load ResNet50 backbone
        if pretrained:
            resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        else:
            resnet = resnet50(weights=None)
        
        # Extract components for feature extraction
        # Note: We skip the initial conv+bn+relu+maxpool since we have stems
        # The stem output (64 channels) goes directly into layer1
        self.layer1 = resnet.layer1  # 256 channels
        self.layer2 = resnet.layer2  # 512 channels
        self.layer3 = resnet.layer3  # 1024 channels
        self.layer4 = resnet.layer4  # 2048 channels
        
        # We need two downsampling operations to match ResNet50's 4× reduction
        # ResNet50's original stem: conv(7x7, stride=2) -> bn -> relu -> maxpool(3x3, stride=2)
        # Since our stems output [B,64,H,W] with stride=1, we need:
        # 1. stride-2 conv (H -> H/2)
        # 2. stride-2 maxpool (H/2 -> H/4)
        self.down1 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Channel dimensions for reference
        self.channel_dims = {
            'c1': 64,   # After maxpool (from stem output)
            'c2': 256,  # layer1 output
            'c3': 512,  # layer2 output
            'c4': 1024, # layer3 output
            'c5': 2048  # layer4 output
        }
    
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Forward pass extracting multi-scale features.
        
        Args:
            x: Input tensor of shape [B, 64, H, W] (from stem)
            
        Returns:
            Dictionary with keys ['c1', 'c2', 'c3', 'c4', 'c5', 'input_hw'] containing
            feature maps at different scales and original input size.
        """
        # Store original input size for decoder
        input_hw = (x.shape[2], x.shape[3])
        
        # c1: After down1 + maxpool (H/4 x W/4, 64 channels)
        x = self.down1(x)      # [B, 64, H/2, W/2] (512 -> 256)
        c1 = self.maxpool(x)   # [B, 64, H/4, W/4] (256 -> 128)
        
        # c2: After layer1 (H/4 x W/4, 256 channels)
        c2 = self.layer1(c1)  # [B, 256, H/4, W/4]
        
        # c3: After layer2 (H/8 x W/8, 512 channels)
        c3 = self.layer2(c2)  # [B, 512, H/8, W/8]
        
        # c4: After layer3 (H/16 x W/16, 1024 channels)
        c4 = self.layer3(c3)  # [B, 1024, H/16, W/16]
        
        # c5: After layer4 (H/32 x W/32, 2048 channels)
        c5 = self.layer4(c4)  # [B, 2048, H/32, W/32]
        
        return {
            'c1': c1,
            'c2': c2,
            'c3': c3,
            'c4': c4,
            'c5': c5,
            'input_hw': input_hw
        }


class EncoderEfficientNetB4(nn.Module):
    """EfficientNet-B4 encoder with multi-scale feature extraction.

    Uses timm library for pretrained EfficientNet-B4 backbone.
    Outputs features at 5 scales matching ResNet50 interface for decoder compatibility.

    EfficientNet-B4 native feature channels (from timm features_only=True):
    - Stage 0: 24 channels (H/2)
    - Stage 1: 32 channels (H/4)
    - Stage 2: 56 channels (H/8)
    - Stage 3: 112 channels (H/16)
    - Stage 4: 160 channels (H/32)
    - Stage 5: 272 channels (H/32) - we use this as bottleneck

    We project these to match ResNet50 dimensions for decoder compatibility:
    - c1: 64 channels (H/4)
    - c2: 256 channels (H/4)
    - c3: 512 channels (H/8)
    - c4: 1024 channels (H/16)
    - c5: 2048 channels (H/32)

    Input: [B, 64, H, W] (from stem)
    Output: dict with keys ['c1', 'c2', 'c3', 'c4', 'c5', 'input_hw']
    """

    def __init__(self, pretrained: bool = True):
        """Initialize EfficientNet-B4 encoder.

        Args:
            pretrained: If True, load ImageNet pretrained weights.

        Raises:
            ImportError: If timm library is not installed.
        """
        super().__init__()

        if not TIMM_AVAILABLE:
            raise ImportError(
                "timm library is required for EfficientNet-B4 encoder. "
                "Install it with: pip install timm"
            )

        # Load EfficientNet-B4 backbone from timm
        # EfficientNet-B4 has 5 feature stages at indices 0-4 (not 1-5)
        self.backbone = timm.create_model(
            'efficientnet_b4',
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3, 4)  # Extract 5 stages (indices 0-4)
        )

        # Get actual channel dimensions from backbone
        # EfficientNet-B4: [32, 56, 112, 160, 272] at stages 1-5
        backbone_channels = self.backbone.feature_info.channels()

        # Adapter to convert 64-channel stem output to 3-channel for EfficientNet
        # EfficientNet expects 3-channel input, but we get 64 from stems
        self.stem_adapter = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, kernel_size=1, bias=False),
            nn.BatchNorm2d(3),
            nn.ReLU(inplace=True)
        )

        # Projection layers to match ResNet50 channel dimensions
        # This allows the same decoder to work with both encoders
        self.proj_c1 = nn.Sequential(
            nn.Conv2d(backbone_channels[0], 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.proj_c2 = nn.Sequential(
            nn.Conv2d(backbone_channels[1], 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )
        self.proj_c3 = nn.Sequential(
            nn.Conv2d(backbone_channels[2], 512, kernel_size=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )
        self.proj_c4 = nn.Sequential(
            nn.Conv2d(backbone_channels[3], 1024, kernel_size=1, bias=False),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True)
        )
        self.proj_c5 = nn.Sequential(
            nn.Conv2d(backbone_channels[4], 2048, kernel_size=1, bias=False),
            nn.BatchNorm2d(2048),
            nn.ReLU(inplace=True)
        )

        # Channel dimensions for decoder (matches ResNet50)
        self.channel_dims = {
            'c1': 64,
            'c2': 256,
            'c3': 512,
            'c4': 1024,
            'c5': 2048
        }

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass extracting multi-scale features.

        Args:
            x: Input tensor of shape [B, 64, H, W] (from stem)

        Returns:
            Dictionary with keys ['c1', 'c2', 'c3', 'c4', 'c5', 'input_hw']
        """
        # Store original input size for decoder
        input_hw = (x.shape[2], x.shape[3])

        # Adapt stem output for EfficientNet (64ch -> 3ch)
        x = self.stem_adapter(x)

        # Extract multi-scale features from backbone
        # Returns list of features at stages 1-5
        features = self.backbone(x)

        # Project to ResNet50-compatible dimensions
        c1 = self.proj_c1(features[0])  # H/4, 64ch
        c2 = self.proj_c2(features[1])  # H/8, 256ch
        c3 = self.proj_c3(features[2])  # H/16, 512ch
        c4 = self.proj_c4(features[3])  # H/32, 1024ch
        c5 = self.proj_c5(features[4])  # H/32, 2048ch

        # Note: EfficientNet spatial dimensions may differ slightly from ResNet50
        # The decoder handles this via interpolation in skip connections

        return {
            'c1': c1,
            'c2': c2,
            'c3': c3,
            'c4': c4,
            'c5': c5,
            'input_hw': input_hw
        }


def create_encoder(
    encoder_type: str = 'resnet50',
    pretrained: bool = True
) -> nn.Module:
    """Factory function to create encoder by type.

    Args:
        encoder_type: Type of encoder ('resnet50' or 'efficientnet_b4')
        pretrained: Whether to load pretrained weights

    Returns:
        Encoder module

    Raises:
        ValueError: If encoder_type is not recognized
    """
    encoder_type = encoder_type.lower()

    if encoder_type == 'resnet50':
        return EncoderResNet50(pretrained=pretrained)
    elif encoder_type == 'efficientnet_b4':
        return EncoderEfficientNetB4(pretrained=pretrained)
    else:
        raise ValueError(
            f"Unknown encoder type: {encoder_type}. "
            f"Supported types: 'resnet50', 'efficientnet_b4'"
        )


def test_encoder():
    """Test function to verify encoder output shapes."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running encoder test on device: {device}")

    batch_size = 2
    height = 512
    width = 512

    # Test ResNet50
    print("\n--- Testing ResNet50 Encoder ---")
    encoder_resnet = EncoderResNet50(pretrained=False).to(device)
    encoder_resnet.eval()

    x = torch.randn(batch_size, 64, height, width, device=device)
    features = encoder_resnet(x)

    expected_shapes = {
        'c1': (batch_size, 64, 128, 128),
        'c2': (batch_size, 256, 128, 128),
        'c3': (batch_size, 512, 64, 64),
        'c4': (batch_size, 1024, 32, 32),
        'c5': (batch_size, 2048, 16, 16)
    }

    for key, expected_shape in expected_shapes.items():
        actual_shape = features[key].shape
        assert actual_shape == expected_shape, (
            f"{key} shape mismatch: expected {expected_shape}, got {actual_shape}"
        )
        print(f"✓ {key}: {actual_shape}")

    print("ResNet50 encoder test passed!")

    # Test EfficientNet-B4 (if timm available)
    if TIMM_AVAILABLE:
        print("\n--- Testing EfficientNet-B4 Encoder ---")
        encoder_effnet = EncoderEfficientNetB4(pretrained=False).to(device)
        encoder_effnet.eval()

        features = encoder_effnet(x)

        # Check channel dimensions match ResNet50 interface
        for key in ['c1', 'c2', 'c3', 'c4', 'c5']:
            expected_channels = expected_shapes[key][1]
            actual_channels = features[key].shape[1]
            assert actual_channels == expected_channels, (
                f"{key} channel mismatch: expected {expected_channels}, got {actual_channels}"
            )
            print(f"✓ {key}: {features[key].shape}")

        print("EfficientNet-B4 encoder test passed!")
    else:
        print("\nSkipping EfficientNet-B4 test (timm not installed)")

    print("\nAll encoder tests passed! ✓")


if __name__ == "__main__":
    test_encoder()

