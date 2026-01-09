"""Shared ResNet50 encoder with multi-scale feature extraction for U-Net skip connections."""

import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights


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
            Dictionary with keys ['c1', 'c2', 'c3', 'c4', 'c5'] containing
            feature maps at different scales.
        """
        # Sanity check input shape
        assert x.dim() == 4, f"Expected 4D input [B, C, H, W], got {x.dim()}D"
        assert x.shape[1] == 64, f"Expected 64 input channels, got {x.shape[1]}"
        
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
            'c5': c5
        }


def test_encoder():
    """Test function to verify encoder output shapes."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running encoder test on device: {device}")
    
    # Test with input shape [B, 64, 512, 512]
    batch_size = 2
    height = 512
    width = 512
    
    encoder = EncoderResNet50(pretrained=False).to(device)
    encoder.eval()
    
    x = torch.randn(batch_size, 64, height, width, device=device)
    features = encoder(x)
    
    # Expected shapes for 512x512 input:
    # c1: [B, 64, 128, 128]   (H/4, W/4)
    # c2: [B, 256, 128, 128]  (H/4, W/4)
    # c3: [B, 512, 64, 64]    (H/8, W/8)
    # c4: [B, 1024, 32, 32]   (H/16, W/16)
    # c5: [B, 2048, 16, 16]   (H/32, W/32)
    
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
    
    print("\nEncoder test passed! ✓")


if __name__ == "__main__":
    test_encoder()

