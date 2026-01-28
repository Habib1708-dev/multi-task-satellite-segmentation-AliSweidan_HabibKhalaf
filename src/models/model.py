# src/models/model.py
"""Multi-task segmentation model for DeepGlobe and xBD datasets.

Architecture:
- DeepGlobe (3ch): StemA → shared encoder → decoder + HeadA (7 classes)
- xBD (6ch): StemB → shared encoder → decoder + HeadB (5 classes)

Configurable components:
- Encoder: ResNet50 (default) or EfficientNet-B4
- Decoder: U-Net (default) or FPN
"""

import torch
import torch.nn as nn
from typing import Optional

from .decoders import UNetResNet50Decoder, FPNDecoder, HeadA, HeadB, create_decoder
from .encoder import EncoderResNet50, create_encoder
from .stems import StemA, StemB

# Check if EfficientNet is available
try:
    from .encoder import EncoderEfficientNetB4, TIMM_AVAILABLE
except ImportError:
    TIMM_AVAILABLE = False


class MultiTaskSegmentationModel(nn.Module):
    """Multi-task segmentation model for DeepGlobe and xBD tasks.

    Supports two tasks:
    - 'deepglobe': 3-channel RGB input → 7-class logits
    - 'xbd': 6-channel pre+post input → 5-class logits

    Both tasks share the same encoder and decoder, but use task-specific
    stems (input adapters) and heads (output classifiers).

    Architecture is configurable:
    - encoder_type: 'resnet50' (default) or 'efficientnet_b4'
    - decoder_type: 'unet' (default) or 'fpn'
    """

    def __init__(
        self,
        encoder_pretrained: bool = True,
        decoder_num_groups: int = 32,
        encoder_type: str = 'resnet50',
        decoder_type: str = 'unet',
        fpn_channels: int = 256
    ):
        """Initialize multi-task segmentation model.

        Args:
            encoder_pretrained: If True, load ImageNet pretrained weights.
            decoder_num_groups: Number of groups for GroupNorm in decoder.
            encoder_type: Type of encoder ('resnet50' or 'efficientnet_b4').
            decoder_type: Type of decoder ('unet' or 'fpn').
            fpn_channels: Number of channels in FPN levels (only used if decoder_type='fpn').
        """
        super().__init__()

        self.encoder_type = encoder_type.lower()
        self.decoder_type = decoder_type.lower()

        # Task-specific input stems
        self.stem_a = StemA()  # DeepGlobe: 3ch → 64ch
        self.stem_b = StemB()  # xBD: 6ch → 64ch

        # Shared encoder
        self.encoder = create_encoder(
            encoder_type=self.encoder_type,
            pretrained=encoder_pretrained
        )

        # Get encoder channel dimensions for decoder
        encoder_channels = self.encoder.channel_dims

        # Shared decoder
        self.decoder = create_decoder(
            decoder_type=self.decoder_type,
            encoder_channels=encoder_channels,
            num_groups=decoder_num_groups,
            fpn_channels=fpn_channels
        )

        # Task-specific heads
        self.head_a = HeadA()  # DeepGlobe: 64ch → 7ch
        self.head_b = HeadB()  # xBD: 64ch → 5ch
    
    def forward(self, task: str, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the multi-task model.
        
        Args:
            task: Task identifier, either 'deepglobe' or 'xbd' (case-insensitive)
            x: Input tensor
                - For 'deepglobe': shape [B, 3, H, W]
                - For 'xbd': shape [B, 6, H, W]
        
        Returns:
            Logits tensor
                - For 'deepglobe': shape [B, 7, H, W]
                - For 'xbd': shape [B, 5, H, W]
        
        Raises:
            ValueError: If task is not 'deepglobe' or 'xbd'.
        """
        task_lower = task.lower()
        
        # Store target size from input (H, W)
        target_size = (x.shape[2], x.shape[3])
        
        if task_lower == 'deepglobe':
            # DeepGlobe path: StemA → Encoder → Decoder → HeadA
            x = self.stem_a(x)  # [B, 3, H, W] → [B, 64, H, W]
            features = self.encoder(x)  # → dict with ['c1', 'c2', 'c3', 'c4', 'c5', 'input_hw']
            decoder_out = self.decoder(features, target_size=target_size)  # → [B, 64, H, W]
            logits = self.head_a(decoder_out)  # → [B, 7, H, W]
            return logits
        
        elif task_lower == 'xbd':
            # xBD path: StemB → Encoder → Decoder → HeadB
            x = self.stem_b(x)  # [B, 6, H, W] → [B, 64, H, W]
            features = self.encoder(x)  # → dict with ['c1', 'c2', 'c3', 'c4', 'c5', 'input_hw']
            decoder_out = self.decoder(features, target_size=target_size)  # → [B, 64, H, W]
            logits = self.head_b(decoder_out)  # → [B, 5, H, W]
            return logits
        
        else:
            raise ValueError(
                f"Invalid task '{task}'. Expected 'deepglobe' or 'xbd' (case-insensitive)."
            )


def test_multi_task_model():
    """Test function to verify multi-task model forward passes."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running multi-task model tests on device: {device}")
    
    batch_size = 2
    
    # Test with 512×512 input
    print("\n=== Testing with 512×512 input ===")
    test_size_512(batch_size, device)
    
    # Test with 256×256 input
    print("\n=== Testing with 256×256 input ===")
    test_size_256(batch_size, device)
    
    # Test case-insensitive task names
    print("\n=== Testing case-insensitive task names ===")
    test_case_insensitive(batch_size, device)
    
    # Test invalid task
    print("\n=== Testing invalid task ===")
    test_invalid_task(batch_size, device)
    
    print("\nAll multi-task model tests passed! ✓")


def test_size_512(batch_size: int, device: torch.device):
    """Test model with 512×512 input size."""
    height = 512
    width = 512
    
    # Initialize model
    model = MultiTaskSegmentationModel(encoder_pretrained=False).to(device)
    model.eval()
    
    # Test DeepGlobe forward pass
    x_deepglobe = torch.randn(batch_size, 3, height, width, device=device)
    
    with torch.no_grad():
        logits_deepglobe = model.forward('deepglobe', x_deepglobe)
        expected_shape = (batch_size, 7, height, width)
        assert logits_deepglobe.shape == expected_shape, (
            f"DeepGlobe output shape mismatch: expected {expected_shape}, "
            f"got {logits_deepglobe.shape}"
        )
        print(f"✓ DeepGlobe forward pass: input {x_deepglobe.shape} → output {logits_deepglobe.shape}")
    
    # Test xBD forward pass
    x_xbd = torch.randn(batch_size, 6, height, width, device=device)
    
    with torch.no_grad():
        logits_xbd = model.forward('xbd', x_xbd)
        expected_shape = (batch_size, 5, height, width)
        assert logits_xbd.shape == expected_shape, (
            f"xBD output shape mismatch: expected {expected_shape}, "
            f"got {logits_xbd.shape}"
        )
        print(f"✓ xBD forward pass: input {x_xbd.shape} → output {logits_xbd.shape}")


def test_size_256(batch_size: int, device: torch.device):
    """Test model with 256×256 input size."""
    height = 256
    width = 256
    
    # Initialize model
    model = MultiTaskSegmentationModel(encoder_pretrained=False).to(device)
    model.eval()
    
    # Test DeepGlobe forward pass
    x_deepglobe = torch.randn(batch_size, 3, height, width, device=device)
    
    with torch.no_grad():
        logits_deepglobe = model.forward('deepglobe', x_deepglobe)
        expected_shape = (batch_size, 7, height, width)
        assert logits_deepglobe.shape == expected_shape, (
            f"DeepGlobe output shape mismatch: expected {expected_shape}, "
            f"got {logits_deepglobe.shape}"
        )
        print(f"✓ DeepGlobe forward pass: input {x_deepglobe.shape} → output {logits_deepglobe.shape}")
    
    # Test xBD forward pass
    x_xbd = torch.randn(batch_size, 6, height, width, device=device)
    
    with torch.no_grad():
        logits_xbd = model.forward('xbd', x_xbd)
        expected_shape = (batch_size, 5, height, width)
        assert logits_xbd.shape == expected_shape, (
            f"xBD output shape mismatch: expected {expected_shape}, "
            f"got {logits_xbd.shape}"
        )
        print(f"✓ xBD forward pass: input {x_xbd.shape} → output {logits_xbd.shape}")


def test_case_insensitive(batch_size: int, device: torch.device):
    """Test case-insensitive task names."""
    height = 512
    width = 512
    
    model = MultiTaskSegmentationModel(encoder_pretrained=False).to(device)
    model.eval()
    
    x_deepglobe = torch.randn(batch_size, 3, height, width, device=device)
    x_xbd = torch.randn(batch_size, 6, height, width, device=device)
    
    with torch.no_grad():
        logits_dg_upper = model.forward('DEEPGLOBE', x_deepglobe)
        assert logits_dg_upper.shape == (batch_size, 7, height, width)
        print(f"✓ 'DEEPGLOBE' (uppercase) works: {logits_dg_upper.shape}")
        
        logits_xbd_mixed = model.forward('XbD', x_xbd)
        assert logits_xbd_mixed.shape == (batch_size, 5, height, width)
        print(f"✓ 'XbD' (mixed case) works: {logits_xbd_mixed.shape}")


def test_invalid_task(batch_size: int, device: torch.device):
    """Test invalid task handling."""
    height = 512
    width = 512
    
    model = MultiTaskSegmentationModel(encoder_pretrained=False).to(device)
    model.eval()
    
    x_deepglobe = torch.randn(batch_size, 3, height, width, device=device)
    
    try:
        model.forward('invalid_task', x_deepglobe)
        assert False, "Expected ValueError for invalid task"
    except ValueError as e:
        print(f"✓ Invalid task correctly raises ValueError: {e}")


if __name__ == "__main__":
    test_multi_task_model()

