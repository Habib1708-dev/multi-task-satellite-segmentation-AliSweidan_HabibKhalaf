# src/utils/tta.py
"""Test-Time Augmentation (TTA) for segmentation models.

TTA improves prediction accuracy by averaging predictions across multiple
augmented versions of the input image. This is an inference-only technique
that provides consistent +1-3% mIoU improvement with no training overhead.

Supported augmentations:
- identity: No transformation (original image)
- hflip: Horizontal flip
- vflip: Vertical flip
- rot90: 90-degree rotation
- rot180: 180-degree rotation
- rot270: 270-degree rotation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Callable, Dict, Optional


# Augmentation functions: (forward_transform, inverse_transform)
# Forward: Apply to input image
# Inverse: Apply to prediction to undo the transformation

def _identity(x: torch.Tensor) -> torch.Tensor:
    """Identity transform (no change)."""
    return x


def _hflip(x: torch.Tensor) -> torch.Tensor:
    """Horizontal flip."""
    return torch.flip(x, dims=[-1])


def _vflip(x: torch.Tensor) -> torch.Tensor:
    """Vertical flip."""
    return torch.flip(x, dims=[-2])


def _rot90(x: torch.Tensor) -> torch.Tensor:
    """Rotate 90 degrees clockwise."""
    return torch.rot90(x, k=1, dims=[-2, -1])


def _rot90_inv(x: torch.Tensor) -> torch.Tensor:
    """Rotate 90 degrees counter-clockwise (inverse of rot90)."""
    return torch.rot90(x, k=-1, dims=[-2, -1])


def _rot180(x: torch.Tensor) -> torch.Tensor:
    """Rotate 180 degrees."""
    return torch.rot90(x, k=2, dims=[-2, -1])


def _rot270(x: torch.Tensor) -> torch.Tensor:
    """Rotate 270 degrees clockwise (same as 90 counter-clockwise)."""
    return torch.rot90(x, k=3, dims=[-2, -1])


def _rot270_inv(x: torch.Tensor) -> torch.Tensor:
    """Rotate 270 degrees counter-clockwise (inverse of rot270)."""
    return torch.rot90(x, k=1, dims=[-2, -1])


# Registry of augmentations: name -> (forward_fn, inverse_fn)
AUGMENTATIONS: Dict[str, Tuple[Callable, Callable]] = {
    'identity': (_identity, _identity),
    'hflip': (_hflip, _hflip),      # hflip is self-inverse
    'vflip': (_vflip, _vflip),      # vflip is self-inverse
    'rot90': (_rot90, _rot90_inv),
    'rot180': (_rot180, _rot180),   # rot180 is self-inverse
    'rot270': (_rot270, _rot270_inv),
}


class TTAPredictor:
    """Test-Time Augmentation predictor for segmentation models.

    Applies multiple augmentations to the input, runs inference on each,
    and averages the predictions to produce a more robust output.

    Example usage:
        ```python
        model = MultiTaskSegmentationModel(...)
        tta = TTAPredictor(model, augmentations=['identity', 'hflip', 'vflip'])

        # Get TTA predictions
        probs = tta.predict('deepglobe', image, return_probs=True)
        classes = tta.predict('deepglobe', image, return_probs=False)
        ```

    Args:
        model: Segmentation model with forward(task, x) signature
        augmentations: List of augmentation names to use
        merge_mode: How to merge predictions ('mean' or 'max')
    """

    def __init__(
        self,
        model: nn.Module,
        augmentations: List[str] = None,
        merge_mode: str = 'mean'
    ):
        """Initialize TTA predictor.

        Args:
            model: Segmentation model
            augmentations: List of augmentation names (default: ['identity', 'hflip', 'vflip'])
            merge_mode: 'mean' for averaging, 'max' for maximum probability
        """
        self.model = model
        self.merge_mode = merge_mode

        # Default augmentations if not specified
        if augmentations is None:
            augmentations = ['identity', 'hflip', 'vflip']

        # Validate augmentations
        for aug_name in augmentations:
            if aug_name not in AUGMENTATIONS:
                raise ValueError(
                    f"Unknown augmentation: '{aug_name}'. "
                    f"Available: {list(AUGMENTATIONS.keys())}"
                )

        self.augmentations = augmentations

        # Build transform pairs
        self.transforms: List[Tuple[Callable, Callable]] = [
            AUGMENTATIONS[name] for name in augmentations
        ]

    @torch.no_grad()
    def predict(
        self,
        task: str,
        x: torch.Tensor,
        return_probs: bool = False
    ) -> torch.Tensor:
        """Run TTA inference.

        Args:
            task: Task name ('deepglobe' or 'xbd')
            x: Input tensor [B, C, H, W]
            return_probs: If True, return probabilities; else return class indices

        Returns:
            If return_probs=True: [B, num_classes, H, W] probability tensor
            If return_probs=False: [B, H, W] class index tensor
        """
        self.model.eval()

        all_probs = []

        for forward_fn, inverse_fn in self.transforms:
            # Apply forward augmentation to input
            x_aug = forward_fn(x)

            # Run model
            logits = self.model.forward(task, x_aug)
            probs = F.softmax(logits, dim=1)

            # Apply inverse augmentation to predictions
            probs_inv = inverse_fn(probs)

            all_probs.append(probs_inv)

        # Stack all predictions: [N_aug, B, C, H, W]
        stacked = torch.stack(all_probs, dim=0)

        # Merge predictions
        if self.merge_mode == 'mean':
            merged_probs = stacked.mean(dim=0)
        elif self.merge_mode == 'max':
            merged_probs = stacked.max(dim=0)[0]
        else:
            raise ValueError(f"Unknown merge_mode: '{self.merge_mode}'")

        if return_probs:
            return merged_probs
        else:
            return merged_probs.argmax(dim=1)

    def __repr__(self) -> str:
        return (
            f"TTAPredictor("
            f"augmentations={self.augmentations}, "
            f"merge_mode='{self.merge_mode}')"
        )


def apply_tta(
    model: nn.Module,
    task: str,
    x: torch.Tensor,
    augmentations: List[str] = None,
    merge_mode: str = 'mean',
    return_probs: bool = False
) -> torch.Tensor:
    """Convenience function for one-off TTA prediction.

    Args:
        model: Segmentation model
        task: Task name ('deepglobe' or 'xbd')
        x: Input tensor [B, C, H, W]
        augmentations: List of augmentation names
        merge_mode: 'mean' or 'max'
        return_probs: If True, return probabilities

    Returns:
        Predictions (probabilities or class indices)
    """
    tta = TTAPredictor(model, augmentations=augmentations, merge_mode=merge_mode)
    return tta.predict(task, x, return_probs=return_probs)


def test_tta():
    """Test TTA functionality."""
    print("Testing TTA module...")

    # Create dummy model
    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 7, kernel_size=1)

        def forward(self, task, x):
            return self.conv(x[:, :3])  # Just use first 3 channels

    model = DummyModel()
    model.eval()

    # Test input
    x = torch.randn(2, 3, 64, 64)

    # Test TTAPredictor
    tta = TTAPredictor(model, augmentations=['identity', 'hflip', 'vflip'])
    print(f"Created {tta}")

    # Test predict with probs
    probs = tta.predict('deepglobe', x, return_probs=True)
    assert probs.shape == (2, 7, 64, 64), f"Expected (2, 7, 64, 64), got {probs.shape}"
    assert torch.allclose(probs.sum(dim=1), torch.ones(2, 64, 64), atol=1e-5), \
        "Probabilities should sum to 1"
    print(f"  Probs output shape: {probs.shape}")

    # Test predict with classes
    classes = tta.predict('deepglobe', x, return_probs=False)
    assert classes.shape == (2, 64, 64), f"Expected (2, 64, 64), got {classes.shape}"
    assert classes.min() >= 0 and classes.max() < 7, "Classes should be in [0, 6]"
    print(f"  Classes output shape: {classes.shape}")

    # Test all augmentations
    all_augs = list(AUGMENTATIONS.keys())
    tta_all = TTAPredictor(model, augmentations=all_augs)
    probs_all = tta_all.predict('deepglobe', x, return_probs=True)
    print(f"  All augmentations ({len(all_augs)}): {probs_all.shape}")

    # Test convenience function
    probs_func = apply_tta(model, 'deepglobe', x, return_probs=True)
    assert probs_func.shape == (2, 7, 64, 64)
    print(f"  apply_tta function works")

    # Test augmentation inverses
    print("\nTesting augmentation inverses...")
    for name, (fwd, inv) in AUGMENTATIONS.items():
        test_tensor = torch.randn(1, 3, 32, 32)
        reconstructed = inv(fwd(test_tensor))
        assert torch.allclose(test_tensor, reconstructed, atol=1e-6), \
            f"Inverse failed for {name}"
        print(f"  {name}: forward + inverse = identity")

    print("\nAll TTA tests passed!")


if __name__ == "__main__":
    test_tta()
