# src/losses/lovasz.py
"""Lovasz-Softmax loss for direct IoU optimization in semantic segmentation.

Based on: "The Lovasz-Softmax Loss: A Tractable Surrogate for the Optimization
of the Intersection-Over-Union Measure in Neural Networks" (CVPR 2018)
by Berman, Triki, and Blaschko.

Reference implementation: https://github.com/bermanmaxim/LovaszSoftmax

The Lovasz-Softmax loss directly optimizes the IoU metric, which is the
primary evaluation metric for segmentation tasks. It works by computing
the Lovasz extension of the IoU loss, making it differentiable.

Key benefits:
- Direct IoU optimization (vs. proxy losses like CE)
- Better boundary precision
- Improved performance on class-imbalanced datasets
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List


def lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    """Compute the gradient of the Lovasz extension with respect to sorted errors.

    The Lovasz extension of a submodular function f is:
        L(errors) = sum_i (f(e_1, ..., e_i) - f(e_1, ..., e_{i-1})) * e_i

    For the Jaccard (IoU) loss, this becomes:
        grad[i] = 1 - IoU(e_1, ..., e_i)

    Args:
        gt_sorted: Ground truth labels sorted by descending error [P]

    Returns:
        Lovasz gradient [P]
    """
    p = len(gt_sorted)
    if p == 0:
        return gt_sorted

    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1 - gt_sorted).float().cumsum(0)

    # Add epsilon to prevent division by zero when union = 0 (all background)
    # Increased from 1e-6 to 1e-3 to prevent extreme gradients (1e6 -> 1e3)
    jaccard = 1.0 - intersection / (union + 1e-3)
    # Clamp to prevent extreme gradient values that can cause NaN propagation
    jaccard = jaccard.clamp(max=10.0)

    if p > 1:
        # Compute difference: grad[i] = jaccard[i] - jaccard[i-1]
        jaccard[1:] = jaccard[1:] - jaccard[:-1]

    return jaccard


def flatten_probs(
    probs: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: Optional[int] = None
) -> tuple:
    """Flatten predictions and labels, filtering ignore_index.

    Args:
        probs: Probability predictions [B, C, H, W]
        labels: Ground truth labels [B, H, W]
        ignore_index: Class index to ignore

    Returns:
        probs_flat: Flattened probabilities [P, C]
        labels_flat: Flattened labels [P]
    """
    B, C, H, W = probs.shape
    probs = probs.permute(0, 2, 3, 1).contiguous().view(-1, C)  # [B*H*W, C]
    labels = labels.view(-1)  # [B*H*W]

    if ignore_index is not None:
        valid = labels != ignore_index
        probs = probs[valid]
        labels = labels[valid]

    return probs, labels


def lovasz_softmax_flat(
    probs: torch.Tensor,
    labels: torch.Tensor,
    classes: str = 'present'
) -> torch.Tensor:
    """Compute multi-class Lovasz-Softmax loss on flattened predictions.

    Args:
        probs: Probability predictions [P, C]
        labels: Ground truth labels [P]
        classes: 'all' for all classes, 'present' for only classes in GT

    Returns:
        Lovasz-Softmax loss (scalar)
    """
    if probs.numel() == 0:
        return probs.sum() * 0.0  # Return 0 with gradient

    C = probs.shape[1]
    losses = []

    # Determine which classes to include
    if classes == 'all':
        class_range = range(C)
    elif classes == 'present':
        class_range = torch.unique(labels).tolist()
    else:
        raise ValueError(f"classes must be 'all' or 'present', got '{classes}'")

    for c in class_range:
        # Skip if class not an integer (shouldn't happen, but safety check)
        if not isinstance(c, int):
            c = int(c)

        # Foreground mask for class c
        fg = (labels == c).float()  # [P]

        if fg.sum() == 0 and classes == 'present':
            continue

        # Errors: how much we differ from perfect prediction
        # For foreground pixels: error = 1 - prob[c]
        # For background pixels: error = prob[c]
        errors = (fg - probs[:, c]).abs()

        # Sort errors in descending order
        errors_sorted, perm = torch.sort(errors, descending=True)
        fg_sorted = fg[perm]

        # Compute Lovasz gradient and loss
        grad = lovasz_grad(fg_sorted)
        loss = torch.dot(errors_sorted, grad)
        losses.append(loss)

    if len(losses) == 0:
        return probs.sum() * 0.0  # Return 0 with gradient

    # Clamp final output to prevent extreme values with AMP float16
    result = torch.stack(losses).mean()
    return result.clamp(max=100.0)


class LovaszSoftmaxLoss(nn.Module):
    """Lovasz-Softmax loss for multi-class semantic segmentation.

    Directly optimizes the IoU metric through its Lovasz extension.
    Best used for fine-tuning after initial convergence with CE/Dice,
    or combined with other losses (e.g., 0.5*CE + 0.5*Lovasz).

    Args:
        classes: 'all' to use all classes, 'present' to only use classes in GT
        ignore_index: Class index to ignore in loss computation

    Example:
        ```python
        criterion = LovaszSoftmaxLoss(classes='present', ignore_index=6)
        loss = criterion(logits, target)
        ```
    """

    def __init__(
        self,
        classes: str = 'present',
        ignore_index: Optional[int] = None
    ):
        """Initialize Lovasz-Softmax loss.

        Args:
            classes: 'all' or 'present'
            ignore_index: Class to ignore
        """
        super().__init__()
        self.classes = classes
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute Lovasz-Softmax loss.

        Args:
            logits: Model output [B, C, H, W]
            target: Ground truth labels [B, H, W]

        Returns:
            Scalar loss tensor
        """
        # Convert logits to probabilities with explicit clamping for numerical stability
        probs = F.softmax(logits, dim=1).clamp(min=1e-7, max=1.0)

        # Flatten and filter
        probs_flat, target_flat = flatten_probs(
            probs, target, ignore_index=self.ignore_index
        )

        # Compute Lovasz-Softmax loss
        return lovasz_softmax_flat(probs_flat, target_flat, classes=self.classes)


class LovaszHingeLoss(nn.Module):
    """Lovasz-Hinge loss for binary segmentation.

    Binary version of Lovasz loss using hinge loss formulation.
    Useful for foreground/background segmentation.

    Args:
        ignore_index: Class index to ignore
    """

    def __init__(self, ignore_index: Optional[int] = None):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute Lovasz-Hinge loss.

        Args:
            logits: Binary logits [B, 1, H, W] or [B, H, W]
            target: Binary labels [B, H, W] (0 or 1)

        Returns:
            Scalar loss tensor
        """
        # Ensure logits are [B, H, W]
        if logits.dim() == 4:
            logits = logits.squeeze(1)

        # Flatten
        logits_flat = logits.view(-1)
        target_flat = target.view(-1)

        # Filter ignore_index
        if self.ignore_index is not None:
            valid = target_flat != self.ignore_index
            logits_flat = logits_flat[valid]
            target_flat = target_flat[valid]

        if logits_flat.numel() == 0:
            return logits.sum() * 0.0

        # Convert target to signs (-1 for background, +1 for foreground)
        signs = 2.0 * target_flat.float() - 1.0

        # Hinge errors: max(0, 1 - sign * logit)
        errors = (1.0 - signs * logits_flat).clamp(min=0)

        # Sort by descending error
        errors_sorted, perm = torch.sort(errors, descending=True)
        target_sorted = target_flat[perm].float()

        # Compute Lovasz gradient and loss
        grad = lovasz_grad(target_sorted)
        return torch.dot(errors_sorted, grad)


def test_lovasz():
    """Test Lovasz loss implementations."""
    print("Testing Lovasz losses...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Test LovaszSoftmaxLoss
    print("\n1. Testing LovaszSoftmaxLoss")
    criterion = LovaszSoftmaxLoss(classes='present', ignore_index=None)

    B, C, H, W = 2, 5, 64, 64
    logits = torch.randn(B, C, H, W, device=device, requires_grad=True)
    target = torch.randint(0, C, (B, H, W), device=device)

    loss = criterion(logits, target)
    print(f"   Loss: {loss.item():.4f}")

    # Check gradients flow
    loss.backward()
    assert logits.grad is not None, "Gradients should flow"
    print(f"   Gradients: OK (shape {logits.grad.shape})")

    # Test with ignore_index
    print("\n2. Testing with ignore_index")
    criterion_ignore = LovaszSoftmaxLoss(classes='present', ignore_index=6)

    logits_dg = torch.randn(B, 7, H, W, device=device, requires_grad=True)
    target_dg = torch.randint(0, 7, (B, H, W), device=device)

    loss_dg = criterion_ignore(logits_dg, target_dg)
    print(f"   Loss (with ignore_index=6): {loss_dg.item():.4f}")

    loss_dg.backward()
    assert logits_dg.grad is not None, "Gradients should flow with ignore_index"
    print(f"   Gradients: OK")

    # Test empty valid pixels
    print("\n3. Testing edge case: all ignore_index")
    target_all_ignore = torch.full((B, H, W), 6, device=device)
    logits_edge = torch.randn(B, 7, H, W, device=device, requires_grad=True)

    loss_edge = criterion_ignore(logits_edge, target_all_ignore)
    print(f"   Loss (all ignored): {loss_edge.item():.4f}")
    assert loss_edge.item() == 0.0, "Loss should be 0 when all pixels ignored"

    # Test LovaszHingeLoss
    print("\n4. Testing LovaszHingeLoss")
    criterion_hinge = LovaszHingeLoss()

    logits_binary = torch.randn(B, H, W, device=device, requires_grad=True)
    target_binary = torch.randint(0, 2, (B, H, W), device=device)

    loss_hinge = criterion_hinge(logits_binary, target_binary)
    print(f"   Hinge Loss: {loss_hinge.item():.4f}")

    loss_hinge.backward()
    assert logits_binary.grad is not None, "Gradients should flow for hinge loss"
    print(f"   Gradients: OK")

    print("\nAll Lovasz tests passed!")


if __name__ == "__main__":
    test_lovasz()
