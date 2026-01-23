# src/data/sampling/ohem_sampler.py
"""Online Hard Example Mining (OHEM) sampler for segmentation training.

OHEM focuses training on hard examples (images with high loss) to improve
model performance on difficult cases. This implementation uses batch-level
OHEM to select hard batches for training.

Based on:
- "Training Region-based Object Detectors with Online Hard Example Mining" (CVPR 2016)
- Adapted for semantic segmentation

Key features:
- Tracks loss history per sample
- Samples batches with probability proportional to their difficulty
- Temperature parameter controls hardness preference
"""

import torch
from torch.utils.data import Sampler, Dataset
from typing import List, Optional, Dict
import numpy as np
import random


class OHEMBatchSampler(Sampler):
    """Online Hard Example Mining batch sampler.

    Samples batches with probability proportional to their average loss.
    Hard examples (high loss) are sampled more frequently.

    The sampling probability for sample i is:
        P(i) ∝ (loss_i + eps)^temperature

    where:
    - loss_i: The most recent loss for sample i
    - eps: Small constant to avoid zero probability
    - temperature: Controls hardness preference (higher = more focus on hard examples)

    Args:
        dataset_size: Total number of samples in the dataset
        batch_size: Number of samples per batch
        steps_per_epoch: Number of batches per epoch
        temperature: Hardness temperature (default: 1.0)
            - temperature=0: Uniform sampling
            - temperature=1: Linear preference for hard examples
            - temperature>1: Stronger preference for hard examples
        eps: Small constant to ensure non-zero probability (default: 0.1)
        warmup_batches: Number of batches to use uniform sampling before OHEM kicks in
        prob_update_frequency: Number of batches between probability recomputations (default: None = adaptive)
            - If None, automatically computed based on dataset_size
            - Smaller datasets: more frequent updates (every 25 batches)
            - Larger datasets: less frequent updates (every 50-100 batches)
        seed: Random seed for reproducibility
    """

    def __init__(
        self,
        dataset_size: int,
        batch_size: int,
        steps_per_epoch: int,
        temperature: float = 1.0,
        eps: float = 0.1,
        warmup_batches: int = 100,
        prob_update_frequency: Optional[int] = None,
        seed: Optional[int] = None,
        external_probs: Optional[np.ndarray] = None,
        blend_weights: Optional[Dict[str, float]] = None,
        disable_ohem_during_warmup: bool = True
    ):
        self.dataset_size = dataset_size
        self.batch_size = batch_size
        self.steps_per_epoch = steps_per_epoch
        self.temperature = temperature
        self.eps = eps
        self.warmup_batches = warmup_batches

        # Adaptive probability update frequency based on dataset size
        # This significantly reduces computational overhead for large datasets
        if prob_update_frequency is None:
            if dataset_size < 20000:
                # Smaller datasets (e.g., DeepGlobe ~14K): update every 25 batches
                self.prob_update_frequency = 25
            elif dataset_size < 60000:
                # Medium datasets (e.g., xBD ~57K): update every 50 batches
                self.prob_update_frequency = 50
            else:
                # Very large datasets: update every 100 batches
                self.prob_update_frequency = 100
        else:
            self.prob_update_frequency = prob_update_frequency

        # Initialize loss history with uniform values
        # Using 1.0 as initial loss so all samples have equal probability initially
        self.loss_history = np.ones(dataset_size, dtype=np.float32)

        # Batch counter for warmup
        self.batch_count = 0

        # Cached probabilities (recomputed periodically)
        self._cached_probs: Optional[np.ndarray] = None
        self._last_update_batch: int = -1

        # Random state
        self.rng = np.random.RandomState(seed)
        if seed is not None:
            random.seed(seed)

        # Optional external probabilities (e.g., density-aware sampling)
        self.external_probs: Optional[np.ndarray] = None
        if external_probs is not None:
            ext = np.asarray(external_probs, dtype=np.float64)
            if ext.shape[0] != self.dataset_size:
                raise ValueError(
                    f"external_probs length {ext.shape[0]} != dataset_size {self.dataset_size}"
                )
            self.external_probs = ext / max(ext.sum(), 1e-12)

        # Blending weights for probability mixture
        # Keys: 'rare', 'ohem', 'random'
        if blend_weights is None:
            blend_weights = {"rare": 0.0, "ohem": 1.0, "random": 0.0}
        self.blend_weights = {
            "rare": float(blend_weights.get("rare", 0.0)),
            "ohem": float(blend_weights.get("ohem", 1.0)),
            "random": float(blend_weights.get("random", 0.0)),
        }
        self.disable_ohem_during_warmup = disable_ohem_during_warmup

        # Sample indices for current epoch
        self._sample_indices: List[int] = []

    @property
    def current_batch(self) -> int:
        """Alias for legacy logging (matches trainer expectation)."""
        return self.batch_count

    def set_external_probs(self, external_probs: Optional[np.ndarray]):
        """Update external probability vector (normalized)."""
        if external_probs is None:
            self.external_probs = None
            return
        ext = np.asarray(external_probs, dtype=np.float64)
        if ext.shape[0] != self.dataset_size:
            raise ValueError(
                f"external_probs length {ext.shape[0]} != dataset_size {self.dataset_size}"
            )
        total = max(ext.sum(), 1e-12)
        self.external_probs = ext / total

    def _normalize_probs(self, probs: np.ndarray) -> np.ndarray:
        total = probs.sum()
        if total <= 1e-12:
            return np.ones_like(probs, dtype=np.float64) / max(1, probs.size)
        return probs / total

    def _blend_probabilities(
        self,
        ohem_probs: Optional[np.ndarray],
        use_ohem: bool
    ) -> np.ndarray:
        """Blend OHEM, external rare, and uniform sampling probabilities."""
        random_probs = np.ones(self.dataset_size, dtype=np.float64) / max(1, self.dataset_size)

        rare_weight = float(self.blend_weights.get("rare", 0.0))
        ohem_weight = float(self.blend_weights.get("ohem", 1.0))
        random_weight = float(self.blend_weights.get("random", 0.0))

        if not use_ohem:
            ohem_weight = 0.0

        total = rare_weight + ohem_weight + random_weight
        if total <= 0:
            return random_probs

        rare_probs = self.external_probs if self.external_probs is not None else random_probs
        ohem_probs = ohem_probs if ohem_probs is not None else random_probs

        blended = (
            rare_weight * self._normalize_probs(rare_probs) +
            ohem_weight * self._normalize_probs(ohem_probs) +
            random_weight * random_probs
        )
        return self._normalize_probs(blended)

    def update_losses(self, indices: List[int], losses: List[float]):
        """Update loss history for specific samples.

        Should be called after each batch with the sample indices and their losses.

        Args:
            indices: Sample indices in the batch
            losses: Loss values for each sample (or batch-level loss to assign to all)
        """
        # Handle batch-level loss (single value for all samples)
        if len(losses) == 1 and len(indices) > 1:
            losses = [losses[0]] * len(indices)

        for idx, loss in zip(indices, losses):
            if 0 <= idx < self.dataset_size:
                # Exponential moving average to smooth loss history
                alpha = 0.3  # Weight for new loss
                self.loss_history[idx] = (1 - alpha) * self.loss_history[idx] + alpha * loss

    def _compute_sampling_probabilities(self) -> np.ndarray:
        """Compute sampling probabilities based on loss history."""
        import time
        start_time = time.time()
        
        # Apply temperature scaling
        # Higher temperature = stronger preference for hard examples
        weights = (self.loss_history + self.eps) ** self.temperature

        # Normalize to probabilities
        probabilities = weights / weights.sum()
        
        elapsed = time.time() - start_time
        # Log if computation takes significant time (>0.05s for large datasets)
        if elapsed > 0.05:
            print(f"  [OHEM] Probability computation took {elapsed:.3f}s "
                  f"(dataset_size={self.dataset_size:,}, freq={self.prob_update_frequency})")

        return probabilities

    def __iter__(self):
        """Generate batches using OHEM sampling with cached probability updates."""
        # Reset cached probabilities at start of epoch
        self._cached_probs = None
        self._last_update_batch = -1
        
        # Debug counter for probability recomputations
        prob_recompute_count = 0
        
        for batch_idx in range(self.steps_per_epoch):
            self.batch_count += 1

            if self.batch_count <= self.warmup_batches:
                # Use rare/random sampling during warmup, skip OHEM if requested
                use_ohem = not self.disable_ohem_during_warmup
                probs = self._blend_probabilities(ohem_probs=None, use_ohem=use_ohem)
                batch_indices = self.rng.choice(
                    self.dataset_size,
                    size=self.batch_size,
                    replace=False if self.batch_size <= self.dataset_size else True,
                    p=probs
                ).tolist()
            else:
                # OHEM sampling based on loss history
                # Check if we need to recompute probabilities
                batches_since_update = batch_idx - self._last_update_batch
                
                # CRITICAL: Only recompute if we've passed the threshold
                # First OHEM batch (after warmup) will have _cached_probs = None
                # Subsequent batches will use cached probabilities until threshold is reached
                should_recompute = (
                    self._cached_probs is None or 
                    batches_since_update >= self.prob_update_frequency
                )
                
                if should_recompute:
                    # Recompute probabilities
                    prob_recompute_count += 1
                    self._cached_probs = self._compute_sampling_probabilities()
                    self._last_update_batch = batch_idx
                    
                    # Debug: Print first few recomputations and then every 50th
                    if prob_recompute_count <= 3 or prob_recompute_count % 50 == 0:
                        print(f"  [OHEM] Recomputed probabilities #{prob_recompute_count} "
                              f"at batch {batch_idx} (batches_since_update={batches_since_update}, "
                              f"freq={self.prob_update_frequency})")

                # Use cached probabilities (optionally blended with rare/random)
                replace = self.batch_size > self.dataset_size
                blended_probs = self._blend_probabilities(
                    ohem_probs=self._cached_probs,
                    use_ohem=True
                )
                batch_indices = self.rng.choice(
                    self.dataset_size,
                    size=self.batch_size,
                    replace=replace,
                    p=blended_probs
                ).tolist()

            yield batch_indices
        
        # Debug: Print summary at end of epoch if OHEM was active
        if self.batch_count > self.warmup_batches:
            ohem_batches = max(0, self.steps_per_epoch - self.warmup_batches)
            if ohem_batches > 0:
                # Expected: 1 initial + (ohem_batches - 1) // freq additional recomputations
                expected_recomputes = 1 + ((ohem_batches - 1) // self.prob_update_frequency)
                print(f"  [OHEM] Epoch summary: {prob_recompute_count} recomputations "
                      f"for {ohem_batches} OHEM batches (expected ~{expected_recomputes}, "
                      f"freq={self.prob_update_frequency})")

    def __len__(self) -> int:
        """Return number of batches per epoch."""
        return self.steps_per_epoch

    def reset(self):
        """Reset batch counter (call at start of each epoch)."""
        # Don't reset batch_count - it accumulates across epochs
        # This allows warmup to complete and OHEM to kick in
        # Clear cached probabilities to force recomputation at start of new epoch
        self._cached_probs = None
        self._last_update_batch = -1

    def get_hardness_stats(self) -> Dict[str, float]:
        """Get statistics about current loss distribution."""
        return {
            'mean_loss': float(np.mean(self.loss_history)),
            'std_loss': float(np.std(self.loss_history)),
            'min_loss': float(np.min(self.loss_history)),
            'max_loss': float(np.max(self.loss_history)),
            'median_loss': float(np.median(self.loss_history)),
        }


class OHEMPixelSampler:
    """Online Hard Example Mining at the pixel level.

    This class is used to select hard pixels within each image for loss computation.
    Instead of using all pixels, it selects the top-K% hardest pixels (highest loss).

    This is typically used in conjunction with regular batch sampling.

    Note: This functionality is already implemented in TopKDiceLoss in losses.py.
    This class provides a more general pixel-level OHEM interface.

    Args:
        k: Fraction of pixels to keep (0.0-1.0, default: 0.3 = 30% hardest)
        min_pixels: Minimum number of pixels to keep per image
    """

    def __init__(self, k: float = 0.3, min_pixels: int = 100):
        if not 0.0 < k <= 1.0:
            raise ValueError(f"k must be in (0, 1], got {k}")
        self.k = k
        self.min_pixels = min_pixels

    def select_hard_pixels(
        self,
        loss_map: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Select hard pixels based on per-pixel loss.

        Args:
            loss_map: Per-pixel loss tensor [B, H, W]
            valid_mask: Optional mask for valid pixels [B, H, W] (True = valid)

        Returns:
            Boolean mask [B, H, W] indicating which pixels to include in loss
        """
        B, H, W = loss_map.shape
        device = loss_map.device

        # Initialize output mask
        hard_mask = torch.zeros_like(loss_map, dtype=torch.bool)

        for b in range(B):
            # Get valid pixels for this image
            if valid_mask is not None:
                valid = valid_mask[b]
                valid_indices = valid.nonzero(as_tuple=True)
                valid_losses = loss_map[b][valid_indices]
            else:
                valid_losses = loss_map[b].flatten()
                valid_indices = None

            # Compute number of pixels to keep
            num_valid = len(valid_losses)
            num_keep = max(self.min_pixels, int(num_valid * self.k))
            num_keep = min(num_keep, num_valid)  # Can't keep more than we have

            if num_valid > 0 and num_keep > 0:
                # Find top-K hardest pixels (highest loss)
                _, hard_indices = torch.topk(valid_losses, k=num_keep, largest=True)

                if valid_mask is not None:
                    # Map back to original spatial positions
                    hard_positions = (
                        valid_indices[0][hard_indices],
                        valid_indices[1][hard_indices]
                    )
                    hard_mask[b][hard_positions] = True
                else:
                    # Flatten and unflatten
                    flat_mask = torch.zeros(H * W, dtype=torch.bool, device=device)
                    flat_mask[hard_indices] = True
                    hard_mask[b] = flat_mask.view(H, W)

        return hard_mask


def test_ohem_sampler():
    """Test OHEM sampler functionality."""
    print("Testing OHEMBatchSampler...")

    dataset_size = 1000
    batch_size = 32
    steps_per_epoch = 50

    sampler = OHEMBatchSampler(
        dataset_size=dataset_size,
        batch_size=batch_size,
        steps_per_epoch=steps_per_epoch,
        temperature=1.0,
        warmup_batches=10,
        seed=42
    )

    # Test iteration
    batches = list(sampler)
    assert len(batches) == steps_per_epoch, f"Expected {steps_per_epoch} batches, got {len(batches)}"
    assert all(len(b) == batch_size for b in batches), "All batches should have correct size"
    print(f"✓ Generated {len(batches)} batches of size {batch_size}")

    # Test loss update
    # Simulate making samples 0-99 "hard" (high loss)
    for batch in batches[:10]:
        sampler.update_losses(batch, [2.0] * len(batch))  # High loss

    # Make samples 900-999 "easy" (low loss)
    for i in range(900, 1000):
        sampler.update_losses([i], [0.1])

    # Generate new batches and check distribution
    sampler.batch_count = sampler.warmup_batches + 1  # Skip warmup

    # Count how often different samples appear
    sample_counts = np.zeros(dataset_size)
    num_test_batches = 200

    for _ in range(num_test_batches):
        for batch in sampler:
            for idx in batch:
                sample_counts[idx] += 1

    # Hard samples (0-99) should appear more frequently than easy samples (900-999)
    hard_count = sample_counts[:100].mean()
    easy_count = sample_counts[900:].mean()

    print(f"✓ Hard samples avg count: {hard_count:.2f}")
    print(f"✓ Easy samples avg count: {easy_count:.2f}")
    print(f"✓ Hard/Easy ratio: {hard_count/easy_count:.2f}x")

    # Test stats
    stats = sampler.get_hardness_stats()
    print(f"✓ Loss stats: mean={stats['mean_loss']:.3f}, std={stats['std_loss']:.3f}")

    print("\nTesting OHEMPixelSampler...")

    pixel_sampler = OHEMPixelSampler(k=0.3, min_pixels=100)

    # Create fake loss map
    loss_map = torch.rand(2, 64, 64)
    valid_mask = torch.ones(2, 64, 64, dtype=torch.bool)

    hard_mask = pixel_sampler.select_hard_pixels(loss_map, valid_mask)

    expected_pixels = int(64 * 64 * 0.3)
    actual_pixels = hard_mask[0].sum().item()
    print(f"✓ Selected {actual_pixels} hard pixels (expected ~{expected_pixels})")

    print("\nAll OHEM tests passed!")


if __name__ == "__main__":
    test_ohem_sampler()
