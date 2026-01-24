"""Density-aware sampling utilities for rare classes.

This module computes per-tile sampling weights based on the percentage of
rare-class pixels in each tile, then converts those weights into sampling
probabilities for batch sampling. The weights are capped and normalized to
avoid extreme sampling skew that could destabilize training.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from .sampling import parse_pixel_distribution


def compute_rare_pixel_pct(
    pixel_dist: Dict[int, int],
    rare_class_ids: Iterable[int]
) -> float:
    """Compute percent of rare pixels in a tile (0-100)."""
    total_pixels = sum(pixel_dist.values())
    if total_pixels <= 0:
        return 0.0

    rare_pixels = 0
    for class_id in rare_class_ids:
        rare_pixels += pixel_dist.get(int(class_id), 0)

    return 100.0 * rare_pixels / total_pixels


def assign_density_bucket(
    rare_pct: float,
    buckets: List[Dict[str, float]]
) -> Dict[str, float]:
    """Assign a density bucket based on rare pixel percentage.

    Buckets are evaluated in order. Each bucket should define:
    - name: str
    - min_pct: float
    - max_pct: Optional[float] (None = no upper bound)
    - weight: float
    """
    # Explicit background bucket for 0% rare pixels
    for bucket in buckets:
        if bucket.get("min_pct", 0.0) == 0.0 and bucket.get("max_pct", 0.0) == 0.0:
            if rare_pct == 0.0:
                return bucket

    for bucket in buckets:
        min_pct = bucket.get("min_pct", 0.0)
        max_pct = bucket.get("max_pct", None)

        if max_pct is None:
            if rare_pct > min_pct:
                return bucket
        else:
            if rare_pct > min_pct and rare_pct <= max_pct:
                return bucket

    # Fallback to first bucket if none matched
    return buckets[0]


def compute_density_weights(
    pixel_dist_series: Iterable[str],
    rare_class_ids: Iterable[int],
    buckets: List[Dict[str, float]],
    min_weight: float = 1.0,
    max_weight: float = 6.0,
    normalize: bool = True
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Compute density-aware sampling weights for a dataset.

    Returns:
        weights: np.ndarray of shape [N]
        bucket_counts: dict bucket_name -> count
    """
    weights: List[float] = []
    bucket_counts: Dict[str, int] = {}

    for pixel_dist_str in pixel_dist_series:
        try:
            if pixel_dist_str is None or pixel_dist_str == "" or str(pixel_dist_str).lower() == "nan":
                pixel_dist = {}
            else:
                pixel_dist = parse_pixel_distribution(str(pixel_dist_str))
        except Exception:
            pixel_dist = {}

        rare_pct = compute_rare_pixel_pct(pixel_dist, rare_class_ids)
        bucket = assign_density_bucket(rare_pct, buckets)
        weight = float(bucket.get("weight", 1.0))
        weight = max(min_weight, min(weight, max_weight))

        bucket_name = bucket.get("name", "unknown")
        bucket_counts[bucket_name] = bucket_counts.get(bucket_name, 0) + 1
        weights.append(weight)

    weights_array = np.asarray(weights, dtype=np.float64)
    if weights_array.size == 0:
        return weights_array, bucket_counts

    if normalize:
        mean_weight = float(weights_array.mean())
        if mean_weight > 0:
            weights_array = weights_array / mean_weight

    return weights_array, bucket_counts


def normalize_probs(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalize probability vector safely."""
    total = probs.sum()
    if total <= eps:
        return np.ones_like(probs, dtype=np.float64) / max(1, probs.size)
    return probs / total


def blend_probabilities(
    rare_probs: Optional[np.ndarray],
    blend_weights: Dict[str, float],
    dataset_size: int
) -> np.ndarray:
    """Blend rare-probabilities with uniform random sampling."""
    random_probs = np.ones(dataset_size, dtype=np.float64) / max(1, dataset_size)

    rare_weight = float(blend_weights.get("rare", 0.0))
    random_weight = float(blend_weights.get("random", 0.0))

    total = rare_weight + random_weight
    if total <= 0:
        return random_probs

    rare_probs_norm = normalize_probs(rare_probs) if rare_probs is not None else random_probs
    blended = (rare_weight * rare_probs_norm) + (random_weight * random_probs)
    return normalize_probs(blended)


class WeightedBatchSampler:
    """Batch sampler using fixed per-sample probabilities."""

    def __init__(
        self,
        dataset_size: int,
        batch_size: int,
        steps_per_epoch: int,
        probs: np.ndarray,
        seed: Optional[int] = None,
        replacement: bool = True
    ):
        self.dataset_size = int(dataset_size)
        self.batch_size = int(batch_size)
        self.steps_per_epoch = int(steps_per_epoch)
        self.replacement = bool(replacement)
        self.rng = np.random.RandomState(seed)
        self.probs = normalize_probs(np.asarray(probs, dtype=np.float64))

    def set_probs(self, probs: np.ndarray):
        """Update sampling probabilities."""
        self.probs = normalize_probs(np.asarray(probs, dtype=np.float64))

    def __iter__(self):
        replace = self.replacement or (self.batch_size > self.dataset_size)
        for _ in range(self.steps_per_epoch):
            batch_indices = self.rng.choice(
                self.dataset_size,
                size=self.batch_size,
                replace=replace,
                p=self.probs
            ).tolist()
            yield batch_indices

    def __len__(self) -> int:
        return self.steps_per_epoch
