# src/data/sampling/sampling.py
"""
Sampling strategies for handling class imbalance in xBD dataset.

This module provides weighted sampling based on damage severity to address
the severe class imbalance in building damage classification tasks.
"""

import ast
import random
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd
import torch
from torch.utils.data import WeightedRandomSampler


def parse_pixel_distribution(pixel_dist_str: str) -> dict:
    """Parse pixel distribution string to dictionary.
    
    Args:
        pixel_dist_str: String representation of dictionary, e.g., "{0: 256005, 1: 6139}"
    
    Returns:
        Dictionary mapping class IDs to pixel counts.
    """
    try:
        return ast.literal_eval(pixel_dist_str)
    except (ValueError, SyntaxError) as e:
        raise ValueError(f"Failed to parse pixel_distribution: {pixel_dist_str}") from e


def compute_damage_ratios(pixel_dist: dict) -> Tuple[float, float, float]:
    """Compute damage ratios from pixel distribution.
    
    Args:
        pixel_dist: Dictionary mapping class IDs to pixel counts.
                   xBD classes: 0=Background, 1=No Damage, 2=Minor, 3=Major, 4=Destroyed
    
    Returns:
        Tuple of (damage_ratio, severe_ratio, building_ratio):
        - damage_ratio: (minor + major + destroyed) / total_pixels
        - severe_ratio: (major + destroyed) / total_pixels
        - building_ratio: (no_damage + minor + major + destroyed) / total_pixels
    """
    total_pixels = sum(pixel_dist.values())
    
    if total_pixels == 0:
        return 0.0, 0.0, 0.0
    
    # Extract pixel counts for each class (default to 0 if not present)
    background = pixel_dist.get(0, 0)
    no_damage = pixel_dist.get(1, 0)
    minor = pixel_dist.get(2, 0)
    major = pixel_dist.get(3, 0)
    destroyed = pixel_dist.get(4, 0)
    
    # Compute ratios
    damage_pixels = minor + major + destroyed
    severe_pixels = major + destroyed
    building_pixels = no_damage + minor + major + destroyed
    
    damage_ratio = damage_pixels / total_pixels
    severe_ratio = severe_pixels / total_pixels
    building_ratio = building_pixels / total_pixels
    
    return damage_ratio, severe_ratio, building_ratio


def compute_sample_weight(damage_ratio: float, severe_ratio: float) -> float:
    """Compute weight for a sample based on damage ratios.
    
    Weighting strategy:
    - If severe_ratio > 0: weight = 6.0 (highest priority for severe damage)
    - Else if damage_ratio > 0: weight = 3.0 (medium priority for any damage)
    - Else (pure background/no-building): weight = 1.0 (baseline)
    
    Args:
        damage_ratio: Ratio of (minor + major + destroyed) pixels to total
        severe_ratio: Ratio of (major + destroyed) pixels to total
    
    Returns:
        Sample weight (float).
    """
    if severe_ratio > 0:
        return 6.0
    elif damage_ratio > 0:
        return 3.0
    else:
        return 1.0


def filter_extreme_background(
    building_ratio: float,
    keep_probability: float = 0.15,
    threshold: float = 0.001
) -> bool:
    """Filter extreme background tiles (optional pre-sampling filter).
    
    For tiles with very few buildings (building_ratio < threshold),
    keep them with a low probability to maintain some negative samples
    while reducing the overwhelming background class.
    
    Args:
        building_ratio: Ratio of building pixels to total pixels
        keep_probability: Probability of keeping extreme background tiles (default: 0.15)
        threshold: Building ratio threshold below which tile is considered extreme background (default: 0.001)
    
    Returns:
        True if tile should be kept, False if it should be dropped.
    """
    if building_ratio < threshold:
        return random.random() < keep_probability
    return True


def get_xbd_bucket(pixel_dist_dict: dict) -> Tuple[str, bool]:
    """Determine xBD bucket category for a tile based on pixel distribution.
    
    Bucket rules:
    - empty: total_building == 0 (classes 1..4 all zero)
    - building: building_pixels > 0 but damage_pixels == 0 (class 1 > 0, classes 2/3/4 == 0)
    - damage: any of classes 2/3/4 > 0
    - destroyed: class 4 > 0 (subset of damage bucket)
    
    Args:
        pixel_dist_dict: Dictionary mapping class IDs to pixel counts.
                        xBD classes: 0=Background, 1=No Damage, 2=Minor, 3=Major, 4=Destroyed
    
    Returns:
        Tuple of (bucket_name, is_destroyed):
        - bucket_name: "empty", "building", or "damage"
        - is_destroyed: True if class 4 > 0, False otherwise
    """
    # Extract pixel counts for each class (default to 0 if not present)
    no_damage = pixel_dist_dict.get(1, 0)
    minor = pixel_dist_dict.get(2, 0)
    major = pixel_dist_dict.get(3, 0)
    destroyed = pixel_dist_dict.get(4, 0)
    
    # Compute totals
    total_building = no_damage + minor + major + destroyed
    damage_pixels = minor + major + destroyed
    
    # Check for destroyed (class 4 > 0)
    is_destroyed = destroyed > 0
    
    # Determine bucket
    if total_building == 0:
        return "empty", is_destroyed
    elif damage_pixels == 0:
        return "building", is_destroyed
    else:
        return "damage", is_destroyed


def load_xbd_registry(registry_path: Optional[Path] = None) -> pd.DataFrame:
    """Load xBD master registry CSV file.
    
    Args:
        registry_path: Path to xbd_master_registry.csv. If None, uses default location.
    
    Returns:
        DataFrame with xBD metadata.
    """
    if registry_path is None:
        # Path resolution: from src/data/sampling/sampling.py to root/data/metadata/xbd_master_registry.csv
        registry_path = (
            Path(__file__).parent.parent.parent.parent 
            / "data" / "metadata" / "xbd_master_registry.csv"
        )
    
    if not registry_path.exists():
        raise FileNotFoundError(
            f"xBD registry file not found at: {registry_path}. "
            f"Please ensure the file exists."
        )
    
    return pd.read_csv(registry_path)


def create_xbd_weighted_sampler(
    registry_path: Optional[Path] = None,
    train_tiers: Optional[List[str]] = None,
    filter_extreme_bg: bool = False,
    extreme_bg_keep_prob: float = 0.15,
    extreme_bg_threshold: float = 0.001,
    num_samples: Optional[int] = None,
    replacement: bool = True,
    generator: Optional[torch.Generator] = None
) -> Tuple[WeightedRandomSampler, List[int]]:
    """Create a weighted random sampler for xBD training data.
    
    NOTE: Legacy alternative method; not used when BucketBatchSampler is enabled.
    This function is kept for backward compatibility but is superseded by bucket-based
    smart sampling in BucketBatchSampler.
    
    Reads xbd_master_registry.csv and computes weights based on damage severity:
    - Severe damage (major + destroyed): weight = 6.0
    - Any damage (minor + major + destroyed): weight = 3.0
    - Pure background: weight = 1.0
    
    Filters to training tiers (default: tier3) and optionally filters extreme background tiles.
    
    Args:
        registry_path: Path to xbd_master_registry.csv. If None, uses default location.
        train_tiers: List of tier names to include (default: ['tier3'] for training).
        filter_extreme_bg: If True, apply extreme background filtering (default: False).
        extreme_bg_keep_prob: Probability of keeping extreme background tiles (default: 0.15).
        extreme_bg_threshold: Building ratio threshold for extreme background (default: 0.001).
        num_samples: Number of samples to draw. If None, uses number of valid samples after filtering.
        replacement: Whether to sample with replacement (default: True).
        generator: Optional torch.Generator for reproducibility.
    
    Returns:
        Tuple of (WeightedRandomSampler, valid_indices):
        - sampler: PyTorch WeightedRandomSampler
        - valid_indices: List of indices in the original registry that were kept
    """
    # Load registry
    df = load_xbd_registry(registry_path)
    
    # Filter to training tiers (default: tier3)
    if train_tiers is None:
        train_tiers = ['tier3']
    
    # Check available tiers before filtering
    available_tiers = df['tier'].unique().tolist() if 'tier' in df.columns else []
    
    df = df[df['tier'].isin(train_tiers)].copy()
    
    if len(df) == 0:
        raise ValueError(
            f"No samples found in specified tiers: {train_tiers}. "
            f"Available tiers in registry: {available_tiers}"
        )
    
    weights = []
    valid_indices = []
    
    for idx, row in df.iterrows():
        # Parse pixel distribution
        pixel_dist_str = row['pixel_distribution']
        pixel_dist = parse_pixel_distribution(pixel_dist_str)
        
        # Compute ratios
        damage_ratio, severe_ratio, building_ratio = compute_damage_ratios(pixel_dist)
        
        # Optional: Filter extreme background tiles
        if filter_extreme_bg:
            if not filter_extreme_background(
                building_ratio,
                keep_probability=extreme_bg_keep_prob,
                threshold=extreme_bg_threshold
            ):
                continue  # Skip this sample
        
        # Compute weight
        weight = compute_sample_weight(damage_ratio, severe_ratio)
        weights.append(weight)
        valid_indices.append(idx)
    
    if len(weights) == 0:
        raise ValueError(
            "No valid samples found after filtering. "
            "Check your filter parameters or registry file."
        )
    
    # Convert to tensor
    weights_tensor = torch.tensor(weights, dtype=torch.float32)
    
    # Set num_samples if not provided
    if num_samples is None:
        num_samples = len(weights)
    
    # Create sampler
    sampler = WeightedRandomSampler(
        weights=weights_tensor,
        num_samples=num_samples,
        replacement=replacement,
        generator=generator
    )
    
    return sampler, valid_indices


def get_xbd_sampler(
    registry_path: Optional[Path] = None,
    train_tiers: Optional[List[str]] = None,
    filter_extreme_bg: bool = False,
    extreme_bg_keep_prob: float = 0.15,
    extreme_bg_threshold: float = 0.001,
    num_samples: Optional[int] = None,
    replacement: bool = True,
    generator: Optional[torch.Generator] = None
) -> WeightedRandomSampler:
    """Convenience function to get xBD weighted sampler (returns only sampler).
    
    NOTE: Legacy alternative method; not used when BucketBatchSampler is enabled.
    This function is kept for backward compatibility but is superseded by bucket-based
    smart sampling in BucketBatchSampler.
    
    This is a simplified interface that returns only the sampler, discarding
    the valid_indices. Use create_xbd_weighted_sampler if you need the indices.
    
    Args:
        registry_path: Path to xbd_master_registry.csv. If None, uses default location.
        train_tiers: List of tier names to include (default: ['tier3'] for training).
        filter_extreme_bg: If True, apply extreme background filtering (default: False).
        extreme_bg_keep_prob: Probability of keeping extreme background tiles (default: 0.15).
        extreme_bg_threshold: Building ratio threshold for extreme background (default: 0.001).
        num_samples: Number of samples to draw. If None, uses number of valid samples after filtering.
        replacement: Whether to sample with replacement (default: True).
        generator: Optional torch.Generator for reproducibility.
    
    Returns:
        PyTorch WeightedRandomSampler for xBD training data.
    """
    sampler, _ = create_xbd_weighted_sampler(
        registry_path=registry_path,
        train_tiers=train_tiers,
        filter_extreme_bg=filter_extreme_bg,
        extreme_bg_keep_prob=extreme_bg_keep_prob,
        extreme_bg_threshold=extreme_bg_threshold,
        num_samples=num_samples,
        replacement=replacement,
        generator=generator
    )
    return sampler
