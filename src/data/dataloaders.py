# src/data/dataloaders.py
"""DataLoader setup for multi-task training."""

import random
import numpy as np
import torch
import pandas as pd
from torch.utils.data import DataLoader, WeightedRandomSampler
from pathlib import Path
from typing import Tuple, Optional

from .dataset import DeepGlobeDataset, XBDDataset
from .indexing.splits import get_deepglobe_split, get_xbd_split
from .sampling import parse_pixel_distribution, compute_damage_ratios, compute_sample_weight


def worker_init_fn(worker_id: int, seed: int):
    """Initialize worker with deterministic seed.
    
    Args:
        worker_id: Worker process ID
        seed: Base seed (will be offset by worker_id)
    """
    worker_seed = seed + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def create_xbd_weights_from_dataframe(df) -> torch.Tensor:
    """Create weights array directly from dataset dataframe.
    
    This ensures indices align 1:1 with the dataset.
    
    Args:
        df: DataFrame with 'pixel_distribution' column
    
    Returns:
        Tensor of weights for WeightedRandomSampler
    """
    weights = []
    
    for idx, row in df.iterrows():
        try:
            # Parse pixel distribution with defensive fallback
            pixel_dist_str = row.get('pixel_distribution', '{}')
            if pd.isna(pixel_dist_str) or pixel_dist_str == '':
                # Default weight for missing/invalid data
                weight = 1.0
            else:
                pixel_dist = parse_pixel_distribution(pixel_dist_str)
                # Check if parsed dict is empty (prevents division by zero in compute_damage_ratios)
                if not pixel_dist:
                    # Empty dict means no pixel data - use default weight
                    weight = 1.0
                else:
                    # Compute ratios
                    damage_ratio, severe_ratio, _ = compute_damage_ratios(pixel_dist)
                    # Compute weight
                    weight = compute_sample_weight(damage_ratio, severe_ratio)
        except Exception:
            # Catch all exceptions (ValueError, KeyError, TypeError, AttributeError, etc.)
            # Fallback to default weight if anything fails
            weight = 1.0
        
        weights.append(weight)
    
    return torch.tensor(weights, dtype=torch.float32)


def create_dataloaders(
    batch_size: int = 8,
    num_workers: int = 4,
    deepglobe_metadata_path: Optional[Path] = None,
    xbd_metadata_path: Optional[Path] = None,
    seed: Optional[int] = None
) -> Tuple[DataLoader, DataLoader, DataLoader, DataLoader]:
    """Create DataLoaders for multi-task training.
    
    Args:
        batch_size: Batch size for all loaders
        num_workers: Number of worker processes
        deepglobe_metadata_path: Optional path to DeepGlobe metadata CSV
        xbd_metadata_path: Optional path to xBD metadata CSV
        seed: Random seed for reproducibility. If None, no deterministic seeding.
            Note: Even with seed set, WeightedRandomSampler + multi-worker + Albumentations
            transforms may still have slight variations due to OpenCV internals and GPU operations.
            Expect approximate reproducibility, not bit-identical runs.
    
    Returns:
        Tuple of (dg_train, dg_val, xbd_train, xbd_val) DataLoaders
    """
    # Set seed for reproducibility
    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        random.seed(seed)
        generator = torch.Generator()
        generator.manual_seed(seed)
        # Create worker_init_fn for deterministic workers
        worker_init = lambda wid: worker_init_fn(wid, seed)
    else:
        generator = None
        worker_init = None  # No deterministic seeding
    
    # Load DeepGlobe splits
    print("\n[DeepGlobe Split Loading]")
    dg_train_df = get_deepglobe_split('train', deepglobe_metadata_path)
    print(f"  Train split: {len(dg_train_df)} samples loaded")
    
    dg_val_df = get_deepglobe_split('valid', deepglobe_metadata_path)
    print(f"  Validation split: {len(dg_val_df)} samples loaded")
    
    # CRITICAL: Verify validation split is not empty
    if len(dg_val_df) == 0:
        raise ValueError(
            "DeepGlobe validation split is EMPTY! "
            "This will cause mIoU=0.0. Check your metadata CSV and ensure 'split' column contains 'valid' entries."
        )
    
    # Load xBD splits
    print("\n[xBD Split Loading]")
    xbd_train_df = get_xbd_split('train', xbd_metadata_path)
    print(f"  Train split: {len(xbd_train_df)} samples loaded")
    xbd_val_df = get_xbd_split('val', xbd_metadata_path)
    print(f"  Validation split: {len(xbd_val_df)} samples loaded")
    
    # Create datasets
    print("\n[Dataset Creation]")
    dg_train_dataset = DeepGlobeDataset(dg_train_df, split='train')
    print(f"  DeepGlobe train dataset: {len(dg_train_dataset)} samples")
    
    dg_val_dataset = DeepGlobeDataset(dg_val_df, split='valid')
    print(f"  DeepGlobe val dataset: {len(dg_val_dataset)} samples")
    
    # CRITICAL: Verify validation dataset is not empty
    if len(dg_val_dataset) == 0:
        raise ValueError(
            "DeepGlobe validation dataset is EMPTY! "
            "Dataset filtering may have removed all tiles. Check dataset filtering logic."
        )
    
    xbd_train_dataset = XBDDataset(xbd_train_df, split='train')
    print(f"  xBD train dataset: {len(xbd_train_dataset)} samples")
    xbd_val_dataset = XBDDataset(xbd_val_df, split='val')
    print(f"  xBD val dataset: {len(xbd_val_dataset)} samples")
    
    # Create xBD weighted sampler directly from dataset dataframe
    # This ensures indices align 1:1 (weights[i] corresponds to dataset[i])
    xbd_weights = create_xbd_weights_from_dataframe(xbd_train_df)
    xbd_sampler = WeightedRandomSampler(
        weights=xbd_weights,
        num_samples=len(xbd_train_df),
        replacement=True,
        generator=generator
    )
    
    # Create DataLoaders
    dg_train = DataLoader(
        dg_train_dataset,
        batch_size=batch_size,
        shuffle=True,  # DeepGlobe train: shuffle=True
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        generator=generator,  # For deterministic shuffling
        worker_init_fn=worker_init
    )
    
    dg_val = DataLoader(
        dg_val_dataset,
        batch_size=batch_size,
        shuffle=False,  # Val loaders: sequential
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        worker_init_fn=worker_init
    )
    
    xbd_train = DataLoader(
        xbd_train_dataset,
        batch_size=batch_size,
        sampler=xbd_sampler,  # xBD train: WeightedRandomSampler
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        worker_init_fn=worker_init
    )
    
    xbd_val = DataLoader(
        xbd_val_dataset,
        batch_size=batch_size,
        shuffle=False,  # Val loaders: sequential
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
        worker_init_fn=worker_init
    )
    
    # CRITICAL: Verify DeepGlobe validation DataLoader is not empty
    print("\n[DataLoader Verification]")
    print(f"  DeepGlobe train DataLoader: {len(dg_train)} batches")
    print(f"  DeepGlobe val DataLoader: {len(dg_val)} batches")
    print(f"  xBD train DataLoader: {len(xbd_train)} batches")
    print(f"  xBD val DataLoader: {len(xbd_val)} batches")
    
    # Hard-fail if DeepGlobe validation DataLoader yields zero batches
    if len(dg_val) == 0:
        raise ValueError(
            f"DeepGlobe validation DataLoader yields ZERO batches! "
            f"This will cause validation loop to never execute and mIoU=0.0. "
            f"Dataset length: {len(dg_val_dataset)}, Batch size: {batch_size}, "
            f"Expected batches: {len(dg_val_dataset) // batch_size + (1 if len(dg_val_dataset) % batch_size > 0 else 0)}"
        )
    
    # Verify dataset length matches DataLoader length expectation
    expected_batches = len(dg_val_dataset) // batch_size + (1 if len(dg_val_dataset) % batch_size > 0 else 0)
    if len(dg_val) != expected_batches:
        print(f"  [WARN] DeepGlobe val DataLoader batch count mismatch: "
              f"expected {expected_batches}, got {len(dg_val)}")
    
    print("  [OK] All DataLoaders verified\n")
    
    return dg_train, dg_val, xbd_train, xbd_val


def create_alternating_iterators(
    dg_train: DataLoader,
    xbd_train: DataLoader
):
    """Create safe alternating iterators that handle exhaustion.
    
    Args:
        dg_train: DeepGlobe training DataLoader
        xbd_train: xBD training DataLoader
    
    Yields:
        Tuple of (task, batch) where task is 'deepglobe' or 'xbd'
    """
    dg_iter = iter(dg_train)
    xbd_iter = iter(xbd_train)
    
    step = 0
    while True:
        if step % 2 == 0:
            # Even step: DeepGlobe
            try:
                batch = next(dg_iter)
                yield ('deepglobe', batch)
            except StopIteration:
                dg_iter = iter(dg_train)  # Cycle iterator
                batch = next(dg_iter)
                yield ('deepglobe', batch)
        else:
            # Odd step: xBD
            try:
                batch = next(xbd_iter)
                yield ('xbd', batch)
            except StopIteration:
                xbd_iter = iter(xbd_train)  # Cycle iterator
                batch = next(xbd_iter)
                yield ('xbd', batch)
        
        step += 1
