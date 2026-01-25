# src/data/dataloaders.py
"""DataLoader setup for multi-task training."""

import random
import functools
import numpy as np
import torch
import pandas as pd
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Tuple, Optional, Dict

from .dataset import DeepGlobeDataset, XBDDataset
from .indexing.splits import get_deepglobe_split, get_xbd_split
from .sampling.sampling import parse_pixel_distribution, get_xbd_bucket
from .sampling.bucket_sampler import BucketBatchSampler
from .sampling.ohem_sampler import OHEMBatchSampler
from .sampling.rare_class_sampler import (
    compute_density_weights,
    blend_probabilities,
    normalize_probs,
    WeightedBatchSampler
)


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


def collate_with_indices(batch):
    """Custom collate function that handles (image, mask, idx) tuples.
    
    Args:
        batch: List of (image, mask, idx) tuples
    
    Returns:
        Tuple of (images, masks, indices)
    """
    images = torch.stack([b[0] for b in batch])
    masks = torch.stack([b[1] for b in batch])
    indices = [b[2] for b in batch]
    return images, masks, indices


def create_dataloaders(
    batch_size: int = 8,
    num_workers: int = 4,
    prefetch_factor: int = 2,
    deepglobe_metadata_path: Optional[Path] = None,
    xbd_metadata_path: Optional[Path] = None,
    seed: Optional[int] = None,
    ohem_config: Optional[Dict] = None,
    rare_sampling_config: Optional[Dict] = None
) -> Tuple[DataLoader, DataLoader, DataLoader, DataLoader]:
    """Create DataLoaders for multi-task training.
    
    Args:
        batch_size: Batch size for all loaders
        num_workers: Number of worker processes
        prefetch_factor: Number of batches each worker prefetches (default: 2)
        deepglobe_metadata_path: Optional path to DeepGlobe metadata CSV
        xbd_metadata_path: Optional path to xBD metadata CSV
        seed: Random seed for reproducibility. If None, no deterministic seeding.
            Note: Even with seed set, multi-worker + Albumentations transforms may still have
            slight variations due to OpenCV internals and GPU operations.
            Expect approximate reproducibility, not bit-identical runs.
        ohem_config: Optional OHEM configuration dict with keys:
            - enabled: bool - Enable OHEM sampling
            - temperature: float - Hardness preference
            - warmup_batches: int - Uniform sampling before OHEM
            - eps: float - Small constant for probabilities
        rare_sampling_config: Optional rare sampling configuration dict with keys:
            - enabled: bool - Enable density-aware rare sampling
            - enable_dg: bool - Apply to DeepGlobe train
            - enable_xbd: bool - Apply to xBD train
            - override_xbd_bucket: bool - Override xBD bucket sampling
            - rare_class_ids_dg: list[int]
            - rare_class_ids_xbd: list[int]
            - density_buckets: list[dict] with name/min_pct/max_pct/weight
            - min_weight, max_weight, normalize_weights
            - blend_weights: dict with rare/ohem/random
            - disable_ohem_during_warmup: bool
    
    Returns:
        Tuple of (dg_train, dg_val, xbd_train, xbd_val) DataLoaders
        Note: If OHEM is enabled, train loaders will have .ohem_sampler attribute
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
        # Use functools.partial instead of lambda for Windows multiprocessing compatibility
        worker_init = functools.partial(worker_init_fn, seed=seed)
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
    xbd_train_df = xbd_train_df.reset_index(drop=True)  # Ensure 0-based indexing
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
    
    # Build bucket indices for xBD train dataset
    print("\n[xBD Bucket Sampling Setup]")
    
    # Confirm tier3-only training
    if 'tier' in xbd_train_df.columns:
        unique_tiers = xbd_train_df['tier'].unique()
        tier_set = set(unique_tiers)
        print(f"  Training tiers: {unique_tiers.tolist()}")
        if tier_set != {"tier3"}:
            print(f"    [WARN] Expected only tier3, but found: {tier_set}")
    else:
        print("    [WARN] 'tier' column not found in xbd_train_df")
    
    empty_idx = []
    building_idx = []
    damage_idx = []
    destroyed_idx = []
    
    # Build bucket indices using xbd_train_df (already reset_index'd above)
    for dataset_idx, (_, row) in enumerate(xbd_train_df.iterrows()):
        try:
            pixel_dist_str = row.get('pixel_distribution', '{}')
            if pd.isna(pixel_dist_str) or pixel_dist_str == '':
                # Default to empty bucket for missing data
                empty_idx.append(dataset_idx)
            else:
                pixel_dist = parse_pixel_distribution(pixel_dist_str)
                if not pixel_dist:
                    # Empty dict means no pixel data - empty bucket
                    empty_idx.append(dataset_idx)
                else:
                    bucket_name, is_destroyed = get_xbd_bucket(pixel_dist)
                    if bucket_name == "empty":
                        empty_idx.append(dataset_idx)
                    elif bucket_name == "building":
                        building_idx.append(dataset_idx)
                    elif bucket_name == "damage":
                        damage_idx.append(dataset_idx)
                        if is_destroyed:
                            destroyed_idx.append(dataset_idx)
                    else:
                        # Fallback: treat as empty
                        empty_idx.append(dataset_idx)
        except Exception as e:
            # Fallback: treat as empty on any error
            print(f"    [WARN] Failed to categorize sample {dataset_idx}: {e}")
            empty_idx.append(dataset_idx)
    
    # Print bucket sizes
    total_tiles = len(empty_idx) + len(building_idx) + len(damage_idx)
    print(f"  Bucket sizes (total={total_tiles}):")
    print(f"    Empty: {len(empty_idx)} ({100*len(empty_idx)/max(1, total_tiles):.1f}%)")
    print(f"    Building: {len(building_idx)} ({100*len(building_idx)/max(1, total_tiles):.1f}%)")
    print(f"    Damage: {len(damage_idx)} ({100*len(damage_idx)/max(1, total_tiles):.1f}%)")
    print(f"    Destroyed: {len(destroyed_idx)} ({100*len(destroyed_idx)/max(1, len(damage_idx)):.1f}% of damage)")
    
    # Calculate steps per epoch
    steps_per_epoch = max(1, len(xbd_train_df) // batch_size)
    
    # Create bucket batch sampler
    xbd_batch_sampler = BucketBatchSampler(
        empty_idx=empty_idx,
        building_idx=building_idx,
        damage_idx=damage_idx,
        destroyed_idx=destroyed_idx if len(destroyed_idx) > 0 else None,
        batch_size=batch_size,
        empty_frac=0.10,
        building_frac=0.60,
        damage_frac=0.30,
        destroyed_boost=0.50,
        steps_per_epoch=steps_per_epoch,
        generator=generator
    )
    
    # Verify bucket sampling ratios (sample first ~100 indices)
    print("\n[xBD Bucket Sampling Verification]")
    
    # Print computed per-batch counts
    print(f"  Per-batch allocation (batch_size={batch_size}):")
    print(f"    Empty: {xbd_batch_sampler.empty_per_batch} "
          f"(target: {xbd_batch_sampler.empty_frac:.1%})")
    print(f"    Building: {xbd_batch_sampler.building_per_batch} "
          f"(target: {xbd_batch_sampler.building_frac:.1%})")
    print(f"    Damage: {xbd_batch_sampler.damage_per_batch} "
          f"(target: {xbd_batch_sampler.damage_frac:.1%})")
    
    # Warn if batch_size is too small to realize empty_frac
    if xbd_batch_sampler.empty_per_batch == 0 and xbd_batch_sampler.empty_frac > 0:
        print(f"    [WARN] empty_per_batch=0 but empty_frac={xbd_batch_sampler.empty_frac:.1%}. "
              f"Batch size {batch_size} is too small to realize empty fraction.")
    
    # Warn if damage_per_batch is very small (destroyed boost may not be visible in small samples)
    if xbd_batch_sampler.damage_per_batch <= 1:
        print(f"    [INFO] damage_per_batch={xbd_batch_sampler.damage_per_batch} is small. "
              f"Destroyed boost (destroyed_boost={xbd_batch_sampler.destroyed_boost:.1%}) uses "
              f"probabilistic sampling per sample, so actual destroyed rate may vary per batch.")
    
    sample_indices = []
    sampler_iter = iter(xbd_batch_sampler)
    for _ in range(min(100, len(xbd_batch_sampler))):
        try:
            batch = next(sampler_iter)
            sample_indices.extend(batch)
        except StopIteration:
            break
    
    if len(sample_indices) > 0:
        # Create sets for fast membership checks
        empty_set = set(empty_idx)
        building_set = set(building_idx)
        damage_set = set(damage_idx)
        destroyed_set = set(destroyed_idx)
        
        # Count bucket distribution in sampled indices
        sampled_empty = sum(1 for idx in sample_indices if idx in empty_set)
        sampled_building = sum(1 for idx in sample_indices if idx in building_set)
        sampled_damage = sum(1 for idx in sample_indices if idx in damage_set)
        sampled_destroyed = sum(1 for idx in sample_indices if idx in destroyed_set)
        
        total_sampled = len(sample_indices)
        print(f"\n  Sampled {total_sampled} indices from first batches:")
        print(f"    Empty: {sampled_empty} ({100*sampled_empty/total_sampled:.1f}%)")
        print(f"    Building: {sampled_building} ({100*sampled_building/total_sampled:.1f}%)")
        print(f"    Damage: {sampled_damage} ({100*sampled_damage/total_sampled:.1f}%)")
        print(f"    Destroyed (within damage): {sampled_destroyed} ({100*sampled_destroyed/max(1, sampled_damage):.1f}% of damage)")
        
        # Explain destroyed rate
        if sampled_damage > 0:
            expected_destroyed_rate = xbd_batch_sampler.destroyed_boost
            actual_destroyed_rate = sampled_destroyed / sampled_damage
            print(f"    [INFO] Destroyed rate: {actual_destroyed_rate:.1%} observed vs "
                  f"{expected_destroyed_rate:.1%} expected (destroyed_boost). "
                  f"With damage_per_batch={xbd_batch_sampler.damage_per_batch}, "
                  f"rate depends on probabilistic sampling per sample.")
    print()
    
    # Check if OHEM is enabled
    use_ohem = ohem_config and ohem_config.get("enabled", False)

    # Check if density-aware rare sampling is enabled
    rare_sampling_config = rare_sampling_config or {}
    rare_sampling_enabled = rare_sampling_config.get("enabled", False)
    rare_enable_dg = rare_sampling_config.get("enable_dg", True)
    rare_enable_xbd = rare_sampling_config.get("enable_xbd", True)
    override_xbd_bucket = rare_sampling_config.get("override_xbd_bucket", True)
    density_buckets = rare_sampling_config.get("density_buckets", [])
    min_weight = rare_sampling_config.get("min_weight", 1.0)
    max_weight = rare_sampling_config.get("max_weight", 6.0)
    normalize_weights = rare_sampling_config.get("normalize_weights", True)
    blend_weights = rare_sampling_config.get("blend_weights", {"rare": 1.0, "ohem": 0.0, "random": 0.0})
    disable_ohem_during_warmup = rare_sampling_config.get("disable_ohem_during_warmup", True)

    # Precompute density-aware weights for DG and xBD
    dg_rare_probs = None
    xbd_rare_probs = None
    if rare_sampling_enabled and density_buckets:
        if rare_enable_dg:
            dg_rare_ids = rare_sampling_config.get("rare_class_ids_dg", [])
            dg_weights, dg_bucket_counts = compute_density_weights(
                dg_train_df["pixel_distribution"].tolist(),
                dg_rare_ids,
                density_buckets,
                min_weight=min_weight,
                max_weight=max_weight,
                normalize=normalize_weights
            )
            if dg_weights.size > 0:
                dg_rare_probs = normalize_probs(dg_weights)
            print("\n[DG Density-Aware Sampling]")
            print(f"  Rare class ids: {dg_rare_ids}")
            print(f"  Bucket counts: {dg_bucket_counts}")
        if rare_enable_xbd:
            xbd_rare_ids = rare_sampling_config.get("rare_class_ids_xbd", [])
            xbd_weights, xbd_bucket_counts = compute_density_weights(
                xbd_train_df["pixel_distribution"].tolist(),
                xbd_rare_ids,
                density_buckets,
                min_weight=min_weight,
                max_weight=max_weight,
                normalize=normalize_weights
            )
            if xbd_weights.size > 0:
                xbd_rare_probs = normalize_probs(xbd_weights)
            print("\n[xBD Density-Aware Sampling]")
            print(f"  Rare class ids: {xbd_rare_ids}")
            print(f"  Bucket counts: {xbd_bucket_counts}")
    
    # Create DataLoaders
    if use_ohem:
        # OHEM-enabled dataloaders
        print("\n[OHEM Setup]")
        print(f"  OHEM enabled for both DeepGlobe and xBD training datasets")
        
        # Calculate steps per epoch for OHEM samplers
        dg_steps = max(1, len(dg_train_dataset) // batch_size)
        xbd_steps = max(1, len(xbd_train_dataset) // batch_size)
        
        # Create OHEM samplers with adaptive probability update frequency
        dg_ohem_sampler = OHEMBatchSampler(
            dataset_size=len(dg_train_dataset),
            batch_size=batch_size,
            steps_per_epoch=dg_steps,
            temperature=ohem_config.get("temperature", 1.0),
            warmup_batches=ohem_config.get("warmup_batches", 100),
            eps=ohem_config.get("eps", 0.1),
            prob_update_frequency=ohem_config.get("prob_update_frequency", None),  # None = adaptive
            seed=seed,
            external_probs=dg_rare_probs if rare_sampling_enabled and rare_enable_dg else None,
            blend_weights=blend_weights if rare_sampling_enabled and rare_enable_dg else None,
            disable_ohem_during_warmup=disable_ohem_during_warmup
        )
        
        xbd_ohem_sampler = OHEMBatchSampler(
            dataset_size=len(xbd_train_dataset),
            batch_size=batch_size,
            steps_per_epoch=xbd_steps,
            temperature=ohem_config.get("temperature", 1.0),
            warmup_batches=ohem_config.get("warmup_batches", 100),
            eps=ohem_config.get("eps", 0.1),
            prob_update_frequency=ohem_config.get("prob_update_frequency", None),  # None = adaptive
            seed=seed,
            external_probs=xbd_rare_probs if rare_sampling_enabled and rare_enable_xbd else None,
            blend_weights=blend_weights if rare_sampling_enabled and rare_enable_xbd else None,
            disable_ohem_during_warmup=disable_ohem_during_warmup
        )
        
        print(f"  DeepGlobe OHEM: {dg_steps} steps/epoch, warmup={ohem_config.get('warmup_batches', 100)} batches")
        print(f"    Probability update frequency: every {dg_ohem_sampler.prob_update_frequency} batches")
        print(f"  xBD OHEM: {xbd_steps} steps/epoch, warmup={ohem_config.get('warmup_batches', 100)} batches")
        print(f"    Probability update frequency: every {xbd_ohem_sampler.prob_update_frequency} batches")
        
        # Create dataloaders with OHEM batch samplers
        dg_train = DataLoader(
            dg_train_dataset,
            batch_sampler=dg_ohem_sampler,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor if num_workers > 0 else None,
            pin_memory=True if torch.cuda.is_available() else False,
            collate_fn=collate_with_indices,  # Custom collate to handle indices
            worker_init_fn=worker_init
        )
        
        # Store samplers for loss feedback
        dg_train.ohem_sampler = dg_ohem_sampler
    else:
        # Standard dataloader
        if rare_sampling_enabled and rare_enable_dg and dg_rare_probs is not None:
            dg_steps = max(1, len(dg_train_dataset) // batch_size)
            dg_blended_probs = blend_probabilities(
                dg_rare_probs,
                {"rare": blend_weights.get("rare", 1.0), "random": blend_weights.get("random", 0.0)},
                dataset_size=len(dg_train_dataset)
            )
            dg_batch_sampler = WeightedBatchSampler(
                dataset_size=len(dg_train_dataset),
                batch_size=batch_size,
                steps_per_epoch=dg_steps,
                probs=dg_blended_probs,
                seed=seed
            )
            dg_train = DataLoader(
                dg_train_dataset,
                batch_sampler=dg_batch_sampler,
                num_workers=num_workers,
                prefetch_factor=prefetch_factor if num_workers > 0 else None,
                pin_memory=True if torch.cuda.is_available() else False,
                collate_fn=collate_with_indices,
                worker_init_fn=worker_init
            )
            print("  [DG] Using density-aware batch sampler (rare + random blend)")
        else:
            dg_train = DataLoader(
                dg_train_dataset,
                batch_size=batch_size,
                shuffle=True,  # DeepGlobe train: shuffle=True
                num_workers=num_workers,
                prefetch_factor=prefetch_factor if num_workers > 0 else None,
                pin_memory=True if torch.cuda.is_available() else False,
                generator=generator,  # For deterministic shuffling
                collate_fn=collate_with_indices,  # Custom collate to handle indices
                worker_init_fn=worker_init
            )
    
    dg_val = DataLoader(
        dg_val_dataset,
        batch_size=batch_size,
        shuffle=False,  # Val loaders: sequential
        num_workers=num_workers,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        pin_memory=True if torch.cuda.is_available() else False,
        collate_fn=collate_with_indices,  # Custom collate to handle indices
        worker_init_fn=worker_init
    )
    
    if use_ohem:
        # xBD train with OHEM (note: OHEM overrides bucket sampling)
        xbd_train = DataLoader(
            xbd_train_dataset,
            batch_sampler=xbd_ohem_sampler,  # xBD train: OHEM sampler
            num_workers=num_workers,
            prefetch_factor=prefetch_factor if num_workers > 0 else None,
            pin_memory=True if torch.cuda.is_available() else False,
            collate_fn=collate_with_indices,  # Custom collate to handle indices
            worker_init_fn=worker_init
        )
        
        # Store sampler for loss feedback
        xbd_train.ohem_sampler = xbd_ohem_sampler
        print(f"  [INFO] OHEM overrides bucket sampling for xBD train")
    else:
        if rare_sampling_enabled and rare_enable_xbd and xbd_rare_probs is not None and override_xbd_bucket:
            xbd_steps = max(1, len(xbd_train_dataset) // batch_size)
            xbd_blended_probs = blend_probabilities(
                xbd_rare_probs,
                {"rare": blend_weights.get("rare", 1.0), "random": blend_weights.get("random", 0.0)},
                dataset_size=len(xbd_train_dataset)
            )
            xbd_batch_sampler = WeightedBatchSampler(
                dataset_size=len(xbd_train_dataset),
                batch_size=batch_size,
                steps_per_epoch=xbd_steps,
                probs=xbd_blended_probs,
                seed=seed
            )
            xbd_train = DataLoader(
                xbd_train_dataset,
                batch_sampler=xbd_batch_sampler,
                num_workers=num_workers,
                prefetch_factor=prefetch_factor if num_workers > 0 else None,
                pin_memory=True if torch.cuda.is_available() else False,
                collate_fn=collate_with_indices,
                worker_init_fn=worker_init
            )
            print("  [xBD] Using density-aware batch sampler (rare + random blend)")
        else:
            # xBD train with bucket sampling (original behavior)
            xbd_train = DataLoader(
                xbd_train_dataset,
                batch_sampler=xbd_batch_sampler,  # xBD train: BucketBatchSampler
                num_workers=num_workers,
                prefetch_factor=prefetch_factor if num_workers > 0 else None,
                pin_memory=True if torch.cuda.is_available() else False,
                collate_fn=collate_with_indices,  # Custom collate to handle indices
                worker_init_fn=worker_init
            )
    
    xbd_val = DataLoader(
        xbd_val_dataset,
        batch_size=batch_size,
        shuffle=False,  # Val loaders: sequential
        num_workers=num_workers,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        pin_memory=True if torch.cuda.is_available() else False,
        collate_fn=collate_with_indices,  # Custom collate to handle indices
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
