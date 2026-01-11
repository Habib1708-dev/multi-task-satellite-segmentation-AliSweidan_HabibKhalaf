"""DataLoader setup for multi-task training."""

import torch
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Tuple, Optional

from .dataset import DeepGlobeDataset, XBDDataset
from .indexing.splits import get_deepglobe_split, get_xbd_split
from .sampling import create_xbd_weighted_sampler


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
        seed: Random seed for reproducibility
    
    Returns:
        Tuple of (dg_train, dg_val, xbd_train, xbd_val) DataLoaders
    """
    # Set seed for reproducibility
    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        generator = torch.Generator()
        generator.manual_seed(seed)
    else:
        generator = None
    
    # Load DeepGlobe splits
    dg_train_df = get_deepglobe_split('train', deepglobe_metadata_path)
    dg_val_df = get_deepglobe_split('valid', deepglobe_metadata_path)
    
    # Load xBD splits
    xbd_train_df = get_xbd_split('train', xbd_metadata_path)
    xbd_val_df = get_xbd_split('val', xbd_metadata_path)
    
    # Create datasets
    dg_train_dataset = DeepGlobeDataset(dg_train_df, split='train')
    dg_val_dataset = DeepGlobeDataset(dg_val_df, split='valid')
    xbd_train_dataset = XBDDataset(xbd_train_df, split='train')
    xbd_val_dataset = XBDDataset(xbd_val_df, split='val')
    
    # Create xBD weighted sampler for training (tier3 only)
    # The sampler is created from the registry filtered to tier3
    # Since xbd_train_df is also filtered to tier3, indices should align
    # But we need to ensure the sampler uses dataset indices (0 to len(dataset)-1)
    xbd_sampler, valid_registry_indices = create_xbd_weighted_sampler(
        registry_path=xbd_metadata_path,
        train_tiers=['tier3'],
        filter_extreme_bg=False,
        generator=generator,
        num_samples=len(xbd_train_df)  # Use dataset size
    )
    
    # If sampler filtered indices, create a subset dataset
    # Otherwise, the sampler should work with the full dataset
    if len(valid_registry_indices) < len(xbd_train_df):
        # Map registry indices to dataset indices
        # This assumes xbd_train_df is a subset of the registry in the same order
        # In practice, you may need a more sophisticated mapping
        from torch.utils.data import Subset
        xbd_train_dataset = Subset(xbd_train_dataset, valid_registry_indices)
    
    # Create DataLoaders
    dg_train = DataLoader(
        dg_train_dataset,
        batch_size=batch_size,
        shuffle=True,  # DeepGlobe train: shuffle=True
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    dg_val = DataLoader(
        dg_val_dataset,
        batch_size=batch_size,
        shuffle=False,  # Val loaders: sequential
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    xbd_train = DataLoader(
        xbd_train_dataset,
        batch_size=batch_size,
        sampler=xbd_sampler,  # xBD train: WeightedRandomSampler
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    xbd_val = DataLoader(
        xbd_val_dataset,
        batch_size=batch_size,
        shuffle=False,  # Val loaders: sequential
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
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

