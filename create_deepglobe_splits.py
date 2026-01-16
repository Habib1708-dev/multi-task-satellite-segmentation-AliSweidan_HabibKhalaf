#!/usr/bin/env python
"""Create train/valid splits for DeepGlobe dataset.

This script splits DeepGlobe data at the image level (not patch level) to avoid
data leakage. It assigns ~20% of unique image_ids to validation.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))


def create_deepglobe_splits(
    metadata_path: str = "data/metadata/master_registry.csv",
    val_ratio: float = 0.2,
    seed: int = 42
):
    """Create train/valid splits for DeepGlobe dataset.
    
    Args:
        metadata_path: Path to master_registry.csv
        val_ratio: Ratio of images to assign to validation (default: 0.2 = 20%)
        seed: Random seed for reproducibility
    """
    print("=" * 70)
    print("Creating DeepGlobe Train/Valid Splits")
    print("=" * 70)
    
    # Load metadata
    print(f"\nLoading metadata from: {metadata_path}")
    df = pd.read_csv(metadata_path)
    print(f"Total rows: {len(df)}")
    
    # Filter for DeepGlobe only
    dg_df = df[df['dataset_origin'] == 'DeepGlobe'].copy()
    print(f"DeepGlobe rows: {len(dg_df)}")
    
    # Get unique image_ids
    unique_image_ids = dg_df['image_id'].unique()
    print(f"Unique image_ids: {len(unique_image_ids)}")
    
    # Set random seed
    np.random.seed(seed)
    
    # Shuffle image_ids
    shuffled_ids = np.random.permutation(unique_image_ids)
    
    # Split image_ids into train/valid
    n_val = int(len(shuffled_ids) * val_ratio)
    val_image_ids = set(shuffled_ids[:n_val])
    train_image_ids = set(shuffled_ids[n_val:])
    
    print(f"\nSplit statistics:")
    print(f"  Train images: {len(train_image_ids)} ({len(train_image_ids)/len(unique_image_ids)*100:.1f}%)")
    print(f"  Valid images: {len(val_image_ids)} ({len(val_image_ids)/len(unique_image_ids)*100:.1f}%)")
    
    # Update split column for DeepGlobe rows
    print(f"\nUpdating split column...")
    dg_df.loc[dg_df['image_id'].isin(train_image_ids), 'split'] = 'train'
    dg_df.loc[dg_df['image_id'].isin(val_image_ids), 'split'] = 'valid'
    
    # Count patches per split
    train_patches = (dg_df['split'] == 'train').sum()
    valid_patches = (dg_df['split'] == 'valid').sum()
    
    print(f"  Train patches: {train_patches}")
    print(f"  Valid patches: {valid_patches}")
    
    # Update original dataframe
    df.loc[df['dataset_origin'] == 'DeepGlobe', 'split'] = dg_df['split']
    
    # Verify split
    print(f"\nVerification:")
    split_counts = df[df['dataset_origin'] == 'DeepGlobe']['split'].value_counts()
    print(split_counts)
    
    # Backup original file
    backup_path = metadata_path.replace('.csv', '_backup.csv')
    print(f"\nCreating backup: {backup_path}")
    pd.read_csv(metadata_path).to_csv(backup_path, index=False)
    
    # Save updated metadata
    print(f"Saving updated metadata: {metadata_path}")
    df.to_csv(metadata_path, index=False)
    
    print("\n" + "=" * 70)
    print("[OK] DeepGlobe splits created successfully!")
    print("=" * 70)
    print(f"\nBackup saved to: {backup_path}")
    print(f"Updated metadata: {metadata_path}")
    print(f"\nYou can now run: py pilot_train.py")


if __name__ == "__main__":
    create_deepglobe_splits()
