#!/usr/bin/env python
"""Create train/val/test splits (70/15/15) for DeepGlobe dataset from labeled training set.

This script:
1. Reads the current labeled tile registry (from processed train set)
2. Splits by image_id into 70/15/15 using seed=42
3. Creates deepglobe_v2/{train,valid,test}/images and deepglobe_v2/{train,valid,test}/masks folders
4. Copies tiles into the new structure
5. Writes new metadata CSV used by the dataloader
6. Verifies no image_id overlap across splits and path existence
"""

import pandas as pd
import numpy as np
from pathlib import Path
import shutil
import sys
import random
from typing import Tuple, Set

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def load_labeled_train_tiles(metadata_path: str) -> pd.DataFrame:
    """Load DeepGlobe tiles from the labeled training set only.
    
    Args:
        metadata_path: Path to deepglobe_master_registry.csv
        
    Returns:
        DataFrame with only DeepGlobe train tiles that have masks
    """
    print(f"Loading metadata from: {metadata_path}")
    df = pd.read_csv(metadata_path)
    
    # Filter for DeepGlobe only
    dg_df = df[df['dataset_origin'] == 'DeepGlobe'].copy()
    print(f"Total DeepGlobe rows: {len(dg_df)}")
    
    # Extract image_id from filename if column doesn't exist
    if 'image_id' not in dg_df.columns:
        print("  image_id column not found, extracting from filename...")
        def extract_image_id(file_path):
            """Extract image_id from filename prefix before _sat_patch_"""
            filename = Path(file_path).name
            # Pattern: {image_id}_sat_patch_{coords}.png
            if '_sat_patch_' in filename:
                image_id = filename.split('_sat_patch_')[0]
                return image_id
            return None
        
        dg_df['image_id'] = dg_df['file_path'].apply(extract_image_id)
        missing_ids = dg_df['image_id'].isna()
        if missing_ids.any():
            print(f"  WARNING: {missing_ids.sum()} rows could not extract image_id, removing them")
            dg_df = dg_df[~missing_ids].copy()
        print(f"  Extracted image_id for {len(dg_df)} rows")
    
    # Filter for train split only (the only one with masks)
    train_df = dg_df[dg_df['split'] == 'train'].copy()
    print(f"DeepGlobe train rows: {len(train_df)}")
    
    # Verify all have non-empty mask_path
    empty_masks = train_df['mask_path'].isna() | (train_df['mask_path'] == '')
    if empty_masks.any():
        print(f"  WARNING: {empty_masks.sum()} rows have empty mask_path, removing them")
        train_df = train_df[~empty_masks].copy()
    
    # Verify paths exist
    print("Verifying file paths exist...")
    missing_files = []
    for idx, row in train_df.iterrows():
        if not Path(row['file_path']).exists():
            missing_files.append(row['file_path'])
        if not Path(row['mask_path']).exists():
            missing_files.append(row['mask_path'])
    
    if missing_files:
        print(f"  WARNING: {len(missing_files)} files missing (showing first 5):")
        for f in missing_files[:5]:
            print(f"    {f}")
        # Remove rows with missing files
        train_df = train_df[
            train_df['file_path'].apply(lambda p: Path(p).exists()) &
            train_df['mask_path'].apply(lambda p: Path(p).exists())
        ].copy()
        print(f"  Remaining rows after filtering: {len(train_df)}")
    
    return train_df


def split_by_image_id(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
) -> Tuple[Set, Set, Set]:
    """Split image_ids into train/val/test sets.
    
    Args:
        df: DataFrame with 'image_id' column
        train_ratio: Ratio for train split (default: 0.70)
        val_ratio: Ratio for val split (default: 0.15)
        test_ratio: Ratio for test split (default: 0.15)
        seed: Random seed for reproducibility
        
    Returns:
        Tuple of (train_image_ids, val_image_ids, test_image_ids) sets
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        f"Ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio}"
    
    # Get unique image_ids
    unique_image_ids = sorted(df['image_id'].unique())
    n_images = len(unique_image_ids)
    print(f"\nUnique image_ids: {n_images}")
    
    # Set random seed
    np.random.seed(seed)
    random.seed(seed)
    
    # Shuffle image_ids
    shuffled_ids = np.random.permutation(unique_image_ids)
    
    # Calculate split sizes
    n_train = int(n_images * train_ratio)
    n_val = int(n_images * val_ratio)
    n_test = n_images - n_train - n_val  # Remaining goes to test
    
    # Split image_ids
    train_image_ids = set(shuffled_ids[:n_train])
    val_image_ids = set(shuffled_ids[n_train:n_train + n_val])
    test_image_ids = set(shuffled_ids[n_train + n_val:])
    
    print(f"\nSplit by image_id:")
    print(f"  Train: {len(train_image_ids)} images ({len(train_image_ids)/n_images*100:.1f}%)")
    print(f"  Val:   {len(val_image_ids)} images ({len(val_image_ids)/n_images*100:.1f}%)")
    print(f"  Test:  {len(test_image_ids)} images ({len(test_image_ids)/n_images*100:.1f}%)")
    
    # Verify no overlap
    assert len(train_image_ids & val_image_ids) == 0, "Train and val overlap!"
    assert len(train_image_ids & test_image_ids) == 0, "Train and test overlap!"
    assert len(val_image_ids & test_image_ids) == 0, "Val and test overlap!"
    print("  [OK] No image_id overlap across splits")
    
    return train_image_ids, val_image_ids, test_image_ids


def create_folder_structure(base_dir: Path):
    """Create deepglobe_v2 folder structure.
    
    Args:
        base_dir: Base directory (e.g., data/processed)
    """
    # Use 'valid' for folder name to match split column and path requirements
    splits = ['train', 'valid', 'test']
    for split in splits:
        images_dir = base_dir / 'deepglobe_v2' / split / 'images'
        masks_dir = base_dir / 'deepglobe_v2' / split / 'masks'
        images_dir.mkdir(parents=True, exist_ok=True)
        masks_dir.mkdir(parents=True, exist_ok=True)
        print(f"  Created: {images_dir}")
        print(f"  Created: {masks_dir}")


def copy_files_to_new_structure(
    df: pd.DataFrame,
    image_id_to_split: dict,
    target_base: Path
) -> pd.DataFrame:
    """Copy files to new structure and update paths in DataFrame.
    
    Args:
        df: DataFrame with file_path and mask_path
        image_id_to_split: Dict mapping image_id to split name
        target_base: Base directory for new structure
        
    Returns:
        DataFrame with updated paths
    """
    print(f"\nCopying files to new structure...")
    new_rows = []
    total = len(df)
    
    for idx, row in df.iterrows():
        if idx % 1000 == 0:
            print(f"  Progress: {idx}/{total} ({idx/total*100:.1f}%)")
        
        image_id = row['image_id']
        split = image_id_to_split[image_id]
        
        # Source paths
        source_image = Path(row['file_path'])
        source_mask = Path(row['mask_path'])
        
        # Target paths (flat structure: deepglobe_v2/{split}/images/{filename})
        target_image = target_base / 'deepglobe_v2' / split / 'images' / source_image.name
        target_mask = target_base / 'deepglobe_v2' / split / 'masks' / source_mask.name
        
        # Copy files
        if not target_image.exists():
            shutil.copy2(source_image, target_image)
        if not target_mask.exists():
            shutil.copy2(source_mask, target_mask)
        
        # Create new row with updated paths
        new_row = row.copy()
        new_row['file_path'] = str(target_image)
        new_row['mask_path'] = str(target_mask)
        new_row['split'] = split
        new_rows.append(new_row)
    
    print(f"  Completed: {total}/{total} (100.0%)")
    
    return pd.DataFrame(new_rows)


def generate_new_metadata(
    new_df: pd.DataFrame,
    original_metadata_path: Path,
    output_metadata_path: Path
):
    """Generate new metadata CSV with updated DeepGlobe entries.
    
    Args:
        new_df: DataFrame with new DeepGlobe entries
        original_metadata_path: Path to original deepglobe_master_registry.csv (for reference)
        output_metadata_path: Path to save new metadata CSV (deepglobe_v2_registry.csv)
    """
    print(f"\nGenerating new metadata CSV...")
    
    # Load original metadata to get xBD entries
    original_df = pd.read_csv(original_metadata_path)
    
    # Remove old DeepGlobe entries (we're creating a new registry for v2)
    original_df = original_df[original_df['dataset_origin'] != 'DeepGlobe'].copy()
    
    # Add new DeepGlobe entries
    combined_df = pd.concat([original_df, new_df], ignore_index=True)
    
    # Save to new file (don't overwrite deepglobe_master_registry.csv)
    output_metadata_path.parent.mkdir(parents=True, exist_ok=True)
    combined_df.to_csv(output_metadata_path, index=False)
    print(f"  Saved to: {output_metadata_path}")
    print(f"  Total rows: {len(combined_df)}")
    print(f"  DeepGlobe rows: {len(new_df)}")
    print(f"  xBD rows: {len(original_df)}")
    print(f"\n  NOTE: Original deepglobe_master_registry.csv was NOT modified.")
    print(f"  Update BASE_CONFIG['deepglobe_metadata'] to point to: {output_metadata_path.name}")


def verify_splits(
    new_df: pd.DataFrame,
    train_image_ids: Set,
    val_image_ids: Set,
    test_image_ids: Set,
    num_samples: int = 20
):
    """Verify splits are correct.
    
    Args:
        new_df: DataFrame with new entries
        train_image_ids: Set of train image_ids
        val_image_ids: Set of val image_ids
        test_image_ids: Set of test image_ids
        num_samples: Number of random samples to verify
    """
    print(f"\n{'='*70}")
    print("Verification")
    print(f"{'='*70}")
    
    # Count tiles per split
    split_counts = new_df['split'].value_counts()
    print(f"\nTile counts per split:")
    for split in ['train', 'valid', 'test']:
        count = split_counts.get(split, 0)
        print(f"  {split}: {count} tiles")
    
    # Count image_ids per split
    print(f"\nImage_id counts per split:")
    for split, image_ids in [('train', train_image_ids), ('valid', val_image_ids), ('test', test_image_ids)]:
        split_df = new_df[new_df['split'] == split]
        unique_ids = split_df['image_id'].nunique()
        print(f"  {split}: {unique_ids} unique image_ids")
        assert unique_ids == len(image_ids), f"Mismatch in {split} image_id count!"
    
    # Verify no image_id overlap
    train_ids_in_df = set(new_df[new_df['split'] == 'train']['image_id'].unique())
    val_ids_in_df = set(new_df[new_df['split'] == 'valid']['image_id'].unique())
    test_ids_in_df = set(new_df[new_df['split'] == 'test']['image_id'].unique())
    
    overlap_train_val = train_ids_in_df & val_ids_in_df
    overlap_train_test = train_ids_in_df & test_ids_in_df
    overlap_val_test = val_ids_in_df & test_ids_in_df
    
    assert len(overlap_train_val) == 0, f"Train/val overlap: {overlap_train_val}"
    assert len(overlap_train_test) == 0, f"Train/test overlap: {overlap_train_test}"
    assert len(overlap_val_test) == 0, f"Val/test overlap: {overlap_val_test}"
    print(f"\n  [OK] No image_id overlap across splits")
    
    # Verify path structure
    print(f"\nVerifying path structure...")
    for split in ['train', 'valid', 'test']:
        split_df = new_df[new_df['split'] == split]
        if len(split_df) == 0:
            continue
        
        # Check that both file_path and mask_path contain the correct split
        for idx, row in split_df.head(10).iterrows():  # Check first 10 rows
            file_path_str = str(row['file_path'])
            mask_path_str = str(row['mask_path'])
            
            # Verify file_path
            assert f'/deepglobe_v2/{split}/' in file_path_str or f'\\deepglobe_v2\\{split}\\' in file_path_str, \
                f"file_path {file_path_str} does not contain /deepglobe_v2/{split}/"
            
            # Verify mask_path
            assert f'/deepglobe_v2/{split}/' in mask_path_str or f'\\deepglobe_v2\\{split}\\' in mask_path_str, \
                f"mask_path {mask_path_str} does not contain /deepglobe_v2/{split}/"
    
    print(f"  [OK] Path structure correct")
    
    # Verify file existence (random sample)
    print(f"\nVerifying file existence (random sample of {num_samples})...")
    sample_indices = random.sample(range(len(new_df)), min(num_samples, len(new_df)))
    missing_files = []
    
    for idx in sample_indices:
        row = new_df.iloc[idx]
        if not Path(row['file_path']).exists():
            missing_files.append(row['file_path'])
        if not Path(row['mask_path']).exists():
            missing_files.append(row['mask_path'])
    
    if missing_files:
        print(f"  ERROR: {len(missing_files)} files missing:")
        for f in missing_files[:5]:
            print(f"    {f}")
        raise FileNotFoundError(f"Found {len(missing_files)} missing files!")
    else:
        print(f"  [OK] All sampled files exist")
    
    # Verify no empty mask_paths
    empty_masks = new_df['mask_path'].isna() | (new_df['mask_path'] == '')
    assert empty_masks.sum() == 0, f"Found {empty_masks.sum()} rows with empty mask_path!"
    print(f"  [OK] No empty mask_paths")
    
    print(f"\n{'='*70}")
    print("[OK] All verifications passed!")
    print(f"{'='*70}")


def main():
    """Main function to create DeepGlobe splits."""
    print("=" * 70)
    print("Creating DeepGlobe Train/Val/Test Splits (70/15/15)")
    print("=" * 70)
    
    # Paths
    project_root = Path(__file__).resolve().parent.parent
    metadata_path = project_root / "data" / "metadata" / "deepglobe_master_registry.csv"
    processed_base = project_root / "data" / "processed"
    output_metadata_path = project_root / "data" / "metadata" / "deepglobe_v2_registry.csv"
    
    # Step 1: Load labeled train tiles
    print("\n[Step 1] Loading labeled train tiles...")
    train_df = load_labeled_train_tiles(str(metadata_path))
    
    # Step 2: Split by image_id
    print("\n[Step 2] Splitting by image_id (70/15/15)...")
    train_image_ids, val_image_ids, test_image_ids = split_by_image_id(
        train_df,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42
    )
    
    # Create mapping from image_id to split
    # Use 'valid' (not 'val') to match pipeline expectations
    image_id_to_split = {}
    for img_id in train_image_ids:
        image_id_to_split[img_id] = 'train'
    for img_id in val_image_ids:
        image_id_to_split[img_id] = 'valid'  # Use 'valid' to match pipeline
    for img_id in test_image_ids:
        image_id_to_split[img_id] = 'test'
    
    # Step 3: Create folder structure
    print("\n[Step 3] Creating folder structure...")
    create_folder_structure(processed_base)
    
    # Step 4: Copy files to new structure
    print("\n[Step 4] Copying files to new structure...")
    new_df = copy_files_to_new_structure(
        train_df,
        image_id_to_split,
        processed_base
    )
    
    # Step 5: Generate new metadata
    print("\n[Step 5] Generating new metadata CSV...")
    generate_new_metadata(
        new_df,
        metadata_path,
        output_metadata_path
    )
    
    # Step 6: Verify splits
    print("\n[Step 6] Verifying splits...")
    verify_splits(
        new_df,
        train_image_ids,
        val_image_ids,
        test_image_ids,
        num_samples=20
    )
    
    # Summary
    print(f"\n{'='*70}")
    print("Summary")
    print(f"{'='*70}")
    print(f"Train: {len(train_image_ids)} images, {len(new_df[new_df['split'] == 'train'])} tiles")
    print(f"Valid: {len(val_image_ids)} images, {len(new_df[new_df['split'] == 'valid'])} tiles")
    print(f"Test:  {len(test_image_ids)} images, {len(new_df[new_df['split'] == 'test'])} tiles")
    print(f"\nNew structure: {processed_base / 'deepglobe_v2'}")
    print(f"New metadata: {output_metadata_path}")
    print(f"\n{'='*70}")
    print("[OK] DeepGlobe splits created successfully!")
    print(f"{'='*70}")
    print(f"\nIMPORTANT: Update BASE_CONFIG['deepglobe_metadata'] to:")
    print(f"  'data/metadata/deepglobe_v2_registry.csv'")
    print(f"\nThen you can run: python pilot_train.py")


if __name__ == "__main__":
    main()
