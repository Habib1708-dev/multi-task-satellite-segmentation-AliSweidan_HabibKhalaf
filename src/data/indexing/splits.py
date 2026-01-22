"""
Dataset indexing and split logic (metadata-driven).

This module provides functions to retrieve dataset splits based on metadata CSVs.
All split logic is driven by the metadata files, not folder scanning.

DeepGlobe splits: Uses the 'split' column as-is (train, valid, test)
  - Note: DeepGlobe uses 'valid' (not 'val') for validation split
xBD splits: train = tier3, validation = hold (tier1 is excluded from training)
  - Note: xBD uses 'val' (not 'valid') for validation split
"""

import sys
import pandas as pd
from pathlib import Path
from typing import Optional
import random

# Add project root to path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))


def normalize_path(path_str: str, project_root: Path = None) -> Path:
    """
    Normalize file paths from CSV metadata.
    
    Converts absolute paths from old locations to relative paths based on current project root.
    Handles paths like:
    - Absolute: C:/Users/Habib/ML&AI/multi-task-satellite-segmentation/data/processed/...
    - Relative: data/processed/...
    
    Args:
        path_str: Path string from CSV (can be absolute or relative)
        project_root: Project root directory. If None, uses current project_root.
        
    Returns:
        Path object (relative to project_root if absolute, or as-is if already relative)
    """
    if project_root is None:
        project_root = Path(__file__).parent.parent.parent.parent
    
    path = Path(path_str)
    
    # If path is absolute, try to extract relative part
    if path.is_absolute():
        # Try to find "data" in the path and extract everything from there
        path_parts = path.parts
        try:
            # Find index of "data" in path parts
            data_idx = path_parts.index('data')
            # Reconstruct relative path from "data" onwards
            relative_parts = path_parts[data_idx:]
            normalized = project_root / Path(*relative_parts)
            return normalized
        except ValueError:
            # "data" not found in path, try to match common patterns
            # Look for patterns like: .../multi-task-satellite-segmentation/data/...
            path_str_lower = str(path).lower().replace('\\', '/')
            if '/data/' in path_str_lower:
                # Extract everything after /data/
                data_part = path_str_lower.split('/data/')[1]
                normalized = project_root / 'data' / data_part
                return normalized
            # If we can't normalize, return as-is (will fail later if path doesn't exist)
            return path
    else:
        # Already relative, make it relative to project root
        return project_root / path


def normalize_dataframe_paths(df: pd.DataFrame, project_root: Path = None) -> pd.DataFrame:
    """
    Normalize all file paths in a metadata DataFrame.
    
    Args:
        df: DataFrame with 'file_path' and 'mask_path' columns
        project_root: Project root directory. If None, uses current project_root.
        
    Returns:
        DataFrame with normalized paths
    """
    if project_root is None:
        project_root = Path(__file__).parent.parent.parent.parent
    
    df = df.copy()
    
    # Normalize file_path column
    if 'file_path' in df.columns:
        df['file_path'] = df['file_path'].apply(
            lambda x: str(normalize_path(x, project_root))
        )
    
    # Normalize mask_path column
    if 'mask_path' in df.columns:
        df['mask_path'] = df['mask_path'].apply(
            lambda x: str(normalize_path(x, project_root))
        )
    
    return df


def load_deepglobe_metadata(metadata_path: Optional[str] = None) -> pd.DataFrame:
    """
    Load DeepGlobe metadata CSV.
    
    Args:
        metadata_path: Optional path to master_registry.csv. If None, uses config default.
        
    Returns:
        DataFrame with DeepGlobe metadata
    """
    if metadata_path is None:
        from configs.base_config import BASE_CONFIG
        metadata_path = BASE_CONFIG['deepglobe_metadata']
    
    metadata_path = Path(metadata_path)
    if not metadata_path.exists():
        raise FileNotFoundError(f"DeepGlobe metadata not found: {metadata_path}")
    
    df = pd.read_csv(metadata_path)
    
    # Filter for DeepGlobe only
    df = df[df['dataset_origin'] == 'DeepGlobe']
    
    # Normalize paths (convert absolute paths from old locations to relative paths)
    df = normalize_dataframe_paths(df, project_root)
    
    return df


def load_xbd_metadata(metadata_path: Optional[str] = None) -> pd.DataFrame:
    """
    Load xBD metadata CSV.
    
    Args:
        metadata_path: Optional path to xbd_master_registry.csv. If None, uses config default.
        
    Returns:
        DataFrame with xBD metadata
    """
    if metadata_path is None:
        from configs.base_config import BASE_CONFIG
        metadata_path = BASE_CONFIG['xbd_metadata']
    
    metadata_path = Path(metadata_path)
    if not metadata_path.exists():
        raise FileNotFoundError(f"xBD metadata not found: {metadata_path}")
    
    df = pd.read_csv(metadata_path)
    
    # Normalize paths (convert absolute paths from old locations to relative paths)
    df = normalize_dataframe_paths(df, project_root)
    
    return df


def get_deepglobe_split(
    split_name: str,
    metadata_path: Optional[str] = None
) -> pd.DataFrame:
    """
    Get DeepGlobe split based on split column in metadata.
    
    Args:
        split_name: One of 'train', 'valid', 'test'
        metadata_path: Optional path to master_registry.csv
        
    Returns:
        Filtered DataFrame for the specified split
        
    Raises:
        ValueError: If split_name is not valid
        FileNotFoundError: If metadata file doesn't exist
    """
    valid_splits = ['train', 'valid', 'test']
    if split_name not in valid_splits:
        raise ValueError(f"Invalid split_name: {split_name}. Must be one of {valid_splits}")
    
    df = load_deepglobe_metadata(metadata_path)
    
    # Log available splits in metadata
    if 'split' in df.columns:
        available_splits = df['split'].unique().tolist()
        split_counts = df['split'].value_counts().to_dict()
        print(f"  Available splits in metadata: {split_counts}")
    else:
        raise ValueError("Metadata CSV missing 'split' column!")
    
    # Filter by split column
    split_df = df[df['split'] == split_name].copy()
    
    # Verify split file is not empty (especially critical for validation)
    if len(split_df) == 0:
        print(f"  [ERROR] Split '{split_name}' contains ZERO samples!")
        print(f"  Available splits: {available_splits}")
        print(f"  Total samples in metadata: {len(df)}")
        if split_name == 'valid':
            raise ValueError(
                f"DeepGlobe validation split is EMPTY! "
                f"This will cause validation loop to never execute and mIoU=0.0. "
                f"Check your metadata CSV and ensure 'split' column contains 'valid' entries. "
                f"Available splits: {available_splits}"
            )
    
    # Verify path structure matches split (for valid and test splits)
    # This ensures we're using the new labeled splits, not the raw unlabeled ones
    if split_name == 'valid':
        # Check that BOTH file_path and mask_path contain /deepglobe_v2/valid/
        file_ok = split_df['file_path'].str.contains(r'[/\\]deepglobe_v2[/\\]valid[/\\]', regex=True, na=False)
        mask_ok = split_df['mask_path'].str.contains(r'[/\\]deepglobe_v2[/\\]valid[/\\]', regex=True, na=False)
        
        # Invalid rows: those where either file_path OR mask_path doesn't match v2 structure
        invalid_rows = split_df[~(file_ok & mask_ok)]
        
        if len(invalid_rows) > 0:
            print(f"  [WARNING] {len(invalid_rows)} rows in 'valid' split don't use deepglobe_v2/valid/ structure")
            print(f"  First 3 invalid file_paths:")
            for path in invalid_rows['file_path'].head(3):
                print(f"    {path}")
            print(f"  First 3 invalid mask_paths:")
            for path in invalid_rows['mask_path'].head(3):
                print(f"    {path}")
            print(f"  These paths might still be pointing to old DeepGlobe folders.")
    
    if split_name == 'test':
        # Check that BOTH file_path and mask_path contain /deepglobe_v2/test/
        file_ok = split_df['file_path'].str.contains(r'[/\\]deepglobe_v2[/\\]test[/\\]', regex=True, na=False)
        mask_ok = split_df['mask_path'].str.contains(r'[/\\]deepglobe_v2[/\\]test[/\\]', regex=True, na=False)
        
        # Invalid rows: those where either file_path OR mask_path doesn't match v2 structure
        invalid_rows = split_df[~(file_ok & mask_ok)]
        
        if len(invalid_rows) > 0:
            print(f"  [WARNING] {len(invalid_rows)} rows in 'test' split don't use deepglobe_v2/test/ structure")
            print(f"  First 3 invalid file_paths:")
            for path in invalid_rows['file_path'].head(3):
                print(f"    {path}")
            print(f"  First 3 invalid mask_paths:")
            for path in invalid_rows['mask_path'].head(3):
                print(f"    {path}")
            print(f"  These paths might still be pointing to old DeepGlobe folders.")
    
    # Verify no empty mask_paths (all splits must be labeled)
    empty_masks = split_df['mask_path'].isna() | (split_df['mask_path'] == '')
    if empty_masks.any():
        print(f"  [ERROR] {empty_masks.sum()} rows have empty mask_path in '{split_name}' split!")
        print(f"  All splits must have labeled masks. Check your metadata CSV.")
        raise ValueError(
            f"Found {empty_masks.sum()} rows with empty mask_path in '{split_name}' split. "
            f"All splits must be labeled."
        )
    
    print(f"  Split '{split_name}': {len(split_df)} filenames read from metadata")
    
    return split_df


def get_xbd_split(
    split_name: str,
    metadata_path: Optional[str] = None
) -> pd.DataFrame:
    """
    Get xBD split based on tier mapping.
    
    Mapping:
    - 'train' -> tier3
    - 'val' or 'validation' -> hold
    - 'test' -> test
    
    Note: xBD uses 'val' (not 'valid') to distinguish from DeepGlobe's 'valid'.
    
    Args:
        split_name: One of 'train', 'val', 'validation', 'test'
        metadata_path: Optional path to xbd_master_registry.csv
        
    Returns:
        Filtered DataFrame for the specified split
        
    Raises:
        ValueError: If split_name is not valid
    """
    # Normalize split name
    if split_name == 'validation':
        split_name = 'val'
    
    # Map split names to tiers
    split_to_tier = {
        'train': 'tier3',
        'val': 'hold',
        'test': 'test'
    }
    
    if split_name not in split_to_tier:
        raise ValueError(f"Invalid split_name: {split_name}. Must be one of {list(split_to_tier.keys())}")
    
    target_tier = split_to_tier[split_name]
    
    df = load_xbd_metadata(metadata_path)
    
    # Filter by tier
    split_df = df[df['tier'] == target_tier].copy()
    
    return split_df


def verify_file_paths(
    df: pd.DataFrame,
    num_samples: int = 10,
    dataset_name: str = "dataset"
) -> None:
    """
    Verify that file paths exist for a random sample of rows.
    
    Args:
        df: DataFrame with 'file_path' and 'mask_path' columns
        num_samples: Number of random samples to check
        dataset_name: Name of dataset for error messages
        
    Raises:
        FileNotFoundError: If any file path doesn't exist
    """
    if len(df) == 0:
        print(f"  Warning: {dataset_name} DataFrame is empty, skipping file verification")
        return
    
    # Sample random rows
    num_samples = min(num_samples, len(df))
    sample_indices = random.sample(range(len(df)), num_samples)
    sample_df = df.iloc[sample_indices]
    
    missing_files = []
    
    for idx, row in sample_df.iterrows():
        file_path = Path(row['file_path'])
        mask_path = Path(row['mask_path'])
        
        if not file_path.exists():
            missing_files.append(f"Image: {file_path}")
        if not mask_path.exists():
            missing_files.append(f"Mask: {mask_path}")
    
    if missing_files:
        error_msg = f"File verification failed for {dataset_name}:\n" + "\n".join(missing_files[:5])
        if len(missing_files) > 5:
            error_msg += f"\n... and {len(missing_files) - 5} more files"
        raise FileNotFoundError(error_msg)
    
    print(f"  [OK] Verified {num_samples} random file paths exist")


def print_split_summary(
    df: pd.DataFrame,
    dataset_name: str,
    split_name: str
) -> None:
    """
    Print summary statistics for a split.
    
    Args:
        df: DataFrame for the split
        dataset_name: Name of the dataset (e.g., 'DeepGlobe', 'xBD')
        split_name: Name of the split (e.g., 'train', 'val')
    """
    print(f"\n[{dataset_name} - {split_name}]")
    print(f"  Number of samples: {len(df)}")
    
    if len(df) > 0:
        # Show unique values for key columns
        if 'tier' in df.columns:
            print(f"  Tiers: {df['tier'].unique().tolist()}")
        if 'split' in df.columns:
            print(f"  Splits: {df['split'].unique().tolist()}")


def check_xbd_overlap(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame
) -> None:
    """
    Assert no overlap between xBD train and validation splits.
    
    Args:
        train_df: Training split DataFrame
        val_df: Validation split DataFrame
        
    Raises:
        AssertionError: If there is overlap between train and val
    """
    # Check for overlapping file paths
    train_paths = set(train_df['file_path'].values)
    val_paths = set(val_df['file_path'].values)
    
    overlap = train_paths.intersection(val_paths)
    
    if len(overlap) > 0:
        raise AssertionError(
            f"Found {len(overlap)} overlapping files between xBD train and val splits. "
            f"First few: {list(overlap)[:5]}"
        )
    
    print("  [OK] No overlap between train and validation splits")


def get_all_splits_summary(
    deepglobe_metadata_path: Optional[str] = None,
    xbd_metadata_path: Optional[str] = None
) -> None:
    """
    Print summary of all splits with sanity checks.
    
    This function:
    1. Loads all splits
    2. Prints sample counts
    3. Verifies file paths for random samples
    4. Checks for overlaps (xBD train/val)
    
    Args:
        deepglobe_metadata_path: Optional path to DeepGlobe metadata
        xbd_metadata_path: Optional path to xBD metadata
    """
    print("=" * 70)
    print("Dataset Split Summary")
    print("=" * 70)
    
    # DeepGlobe splits
    print("\n[DeepGlobe]")
    for split_name in ['train', 'valid', 'test']:
        try:
            df = get_deepglobe_split(split_name, deepglobe_metadata_path)
            print_split_summary(df, 'DeepGlobe', split_name)
            if len(df) > 0:
                verify_file_paths(df, num_samples=10, dataset_name=f"DeepGlobe-{split_name}")
        except Exception as e:
            print(f"  Error loading {split_name}: {e}")
    
    # xBD splits
    print("\n[xBD]")
    train_df = None
    val_df = None
    
    try:
        train_df = get_xbd_split('train', xbd_metadata_path)
        print_split_summary(train_df, 'xBD', 'train')
        if len(train_df) > 0:
            verify_file_paths(train_df, num_samples=10, dataset_name="xBD-train")
    except Exception as e:
        print(f"  Error loading train: {e}")
    
    try:
        val_df = get_xbd_split('val', xbd_metadata_path)
        print_split_summary(val_df, 'xBD', 'val')
        if len(val_df) > 0:
            verify_file_paths(val_df, num_samples=10, dataset_name="xBD-val")
    except Exception as e:
        print(f"  Error loading val: {e}")
    
    # Check overlap
    if train_df is not None and val_df is not None and len(train_df) > 0 and len(val_df) > 0:
        print("\n[xBD Overlap Check]")
        check_xbd_overlap(train_df, val_df)
    
    print("\n" + "=" * 70)
    print("[OK] All split checks completed")
    print("=" * 70)


if __name__ == "__main__":
    """Run sanity checks when executed directly."""
    get_all_splits_summary()

