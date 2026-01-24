"""
Main script to process the full xBD dataset with multiprocessing.

This script processes all xBD pre/post disaster image pairs across all tiers and generates:
- Standardized 512x512 patches in data/processed/xbd/
- Metadata CSV files in data/metadata/
"""

import os
import sys
from pathlib import Path
from typing import List, Tuple, Dict
import multiprocessing as mp
from functools import partial
import pandas as pd
import numpy as np
import cv2
import json

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    # Fallback: simple progress indicator
    def tqdm(iterable, **kwargs):
        return iterable

# Add project root to path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from src.data.preprocessing.preprocess_xbd import (
    process_xbd_image_pair,
    find_xbd_image_pairs,
    XBD_CLASS_NAMES
)


def find_all_xbd_image_pairs(data_dir: Path, tier: str) -> List[Tuple[str, str, str]]:
    """
    Find all pre/post disaster image pairs in a given tier directory.
    
    Args:
        data_dir: Path to the xBD dataset root (data/raw/xBD Dataset/xbd)
        tier: Tier name ('tier1', 'tier3', 'hold', 'test')
        
    Returns:
        List of tuples: [(pre_image_path, post_image_path, post_json_path), ...]
    """
    return find_xbd_image_pairs(data_dir, tier=tier)


def get_disaster_info(json_path: str) -> Dict[str, str]:
    """
    Extract disaster information from JSON metadata.
    
    Args:
        json_path: Path to JSON annotation file
        
    Returns:
        Dictionary with disaster_type, disaster name, etc.
    """
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        metadata = data.get('metadata', {})
        return {
            'disaster_type': metadata.get('disaster_type', 'unknown'),
            'disaster': metadata.get('disaster', 'unknown'),
            'sensor': metadata.get('sensor', 'unknown')
        }
    except Exception:
        return {
            'disaster_type': 'unknown',
            'disaster': 'unknown',
            'sensor': 'unknown'
        }


def process_single_image_pair(
    pre_image_path: str,
    post_image_path: str,
    post_json_path: str,
    output_base: Path,
    tier: str,
    patch_size: int = 512,
    stride: int = 484,
    image_mode: str = "concatenate"
) -> Dict:
    """
    Process a single pre/post disaster image pair and return metadata.
    
    This function is designed to be called by multiprocessing workers.
    
    Args:
        pre_image_path: Path to Pre-disaster RGB image
        post_image_path: Path to Post-disaster RGB image
        post_json_path: Path to Post-disaster JSON annotations
        output_base: Base output directory (data/processed/)
        tier: Tier name ('tier1', 'tier3', 'hold', 'test')
        patch_size: Size of each patch (default: 512)
        stride: Stride for sliding window (default: 484)
        image_mode: "concatenate" for 6-channel or "siamese" for separate streams
        
    Returns:
        Dictionary with processing results and metadata
    """
    try:
        # Extract base name from filename
        # Format: {disaster}_{id}_pre_disaster.png
        base_name = Path(pre_image_path).stem.replace("_pre_disaster", "")
        
        # Create output directory structure: data/processed/xbd/{tier}/{base_name}/
        output_dir = output_base / "xbd" / tier / base_name
        
        # Get disaster info
        disaster_info = get_disaster_info(post_json_path)
        
        # Process the image pair
        metadata = process_xbd_image_pair(
            pre_image_path=pre_image_path,
            post_image_path=post_image_path,
            post_json_path=post_json_path,
            output_dir=str(output_dir),
            patch_size=patch_size,
            stride=stride,
            image_mode=image_mode
        )
        
        # Calculate class distribution for this image pair
        class_distribution = {}
        for patch_info in metadata:
            # Class distribution is already in patch_info
            for class_id, count in patch_info['class_distribution'].items():
                if class_id not in class_distribution:
                    class_distribution[int(class_id)] = 0
                class_distribution[int(class_id)] += int(count)
        
        return {
            'status': 'success',
            'base_name': base_name,
            'tier': tier,
            'disaster_type': disaster_info['disaster_type'],
            'disaster': disaster_info['disaster'],
            'num_patches': len(metadata),
            'class_distribution': class_distribution,
            'metadata': metadata
        }
        
    except Exception as e:
        base_name = Path(pre_image_path).stem.replace("_pre_disaster", "") if pre_image_path else 'unknown'
        return {
            'status': 'error',
            'base_name': base_name,
            'tier': tier,
            'error': str(e),
            'num_patches': 0,
            'metadata': []
        }


def create_master_registry(all_results: List[Dict], output_dir: Path) -> pd.DataFrame:
    """
    Create master_registry.csv from all processing results.
    
    Args:
        all_results: List of results from process_single_image_pair
        output_dir: Directory to save the registry CSV
        
    Returns:
        DataFrame with master registry
    """
    registry_rows = []
    
    for result in all_results:
        if result['status'] == 'success':
            for patch_info in result['metadata']:
                # Extract patch coordinates
                patch_coords = patch_info['patch_coords']
                coords_str = f"{patch_coords[0]}_{patch_coords[1]}"
                
                # Get class distribution
                class_distribution = patch_info['class_distribution']
                
                # Determine damage classes present
                damage_classes_present = sorted([c for c in class_distribution.keys() if c > 0])
                
                registry_rows.append({
                    'file_path': patch_info['image_path'],
                    'mask_path': patch_info['mask_path'],
                    'dataset_origin': 'xBD',
                    'task_type': 'Damage',
                    'tier': result['tier'],
                    'disaster_type': result['disaster_type'],
                    'disaster': result['disaster'],
                    'image_id': result['base_name'],
                    'patch_coords': coords_str,
                    'pixel_distribution': str(class_distribution),
                    'damage_classes_present': str(damage_classes_present)
                })
    
    df = pd.DataFrame(registry_rows)
    return df


def _merge_with_existing_registry(
    new_df: pd.DataFrame,
    registry_path: Path,
    tiers_to_replace: List[str]
) -> pd.DataFrame:
    """
    Merge new tier results into an existing registry, replacing matching tiers.
    
    Args:
        new_df: Newly generated registry rows
        registry_path: Existing registry CSV path
        tiers_to_replace: Tiers to remove from existing before appending
    
    Returns:
        Combined DataFrame
    """
    if not registry_path.exists():
        print(f"\nWARNING: Existing metadata not found at {registry_path}")
        print("Creating new metadata file from provided tiers only...")
        return new_df
    
    print(f"\n{'='*70}")
    print("Loading Existing Metadata")
    print(f"{'='*70}")
    existing_df = pd.read_csv(registry_path)
    print(f"Existing patches: {len(existing_df):,}")
    
    if 'tier' in existing_df.columns:
        existing_tiers = set(existing_df['tier'].unique().tolist())
        replace_set = set(tiers_to_replace)
        overlap = existing_tiers.intersection(replace_set)
        if overlap:
            print(f"\nReplacing tiers in existing metadata: {sorted(overlap)}")
            existing_df = existing_df[~existing_df['tier'].isin(replace_set)]
            print(f"Remaining patches after removal: {len(existing_df):,}")
    else:
        print("WARNING: Existing metadata has no 'tier' column; appending without tier replacement.")
    
    combined_df = pd.concat([existing_df, new_df], ignore_index=True)
    print(f"Total patches after appending: {len(combined_df):,}")
    return combined_df


def process_xbd_dataset(
    data_dir: Path,
    output_base: Path,
    tiers: List[str] = ['tier1', 'tier3', 'hold'],
    num_workers: int = None,
    patch_size: int = 512,
    stride: int = 484,
    image_mode: str = "concatenate",
    append_to_existing: bool = False
):
    """
    Process the full xBD dataset with multiprocessing.
    
    Args:
        data_dir: Path to xBD dataset root (data/raw/xBD Dataset/xbd)
        output_base: Base output directory (data/processed/)
        tiers: List of tiers to process (default: ['tier1', 'tier3', 'hold', 'test'])
        num_workers: Number of parallel workers (default: CPU count)
        patch_size: Size of each patch (default: 512)
        stride: Stride for sliding window (default: 484)
        image_mode: "concatenate" for 6-channel or "siamese" for separate streams
        append_to_existing: If True, append tiers into existing registry (replacing matching tiers)
    """
    if num_workers is None:
        num_workers = mp.cpu_count()
    
    print("=" * 70)
    print("xBD Dataset Preprocessing with Multiprocessing")
    print("=" * 70)
    print(f"Data directory: {data_dir}")
    print(f"Output directory: {output_base}")
    print(f"Number of workers: {num_workers}")
    print(f"Processing tiers: {tiers}")
    print(f"Patch size: {patch_size}x{patch_size}")
    print(f"Stride: {stride}")
    print(f"Image mode: {image_mode}")
    print(f"Append to existing registry: {append_to_existing}")
    print("=" * 70)
    
    # Create output directories
    output_base.mkdir(parents=True, exist_ok=True)
    metadata_dir = output_base.parent / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    
    all_results = []
    
    # Process each tier
    for tier in tiers:
        print(f"\n{'='*70}")
        print(f"Processing {tier.upper()} tier")
        print(f"{'='*70}")
        
        # Find all pre/post image pairs
        pairs = find_all_xbd_image_pairs(data_dir, tier)
        print(f"Found {len(pairs)} image pairs in {tier} tier")
        
        if not pairs:
            print(f"Skipping {tier} tier (no pairs found)")
            continue
        
        # Create partial function with fixed arguments
        process_func = partial(
            process_single_image_pair,
            output_base=output_base,
            tier=tier,
            patch_size=patch_size,
            stride=stride,
            image_mode=image_mode
        )
        
        # Process with multiprocessing
        print(f"Processing {len(pairs)} image pairs with {num_workers} workers...")
        with mp.Pool(processes=num_workers) as pool:
            # Use tqdm for progress bar
            results = list(tqdm(
                pool.starmap(process_func, pairs),
                total=len(pairs),
                desc=f"Processing {tier}",
                unit="pair"
            ))
        
        all_results.extend(results)
        
        # Print summary for this tier
        successful = sum(1 for r in results if r['status'] == 'success')
        failed = sum(1 for r in results if r['status'] == 'error')
        total_patches = sum(r['num_patches'] for r in results)
        
        print(f"\n{tier.upper()} Tier Summary:")
        print(f"  Successful: {successful}/{len(pairs)}")
        print(f"  Failed: {failed}/{len(pairs)}")
        print(f"  Total patches: {total_patches:,}")
        
        if failed > 0:
            print(f"\n  Errors encountered:")
            for r in results:
                if r['status'] == 'error':
                    print(f"    - {r['base_name']}: {r.get('error', 'Unknown error')}")
    
    # Create master registry
    print(f"\n{'='*70}")
    print("Creating Master Registry CSV")
    print(f"{'='*70}")
    
    registry_df = create_master_registry(all_results, metadata_dir)
    
    # Save registry
    registry_path = metadata_dir / "xbd_master_registry.csv"
    if append_to_existing:
        registry_df = _merge_with_existing_registry(
            registry_df,
            registry_path,
            tiers_to_replace=tiers
        )
    registry_df.to_csv(registry_path, index=False)
    print(f"Saved master registry to: {registry_path}")
    print(f"Total patches in registry: {len(registry_df):,}")
    
    # Create summary statistics
    print(f"\n{'='*70}")
    print("Dataset Processing Summary")
    print(f"{'='*70}")
    
    total_successful = sum(1 for r in all_results if r['status'] == 'success')
    total_failed = sum(1 for r in all_results if r['status'] == 'error')
    total_patches = sum(r['num_patches'] for r in all_results)
    
    print(f"Total image pairs processed: {len(all_results)}")
    print(f"  Successful: {total_successful}")
    print(f"  Failed: {total_failed}")
    print(f"Total patches generated: {total_patches:,}")
    
    # Class distribution summary
    all_class_dist = {}
    for r in all_results:
        if r['status'] == 'success' and 'class_distribution' in r:
            for class_id, count in r['class_distribution'].items():
                if class_id not in all_class_dist:
                    all_class_dist[class_id] = 0
                all_class_dist[class_id] += count
    
    if all_class_dist:
        total_pixels = sum(all_class_dist.values())
        print(f"\nClass Distribution (across all patches):")
        for class_id in sorted(all_class_dist.keys()):
            count = all_class_dist[class_id]
            percentage = (count / total_pixels * 100) if total_pixels > 0 else 0
            class_name = XBD_CLASS_NAMES.get(class_id, f"Class {class_id}")
            print(f"  Class {class_id} ({class_name:20s}): {count:12,} pixels ({percentage:5.2f}%)")
    
    # Tier breakdown
    print(f"\nTier Breakdown:")
    for tier in tiers:
        tier_results = [r for r in all_results if r.get('tier') == tier]
        tier_successful = sum(1 for r in tier_results if r['status'] == 'success')
        tier_patches = sum(r['num_patches'] for r in tier_results)
        print(f"  {tier:8s}: {tier_successful:5d} pairs, {tier_patches:8,} patches")
    
    # Disaster type breakdown
    disaster_types = {}
    for r in all_results:
        if r['status'] == 'success':
            disaster_type = r.get('disaster_type', 'unknown')
            if disaster_type not in disaster_types:
                disaster_types[disaster_type] = {'pairs': 0, 'patches': 0}
            disaster_types[disaster_type]['pairs'] += 1
            disaster_types[disaster_type]['patches'] += r['num_patches']
    
    if disaster_types:
        print(f"\nDisaster Type Breakdown:")
        for disaster_type in sorted(disaster_types.keys()):
            info = disaster_types[disaster_type]
            print(f"  {disaster_type:15s}: {info['pairs']:5d} pairs, {info['patches']:8,} patches")
    
    print(f"\n{'='*70}")
    print("Processing Complete!")
    print(f"{'='*70}")


if __name__ == "__main__":
    # Set up paths
    project_root = Path(__file__).parent.parent.parent
    data_dir = project_root / "data" / "raw" / "xBD Dataset" / "xbd"
    output_base = project_root / "data" / "processed"
    
    # Process dataset
    process_xbd_dataset(
        data_dir=data_dir,
        output_base=output_base,
        tiers=['tier1', 'tier3', 'hold'],
        num_workers=None,  # Use all CPU cores
        patch_size=512,
        stride=484,
        image_mode="concatenate"
    )

