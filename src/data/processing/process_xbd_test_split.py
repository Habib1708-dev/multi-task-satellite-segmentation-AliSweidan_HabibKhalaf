"""
Process xBD test split only and append to existing metadata registry.

This script processes only the 'test' tier and appends the results to the
existing xbd_master_registry.csv without regenerating tier1, tier3, or hold.
"""

import sys
from pathlib import Path
import pandas as pd

# Add project root to path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from src.data.processing.process_xbd_dataset import (
    process_xbd_dataset,
    create_master_registry
)


def process_xbd_test_split(
    data_dir: Path,
    output_base: Path,
    metadata_dir: Path,
    num_workers: int = None,
    patch_size: int = 512,
    stride: int = 484,
    image_mode: str = "concatenate"
):
    """
    Process only the xBD test split and append to existing metadata.
    
    Args:
        data_dir: Path to xBD dataset root (data/raw/xBD Dataset/xbd)
        output_base: Base output directory (data/processed/)
        metadata_dir: Directory containing metadata CSV
        num_workers: Number of parallel workers (None = all CPU cores)
        patch_size: Size of each patch (default: 512)
        stride: Stride for sliding window (default: 484)
        image_mode: "concatenate" for 6-channel or "siamese" for separate streams
    """
    print("=" * 70)
    print("xBD Test Split Processing")
    print("=" * 70)
    print(f"Data directory: {data_dir}")
    print(f"Output directory: {output_base}")
    print(f"Metadata directory: {metadata_dir}")
    print(f"Processing tier: test")
    print(f"Patch size: {patch_size}x{patch_size}")
    print(f"Stride: {stride}")
    print(f"Image mode: {image_mode}")
    print("=" * 70)
    
    # Process only test tier
    from src.data.preprocessing.preprocess_xbd import find_xbd_image_pairs
    from src.data.processing.process_xbd_dataset import process_single_image_pair
    from functools import partial
    import multiprocessing as mp
    from tqdm import tqdm
    
    if num_workers is None:
        num_workers = mp.cpu_count()
    
    print(f"\nNumber of workers: {num_workers}")
    
    # Find all pre/post image pairs in test tier
    print(f"\n{'='*70}")
    print("Finding test tier image pairs")
    print(f"{'='*70}")
    
    pairs = find_xbd_image_pairs(data_dir, tier='test')
    print(f"Found {len(pairs)} image pairs in test tier")
    
    if not pairs:
        print("ERROR: No image pairs found in test tier!")
        return
    
    # Process with multiprocessing
    print(f"\n{'='*70}")
    print(f"Processing {len(pairs)} image pairs with {num_workers} workers...")
    print(f"{'='*70}")
    
    process_func = partial(
        process_single_image_pair,
        output_base=output_base,
        tier='test',
        patch_size=patch_size,
        stride=stride,
        image_mode=image_mode
    )
    
    with mp.Pool(processes=num_workers) as pool:
        results = list(tqdm(
            pool.starmap(process_func, pairs),
            total=len(pairs),
            desc="Processing test",
            unit="pair"
        ))
    
    # Print summary for test tier
    successful = sum(1 for r in results if r['status'] == 'success')
    failed = sum(1 for r in results if r['status'] == 'error')
    total_patches = sum(r['num_patches'] for r in results)
    
    print(f"\n{'='*70}")
    print("Test Tier Processing Summary")
    print(f"{'='*70}")
    print(f"  Successful: {successful}/{len(pairs)}")
    print(f"  Failed: {failed}/{len(pairs)}")
    print(f"  Total patches: {total_patches:,}")
    
    if failed > 0:
        print(f"\n  Errors encountered:")
        for r in results:
            if r['status'] == 'error':
                print(f"    - {r['base_name']}: {r.get('error', 'Unknown error')}")
    
    # Create registry for test tier only
    print(f"\n{'='*70}")
    print("Creating Test Split Registry")
    print(f"{'='*70}")
    
    test_registry_df = create_master_registry(results, metadata_dir)
    print(f"Test split patches: {len(test_registry_df):,}")
    
    # Load existing metadata
    registry_path = metadata_dir / "xbd_master_registry.csv"
    
    if registry_path.exists():
        print(f"\n{'='*70}")
        print("Loading Existing Metadata")
        print(f"{'='*70}")
        
        existing_df = pd.read_csv(registry_path)
        print(f"Existing patches: {len(existing_df):,}")
        
        # Check if test tier already exists
        if 'tier' in existing_df.columns:
            existing_test = existing_df[existing_df['tier'] == 'test']
            if len(existing_test) > 0:
                print(f"\nWARNING: Found {len(existing_test):,} existing test patches in metadata!")
                print("Removing existing test entries before appending new ones...")
                existing_df = existing_df[existing_df['tier'] != 'test']
                print(f"Remaining patches after removing test: {len(existing_df):,}")
        
        # Append test data
        print(f"\n{'='*70}")
        print("Appending Test Split to Metadata")
        print(f"{'='*70}")
        
        combined_df = pd.concat([existing_df, test_registry_df], ignore_index=True)
        print(f"Total patches after appending: {len(combined_df):,}")
        
    else:
        print(f"\nWARNING: Existing metadata not found at {registry_path}")
        print("Creating new metadata file with test split only...")
        combined_df = test_registry_df
    
    # Save updated registry
    print(f"\n{'='*70}")
    print("Saving Updated Metadata")
    print(f"{'='*70}")
    
    combined_df.to_csv(registry_path, index=False)
    print(f"Saved updated master registry to: {registry_path}")
    print(f"Total patches in registry: {len(combined_df):,}")
    
    # Tier breakdown
    if 'tier' in combined_df.columns:
        print(f"\n{'='*70}")
        print("Tier Breakdown in Metadata")
        print(f"{'='*70}")
        tier_counts = combined_df['tier'].value_counts().sort_index()
        for tier, count in tier_counts.items():
            print(f"  {tier:8s}: {count:8,} patches")
    
    print(f"\n{'='*70}")
    print("Test Split Processing Complete!")
    print(f"{'='*70}")


if __name__ == "__main__":
    # Set up paths
    project_root = Path(__file__).parent.parent.parent.parent
    data_dir = project_root / "data" / "raw" / "xBD Dataset" / "xbd"
    output_base = project_root / "data" / "processed"
    metadata_dir = project_root / "data" / "metadata"
    
    # Process test split only
    process_xbd_test_split(
        data_dir=data_dir,
        output_base=output_base,
        metadata_dir=metadata_dir,
        num_workers=None,  # Use all CPU cores
        patch_size=512,
        stride=484,
        image_mode="concatenate"
    )
