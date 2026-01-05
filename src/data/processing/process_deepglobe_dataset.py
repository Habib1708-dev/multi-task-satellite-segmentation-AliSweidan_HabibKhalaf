"""
Main script to process the full DeepGlobe dataset with multiprocessing.

This script processes all DeepGlobe images (train/val/test splits) and generates:
- Standardized 512x512 patches in data/processed/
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
sys.path.insert(0, str(project_root / "src"))

from src.data.preprocessing.preprocess_deepglobe import tile_deepglobe_image_pair


def find_all_image_mask_pairs(data_dir: Path, split: str) -> List[Tuple[str, str]]:
    """
    Find all image-mask pairs in a given split directory.
    
    Args:
        data_dir: Path to the DeepGlobe dataset root
        split: Split name ('train', 'valid', 'test')
        
    Returns:
        List of tuples: [(image_path, mask_path), ...]
    """
    split_dir = data_dir / split
    if not split_dir.exists():
        print(f"Warning: Split directory not found: {split_dir}")
        return []
    
    image_files = sorted(split_dir.glob("*_sat.jpg"))
    pairs = []
    
    for img_path in image_files:
        # Extract ID from image filename (e.g., "100694_sat.jpg" -> "100694")
        img_id = img_path.stem.replace("_sat", "")
        mask_path = split_dir / f"{img_id}_mask.png"
        
        if mask_path.exists():
            pairs.append((str(img_path), str(mask_path)))
        else:
            print(f"Warning: Mask not found for {img_path.name}")
    
    return pairs


def process_single_image(
    image_path: str,
    mask_path: str,
    output_base: Path,
    split: str,
    patch_size: int = 512,
    stride: int = 484,
    filter_unknown: bool = True,
    filter_unknown_threshold: float = 0.9
) -> Dict:
    """
    Process a single image-mask pair and return metadata.
    
    This function is designed to be called by multiprocessing workers.
    
    Args:
        image_path: Path to input RGB image
        mask_path: Path to input RGB mask
        output_base: Base output directory (data/processed/)
        split: Split name ('train', 'valid', 'test')
        patch_size: Size of each patch (default: 512)
        stride: Stride for sliding window (default: 484)
        filter_unknown: Whether to filter tiles with >90% Unknown pixels
        filter_unknown_threshold: Threshold for filtering (default: 0.9)
        
    Returns:
        Dictionary with processing results and metadata
    """
    try:
        # Extract image ID
        img_id = Path(image_path).stem.replace("_sat", "")
        
        # Create output directory structure: data/processed/deepglobe/{split}/{img_id}/
        output_dir = output_base / "deepglobe" / split / img_id
        
        # Process the image pair
        metadata = tile_deepglobe_image_pair(
            image_path=image_path,
            mask_rgb_path=mask_path,
            output_dir=str(output_dir),
            patch_size=patch_size,
            stride=stride,
            filter_unknown=filter_unknown,
            filter_unknown_threshold=filter_unknown_threshold
        )
        
        # Calculate class distribution for this image
        class_distribution = {}
        for patch_info in metadata:
            # Load mask to get class distribution
            import cv2
            mask = cv2.imread(patch_info['mask_path'], cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                unique, counts = np.unique(mask, return_counts=True)
                for class_id, count in zip(unique, counts):
                    if class_id not in class_distribution:
                        class_distribution[int(class_id)] = 0
                    class_distribution[int(class_id)] += int(count)
        
        return {
            'status': 'success',
            'image_id': img_id,
            'split': split,
            'num_patches': len(metadata),
            'class_distribution': class_distribution,
            'metadata': metadata
        }
        
    except Exception as e:
        return {
            'status': 'error',
            'image_id': Path(image_path).stem.replace("_sat", "") if image_path else 'unknown',
            'split': split,
            'error': str(e),
            'num_patches': 0,
            'metadata': []
        }


def create_master_registry(all_results: List[Dict], output_dir: Path) -> pd.DataFrame:
    """
    Create master_registry.csv from all processing results.
    
    Args:
        all_results: List of results from process_single_image
        output_dir: Directory to save the registry CSV
        
    Returns:
        DataFrame with master registry
    """
    registry_rows = []
    
    for result in all_results:
        if result['status'] == 'success':
            for patch_info in result['metadata']:
                # Calculate pixel distribution
                import cv2
                mask = cv2.imread(patch_info['mask_path'], cv2.IMREAD_GRAYSCALE)
                if mask is not None:
                    unique, counts = np.unique(mask, return_counts=True)
                    pixel_distribution = {int(c): int(cnt) for c, cnt in zip(unique, counts)}
                else:
                    pixel_distribution = {}
                
                registry_rows.append({
                    'file_path': patch_info['image_path'],
                    'mask_path': patch_info['mask_path'],
                    'dataset_origin': 'DeepGlobe',
                    'task_type': 'Land_Cover',
                    'split': result['split'],
                    'image_id': result['image_id'],
                    'patch_coords': f"{patch_info['patch_coords'][0]}_{patch_info['patch_coords'][1]}",
                    'unknown_ratio': patch_info['unknown_ratio'],
                    'pixel_distribution': str(pixel_distribution)
                })
    
    df = pd.DataFrame(registry_rows)
    return df


def process_deepglobe_dataset(
    data_dir: Path,
    output_base: Path,
    splits: List[str] = ['train', 'valid', 'test'],
    num_workers: int = None,
    patch_size: int = 512,
    stride: int = 484,
    filter_unknown: bool = True,
    filter_unknown_threshold: float = 0.9
):
    """
    Process the full DeepGlobe dataset with multiprocessing.
    
    Args:
        data_dir: Path to DeepGlobe dataset root (data/raw/DeepGlobe Dataset/)
        output_base: Base output directory (data/processed/)
        splits: List of splits to process (default: ['train', 'valid', 'test'])
        num_workers: Number of parallel workers (default: CPU count)
        patch_size: Size of each patch (default: 512)
        stride: Stride for sliding window (default: 484)
        filter_unknown: Whether to filter tiles with >90% Unknown pixels
        filter_unknown_threshold: Threshold for filtering (default: 0.9)
    """
    if num_workers is None:
        num_workers = mp.cpu_count()
    
    print("=" * 70)
    print("DeepGlobe Dataset Preprocessing with Multiprocessing")
    print("=" * 70)
    print(f"Data directory: {data_dir}")
    print(f"Output directory: {output_base}")
    print(f"Number of workers: {num_workers}")
    print(f"Processing splits: {splits}")
    print("=" * 70)
    
    # Create output directories
    output_base.mkdir(parents=True, exist_ok=True)
    metadata_dir = output_base.parent / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    
    all_results = []
    
    # Process each split
    for split in splits:
        print(f"\n{'='*70}")
        print(f"Processing {split.upper()} split")
        print(f"{'='*70}")
        
        # Find all image-mask pairs
        pairs = find_all_image_mask_pairs(data_dir, split)
        print(f"Found {len(pairs)} image-mask pairs in {split} split")
        
        if not pairs:
            print(f"Skipping {split} split (no pairs found)")
            continue
        
        # Create partial function with fixed arguments
        process_func = partial(
            process_single_image,
            output_base=output_base,
            split=split,
            patch_size=patch_size,
            stride=stride,
            filter_unknown=filter_unknown,
            filter_unknown_threshold=filter_unknown_threshold
        )
        
        # Process with multiprocessing
        print(f"Processing {len(pairs)} images with {num_workers} workers...")
        with mp.Pool(processes=num_workers) as pool:
            # Use tqdm for progress bar
            results = list(tqdm(
                pool.starmap(process_func, pairs),
                total=len(pairs),
                desc=f"Processing {split}"
            ))
        
        all_results.extend(results)
        
        # Print summary for this split
        successful = sum(1 for r in results if r['status'] == 'success')
        failed = sum(1 for r in results if r['status'] == 'error')
        total_patches = sum(r['num_patches'] for r in results)
        
        print(f"\n{split.upper()} Split Summary:")
        print(f"  Successful: {successful}/{len(pairs)}")
        print(f"  Failed: {failed}/{len(pairs)}")
        print(f"  Total patches: {total_patches:,}")
        
        if failed > 0:
            print(f"\n  Errors encountered:")
            for r in results:
                if r['status'] == 'error':
                    print(f"    - {r['image_id']}: {r.get('error', 'Unknown error')}")
    
    # Create master registry
    print(f"\n{'='*70}")
    print("Creating Master Registry CSV")
    print(f"{'='*70}")
    
    registry_df = create_master_registry(all_results, metadata_dir)
    
    # Save registry
    registry_path = metadata_dir / "master_registry.csv"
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
    
    print(f"Total images processed: {len(all_results)}")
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
        class_names = {
            0: "Urban", 1: "Agriculture", 2: "Range", 3: "Forest",
            4: "Water", 5: "Barren", 6: "Unknown/Void"
        }
        for class_id in sorted(all_class_dist.keys()):
            count = all_class_dist[class_id]
            percentage = (count / total_pixels * 100) if total_pixels > 0 else 0
            print(f"  Class {class_id} ({class_names.get(class_id, 'Unknown'):12s}): {count:12,} pixels ({percentage:5.2f}%)")
    
    print(f"\n{'='*70}")
    print("Processing Complete!")
    print(f"{'='*70}")


if __name__ == "__main__":
    # Set up paths
    project_root = Path(__file__).parent.parent.parent
    data_dir = project_root / "data" / "raw" / "DeepGlobe Dataset"
    output_base = project_root / "data" / "processed"
    
    # Process dataset
    process_deepglobe_dataset(
        data_dir=data_dir,
        output_base=output_base,
        splits=['train', 'valid', 'test'],
        num_workers=None,  # Use all CPU cores
        patch_size=512,
        stride=484,
        filter_unknown=True,
        filter_unknown_threshold=0.9
    )

