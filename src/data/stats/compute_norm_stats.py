# src/data/stats/compute_norm_stats.py
"""
Compute per-channel mean and standard deviation for normalization.

This script computes normalization statistics for:
- DeepGlobe train split: 3-channel RGB images
- xBD train split (tier3): 6-channel images (pre+post RGB concatenated)
  - Also computes separate stats for pre channels (0-2) and post channels (3-5)
"""

import os
import sys
import json
import numpy as np
from pathlib import Path
from typing import Dict, Tuple
import pandas as pd
from tqdm import tqdm
import cv2
import yaml

# Add project root to path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))


def load_tile_size() -> int:
    """Load tile_size from config file."""
    config_path = project_root / "configs" / "base_config.yaml"
    if config_path.exists():
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
            return config.get('tile_size', 512)
    # Fallback to default
    return 512


def compute_stats_for_image(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute mean and std for each channel of an image.
    
    Args:
        image: Image array of shape (H, W, C) with dtype uint8 [0-255]
        
    Returns:
        mean: Array of shape (C,) with per-channel means
        std: Array of shape (C,) with per-channel standard deviations
    """
    # Convert to float32 and normalize to [0, 1] for proper statistics
    image_float = image.astype(np.float32) / 255.0
    
    # Compute mean and std along spatial dimensions (H, W)
    mean = np.mean(image_float, axis=(0, 1))  # Shape: (C,)
    std = np.std(image_float, axis=(0, 1))     # Shape: (C,)
    
    return mean, std


def compute_deepglobe_stats(metadata_path: str, tile_size: int, sample_limit: int = None) -> Dict:
    """
    Compute normalization statistics for DeepGlobe train split (3-channel RGB).
    
    Args:
        metadata_path: Path to master_registry.csv
        tile_size: Expected tile size (e.g., 512)
        sample_limit: Optional limit on number of images to process (for testing)
        
    Returns:
        Dictionary with mean and std arrays for 3 channels
    """
    print("Computing DeepGlobe normalization statistics...")
    
    # Load metadata
    df = pd.read_csv(metadata_path)
    
    # Filter for DeepGlobe train split
    df_train = df[(df['dataset_origin'] == 'DeepGlobe') & (df['split'] == 'train')]
    
    if sample_limit:
        df_train = df_train.head(sample_limit)
        print(f"  Processing {len(df_train)} images (limited for testing)")
    else:
        print(f"  Processing {len(df_train)} images")
    
    # Accumulate statistics
    all_means = []
    all_stds = []
    
    for idx, row in tqdm(df_train.iterrows(), total=len(df_train), desc="  DeepGlobe"):
        image_path = row['file_path']
        
        # Load PNG image (3-channel RGB)
        image = cv2.imread(image_path)
        if image is None:
            print(f"    Warning: Could not load {image_path}")
            continue
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Verify shape
        expected_shape = (tile_size, tile_size, 3)
        if image.shape != expected_shape:
            print(f"    Warning: Unexpected shape {image.shape} for {image_path} (expected {expected_shape})")
            continue
        
        # Compute statistics
        mean, std = compute_stats_for_image(image)
        all_means.append(mean)
        all_stds.append(std)
    
    # Guard against empty loads
    if len(all_means) == 0:
        raise RuntimeError("No images were successfully loaded for DeepGlobe. Check file paths and image formats.")
    
    # Compute global statistics
    all_means = np.array(all_means)  # Shape: (N, 3)
    all_stds = np.array(all_stds)    # Shape: (N, 3)
    
    # Global mean: average across all images
    global_mean = np.mean(all_means, axis=0)  # Shape: (3,)
    
    # Global std: use pooled variance formula
    # std_pooled = sqrt(mean(variance) + variance(mean))
    mean_variance = np.mean(all_stds ** 2, axis=0)
    variance_of_means = np.var(all_means, axis=0)
    global_std = np.sqrt(mean_variance + variance_of_means)  # Shape: (3,)
    
    print(f"  DeepGlobe Stats:")
    print(f"    Mean (RGB): {global_mean}")
    print(f"    Std (RGB):  {global_std}")
    
    return {
        'mean': global_mean.tolist(),
        'std': global_std.tolist(),
        'num_images': len(all_means)
    }


def compute_xbd_stats(metadata_path: str, tile_size: int, sample_limit: int = None) -> Dict:
    """
    Compute normalization statistics for xBD train split (6-channel images).
    
    Args:
        metadata_path: Path to xbd_master_registry.csv
        tile_size: Expected tile size (e.g., 512)
        sample_limit: Optional limit on number of images to process (for testing)
        
    Returns:
        Dictionary with mean and std arrays for 6 channels, plus pre/post breakdown
    """
    print("\nComputing xBD normalization statistics...")
    
    # Load metadata
    df = pd.read_csv(metadata_path)
    
    # Filter for xBD tier3 (train split)
    df_train = df[df['tier'] == 'tier3']
    
    if sample_limit:
        df_train = df_train.head(sample_limit)
        print(f"  Processing {len(df_train)} images (limited for testing)")
    else:
        print(f"  Processing {len(df_train)} images")
    
    # Accumulate statistics
    all_means = []
    all_stds = []
    all_means_pre = []
    all_stds_pre = []
    all_means_post = []
    all_stds_post = []
    
    for idx, row in tqdm(df_train.iterrows(), total=len(df_train), desc="  xBD"):
        image_path = row['file_path']
        
        # Load .npz file with context manager to ensure proper closing
        try:
            with np.load(image_path) as data:
                image = data['image']  # Shape: (tile_size, tile_size, 6)
        except Exception as e:
            print(f"    Warning: Could not load {image_path}: {e}")
            continue
        
        # Verify shape
        expected_shape = (tile_size, tile_size, 6)
        if image.shape != expected_shape:
            print(f"    Warning: Unexpected shape {image.shape} for {image_path} (expected {expected_shape})")
            continue
        
        # Compute statistics for all 6 channels
        mean, std = compute_stats_for_image(image)
        all_means.append(mean)
        all_stds.append(std)
        
        # Compute statistics for pre channels (0-2)
        pre_image = image[:, :, 0:3]
        mean_pre, std_pre = compute_stats_for_image(pre_image)
        all_means_pre.append(mean_pre)
        all_stds_pre.append(std_pre)
        
        # Compute statistics for post channels (3-5)
        post_image = image[:, :, 3:6]
        mean_post, std_post = compute_stats_for_image(post_image)
        all_means_post.append(mean_post)
        all_stds_post.append(std_post)
    
    # Guard against empty loads
    if len(all_means) == 0:
        raise RuntimeError("No images were successfully loaded for xBD. Check file paths and .npz file formats.")
    
    # Compute global statistics for all 6 channels
    all_means = np.array(all_means)  # Shape: (N, 6)
    all_stds = np.array(all_stds)    # Shape: (N, 6)
    
    global_mean = np.mean(all_means, axis=0)  # Shape: (6,)
    mean_variance = np.mean(all_stds ** 2, axis=0)
    variance_of_means = np.var(all_means, axis=0)
    global_std = np.sqrt(mean_variance + variance_of_means)  # Shape: (6,)
    
    # Compute global statistics for pre channels
    all_means_pre = np.array(all_means_pre)  # Shape: (N, 3)
    all_stds_pre = np.array(all_stds_pre)    # Shape: (N, 3)
    
    global_mean_pre = np.mean(all_means_pre, axis=0)  # Shape: (3,)
    mean_variance_pre = np.mean(all_stds_pre ** 2, axis=0)
    variance_of_means_pre = np.var(all_means_pre, axis=0)
    global_std_pre = np.sqrt(mean_variance_pre + variance_of_means_pre)  # Shape: (3,)
    
    # Compute global statistics for post channels
    all_means_post = np.array(all_means_post)  # Shape: (N, 3)
    all_stds_post = np.array(all_stds_post)    # Shape: (N, 3)
    
    global_mean_post = np.mean(all_means_post, axis=0)  # Shape: (3,)
    mean_variance_post = np.mean(all_stds_post ** 2, axis=0)
    variance_of_means_post = np.var(all_means_post, axis=0)
    global_std_post = np.sqrt(mean_variance_post + variance_of_means_post)  # Shape: (3,)
    
    print(f"  xBD Stats (6 channels):")
    print(f"    Mean: {global_mean}")
    print(f"    Std:  {global_std}")
    print(f"  xBD Stats (pre channels 0-2):")
    print(f"    Mean: {global_mean_pre}")
    print(f"    Std:  {global_std_pre}")
    print(f"  xBD Stats (post channels 3-5):")
    print(f"    Mean: {global_mean_post}")
    print(f"    Std:  {global_std_post}")
    
    return {
        'mean': global_mean.tolist(),
        'std': global_std.tolist(),
        'mean_pre': global_mean_pre.tolist(),
        'std_pre': global_std_pre.tolist(),
        'mean_post': global_mean_post.tolist(),
        'std_post': global_std_post.tolist(),
        'num_images': len(all_means)
    }


def main():
    """Main function to compute and save normalization statistics."""
    # Load tile_size from config
    tile_size = load_tile_size()
    print(f"Using tile_size: {tile_size}")
    
    # Paths
    metadata_dir = project_root / "data" / "metadata"
    deepglobe_metadata = metadata_dir / "master_registry.csv"
    xbd_metadata = metadata_dir / "xbd_master_registry.csv"
    output_path = metadata_dir / "normalization_stats.json"
    
    # Check if metadata files exist
    if not deepglobe_metadata.exists():
        raise FileNotFoundError(f"DeepGlobe metadata not found: {deepglobe_metadata}")
    if not xbd_metadata.exists():
        raise FileNotFoundError(f"xBD metadata not found: {xbd_metadata}")
    
    # Compute statistics
    deepglobe_stats = compute_deepglobe_stats(str(deepglobe_metadata), tile_size)
    xbd_stats = compute_xbd_stats(str(xbd_metadata), tile_size)
    
    # Combine results
    results = {
        'deepglobe': {
            'description': 'DeepGlobe train split - 3-channel RGB images',
            'num_channels': 3,
            **deepglobe_stats
        },
        'xbd': {
            'description': 'xBD tier3 (train split) - 6-channel images (pre+post RGB concatenated)',
            'num_channels': 6,
            **xbd_stats
        }
    }
    
    # Save to JSON
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nOK: Normalization statistics saved to: {output_path}")
    print(f"  - DeepGlobe: {deepglobe_stats['num_images']} images")
    print(f"  - xBD: {xbd_stats['num_images']} images")


if __name__ == "__main__":
    main()

