"""
DeepGlobe Dataset Exploration Script.

Analyzes the processed DeepGlobe land cover dataset and generates:
- Class distribution statistics
- Visualizations
"""

import sys
import json
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict
import numpy as np
import cv2

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.analysis.visualization_utils import (
    plot_class_distribution,
    plot_grouped_bar_chart,
    plot_sample_patches
)

# DeepGlobe class definitions
DEEPGLOBE_CLASS_NAMES = {
    0: "Urban",
    1: "Agriculture",
    2: "Range",
    3: "Forest",
    4: "Water",
    5: "Barren",
    6: "Unknown/Void"
}

DEEPGLOBE_COLORS = {
    0: (0, 255, 255),      # Urban - Cyan
    1: (255, 255, 0),      # Agriculture - Yellow
    2: (255, 0, 255),      # Range - Magenta
    3: (0, 255, 0),        # Forest - Green
    4: (0, 0, 255),        # Water - Blue
    5: (255, 255, 255),    # Barren - White
    6: (0, 0, 0)           # Unknown - Black
}


def compute_class_distribution_from_masks(mask_dir: Path, splits: List[str]) -> Dict[str, Dict[int, int]]:
    """
    Compute class distribution by reading all mask files.
    
    Args:
        mask_dir: Base directory containing processed data
        splits: List of split names (train, valid, test)
        
    Returns:
        Dictionary mapping split to {class_id: pixel_count}
    """
    distribution = {}
    
    for split in splits:
        split_dir = mask_dir / "deepglobe" / split
        if not split_dir.exists():
            print(f"Split directory not found: {split_dir}")
            continue
        
        class_counts = defaultdict(int)
        
        # Find all mask files
        mask_files = list(split_dir.glob("*/masks/*.png"))
        print(f"  {split}: Found {len(mask_files)} mask files")
        
        for mask_path in mask_files:
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                continue
            
            # Count pixels per class
            unique, counts = np.unique(mask, return_counts=True)
            for class_id, count in zip(unique, counts):
                class_counts[int(class_id)] += int(count)
        
        distribution[split] = dict(class_counts)
    
    return distribution


def get_sample_patches(mask_dir: Path, split: str, num_samples: int = 9) -> Tuple[List[Path], List[Path]]:
    """
    Get sample image and mask paths.
    
    Returns:
        Tuple of (image_paths, mask_paths)
    """
    split_dir = mask_dir / "deepglobe" / split
    if not split_dir.exists():
        return [], []
    
    image_paths = []
    mask_paths = []
    
    image_dirs = sorted([d for d in split_dir.iterdir() if d.is_dir()])[:num_samples]
    
    for img_dir in image_dirs:
        images = sorted((img_dir / "images").glob("*.png"))
        masks = sorted((img_dir / "masks").glob("*.png"))
        
        if images and masks:
            image_paths.append(images[0])
            mask_paths.append(masks[0])
    
    return image_paths[:num_samples], mask_paths[:num_samples]


def main():
    """Main exploration function."""
    print("=" * 70)
    print("DeepGlobe Dataset Exploration")
    print("=" * 70)
    
    # Set up paths
    data_dir = project_root / "data" / "processed"
    output_figures = project_root / "reports" / "figures" / "deepglobe"
    output_json = project_root / "reports" / "json_results" / "deepglobe"
    
    # Create output directories
    output_figures.mkdir(parents=True, exist_ok=True)
    output_json.mkdir(parents=True, exist_ok=True)
    
    splits = ['train', 'valid', 'test']
    
    # 1. Compute class distribution
    print("\n1. Computing class distribution from masks...")
    distribution = compute_class_distribution_from_masks(data_dir, splits)
    
    # 2. Calculate overall distribution
    print("\n2. Calculating overall statistics...")
    overall_dist = defaultdict(int)
    for split_dist in distribution.values():
        for class_id, count in split_dist.items():
            overall_dist[class_id] += count
    
    total_pixels = sum(overall_dist.values())
    
    print("\nOverall Class Distribution:")
    print("-" * 50)
    for class_id in sorted(overall_dist.keys()):
        count = overall_dist[class_id]
        pct = count / total_pixels * 100 if total_pixels > 0 else 0
        print(f"  Class {class_id} ({DEEPGLOBE_CLASS_NAMES.get(class_id, 'Unknown'):12s}): "
              f"{count:15,} pixels ({pct:5.2f}%)")
    
    # 3. Per-split statistics
    print("\nPer-Split Statistics:")
    print("-" * 50)
    split_stats = {}
    for split in splits:
        if split not in distribution:
            continue
        split_dist = distribution[split]
        split_total = sum(split_dist.values())
        num_patches = split_total // (512 * 512) if split_total > 0 else 0
        
        print(f"\n  {split.upper()}:")
        print(f"    Total pixels: {split_total:,}")
        print(f"    Approx patches: {num_patches:,}")
        
        # Store for JSON
        split_stats[split] = {
            "total_pixels": int(split_total),
            "approx_patches": int(num_patches),
            "class_distribution": {
                int(k): int(v) for k, v in split_dist.items()
            },
            "class_distribution_percentages": {
                int(k): round(v / split_total * 100, 2) if split_total > 0 else 0.0
                for k, v in split_dist.items()
            }
        }
    
    # 4. Generate visualizations
    print("\n3. Generating visualizations...")
    
    # Overall class distribution
    plot_colors = [np.array(DEEPGLOBE_COLORS.get(c, (128, 128, 128))) / 255 
                   for c in sorted(overall_dist.keys())]
    
    plot_class_distribution(
        class_counts=dict(overall_dist),
        class_names=DEEPGLOBE_CLASS_NAMES,
        title="DeepGlobe Land Cover - Overall Class Distribution",
        output_path=output_figures / "class_distribution.png",
        colors=plot_colors
    )
    
    # Per-split distribution
    plot_grouped_bar_chart(
        data=distribution,
        class_names=DEEPGLOBE_CLASS_NAMES,
        title="DeepGlobe Land Cover - Class Distribution by Split",
        output_path=output_figures / "class_distribution_by_split.png"
    )
    
    # Sample patches
    print("\n4. Generating sample patch visualizations...")
    image_paths, mask_paths = get_sample_patches(data_dir, 'train', num_samples=9)
    
    if image_paths:
        plot_sample_patches(
            image_paths=image_paths,
            mask_paths=mask_paths,
            class_names=DEEPGLOBE_CLASS_NAMES,
            title="DeepGlobe - Sample Training Patches",
            output_path=output_figures / "sample_patches.png",
            color_map=DEEPGLOBE_COLORS
        )
    
    # 5. Save statistics as JSON
    print("\n5. Saving statistics as JSON...")
    
    # Prepare JSON data
    json_data = {
        "dataset": "DeepGlobe",
        "overall_statistics": {
            "total_pixels": int(total_pixels),
            "class_distribution": {
                int(k): int(v) for k, v in overall_dist.items()
            },
            "class_distribution_percentages": {
                int(k): round(v / total_pixels * 100, 2) if total_pixels > 0 else 0.0
                for k, v in overall_dist.items()
            },
            "class_names": {int(k): v for k, v in DEEPGLOBE_CLASS_NAMES.items()}
        },
        "per_split_statistics": split_stats
    }
    
    # Save JSON
    json_output_path = output_json / "statistics.json"
    with open(json_output_path, 'w') as f:
        json.dump(json_data, f, indent=2)
    
    print(f"  Saved JSON statistics to: {json_output_path}")
    
    print("\n" + "=" * 70)
    print("DeepGlobe Exploration Complete!")
    print("=" * 70)
    print(f"\nOutputs saved to:")
    print(f"  Figures: {output_figures}")
    print(f"  JSON: {output_json}")


if __name__ == "__main__":
    main()


