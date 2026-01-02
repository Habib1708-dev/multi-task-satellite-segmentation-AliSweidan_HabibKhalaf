"""
DeepGlobe Dataset Exploration Script.

Analyzes the processed DeepGlobe land cover dataset and generates:
- Class distribution statistics
- Visualizations
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict
import numpy as np
import cv2
from math import log2

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.analysis.visualization_utils import (
    plot_class_distribution,
    plot_grouped_bar_chart,
    plot_sample_patches,
    plot_histogram,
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
    # Tile-level metrics
    tile_background_pct = []
    tile_nonbackground_pct = []
    tile_dominant_class = []
    tile_num_classes = []
    tile_entropy = []
    tile_diversity = []
    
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

            # Tile-level stats
            total_pixels = mask.size
            # Treat Unknown/Void (class 6) as background/ignored pixels
            bg_pixels = dict(zip(unique, counts)).get(6, 0)
            nb_pixels = total_pixels - bg_pixels
            bg_pct = bg_pixels / total_pixels * 100
            nb_pct = nb_pixels / total_pixels * 100
            tile_background_pct.append(bg_pct)
            tile_nonbackground_pct.append(nb_pct)

            # Dominant class
            dominant = unique[np.argmax(counts)]
            tile_dominant_class.append(int(dominant))

            # Number of classes
            tile_num_classes.append(len(unique))

            # Entropy and diversity
            probs = counts / counts.sum()
            entropy = -np.sum(probs * np.log2(probs))
            tile_entropy.append(float(entropy))
            # Diversity score: normalize by log2(k) where k = number of present classes
            if len(unique) > 1:
                diversity = entropy / log2(len(unique))
            else:
                diversity = 0.0
            tile_diversity.append(float(diversity))
        
        distribution[split] = dict(class_counts)
    
    tile_stats = {
        "background_pct": tile_background_pct,
        "nonbackground_pct": tile_nonbackground_pct,
        "dominant_class": tile_dominant_class,
        "num_classes": tile_num_classes,
        "entropy": tile_entropy,
        "diversity": tile_diversity,
    }
    return distribution, tile_stats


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
    
    # Create output directories
    output_figures.mkdir(parents=True, exist_ok=True)
    
    splits = ['train', 'valid', 'test']
    
    # 1. Compute class distribution
    print("\n1. Computing class distribution from masks...")
    distribution, tile_stats = compute_class_distribution_from_masks(data_dir, splits)
    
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
    for split in splits:
        if split not in distribution:
            continue
        split_dist = distribution[split]
        split_total = sum(split_dist.values())
        num_patches = split_total // (512 * 512) if split_total > 0 else 0
        
        print(f"\n  {split.upper()}:")
        print(f"    Total pixels: {split_total:,}")
        print(f"    Approx patches: {num_patches:,}")
    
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
    
    # 5. Tile-level statistic visualizations
    print("\n5. Generating tile-level statistics visualizations...")
    bg = tile_stats["background_pct"]
    nb = tile_stats["nonbackground_pct"]
    dom = tile_stats["dominant_class"]
    numc = tile_stats["num_classes"]
    ent = tile_stats["entropy"]
    div = tile_stats["diversity"]

    plot_histogram(
        data=bg,
        title="DeepGlobe - Tile Unknown/Void Percentage",
        xlabel="Unknown/Void % (class 6)",
        output_path=output_figures / "tiles_unknown_pct.png",
        bins=50,
        xlim=(0, 100),
    )

    plot_histogram(
        data=nb,
        title="DeepGlobe - Tile Non-Unknown Percentage",
        xlabel="Non-Unknown %",
        output_path=output_figures / "tiles_nonunknown_pct.png",
        bins=50,
        xlim=(0, 100),
    )

    # Dominant class counts
    dom_counts = defaultdict(int)
    for c in dom:
        dom_counts[int(c)] += 1
    plot_class_distribution(
        class_counts=dict(dom_counts),
        class_names=DEEPGLOBE_CLASS_NAMES,
        title="DeepGlobe - Dominant Class per Tile",
        output_path=output_figures / "tiles_dominant_class.png",
    )

    plot_histogram(
        data=numc,
        title="DeepGlobe - Number of Unique Classes per Tile",
        xlabel="Unique Classes",
        output_path=output_figures / "tiles_unique_classes_hist.png",
        bins=range(1, max(numc) + 2 if numc else 2),
        xlim=(0.5, max(numc) + 0.5 if numc else 7.5),
    )

    # Discrete bar chart for unique-class counts
    unique_counts = defaultdict(int)
    for v in numc:
        unique_counts[int(v)] += 1
    unique_class_names = {k: str(k) for k in unique_counts.keys()}
    plot_class_distribution(
        class_counts=dict(unique_counts),
        class_names=unique_class_names,
        title="DeepGlobe - Unique Classes per Tile (Counts)",
        output_path=output_figures / "tiles_unique_classes.png",
    )

    plot_histogram(
        data=ent,
        title="DeepGlobe - Tile Entropy",
        xlabel="Entropy (bits)",
        output_path=output_figures / "tiles_entropy.png",
        bins=50,
    )

    plot_histogram(
        data=div,
        title="DeepGlobe - Tile Diversity Score",
        xlabel="Diversity (normalized entropy)",
        output_path=output_figures / "tiles_diversity.png",
        bins=50,
        xlim=(0, 1),
    )

    print("\n" + "=" * 70)
    print("DeepGlobe Exploration Complete!")
    print("=" * 70)
    print(f"\nOutputs saved to:")
    print(f"  Figures: {output_figures}")


if __name__ == "__main__":
    main()


