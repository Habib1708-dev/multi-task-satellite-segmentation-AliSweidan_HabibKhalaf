"""
xBD Dataset Exploration Script.

Analyzes the processed xBD building damage dataset and generates:
- Damage class distribution statistics
- Per-tier and per-disaster-type breakdowns
- Visualizations
"""

import sys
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
    plot_sample_patches,
    plot_histogram,
)

# xBD class definitions
XBD_CLASS_NAMES = {
    0: "Background",
    1: "No Damage",
    2: "Minor Damage",
    3: "Major Damage",
    4: "Destroyed"
}

XBD_COLORS = {
    0: (0, 0, 0),          # Background - Black
    1: (0, 255, 0),        # No Damage - Green
    2: (255, 255, 0),      # Minor Damage - Yellow
    3: (255, 165, 0),      # Major Damage - Orange
    4: (255, 0, 0)         # Destroyed - Red
}


def compute_class_distribution_from_masks(mask_dir: Path, tiers: List[str]) -> Dict[str, Dict[int, int]]:
    """
    Compute class distribution by reading all mask files.
    
    Args:
        mask_dir: Base directory containing processed data
        tiers: List of tier names (tier1, tier3, hold)
        
    Returns:
        Dictionary mapping tier to {class_id: pixel_count}
    """
    distribution = {}
    # Tile-level metrics
    tile_background_pct = []
    tile_nonbackground_pct = []
    tile_building_pct = []
    tile_damaged_pct = []
    tile_dominant_class = []
    tile_num_classes = []
    tile_components = []
    tile_dominant_damage = []
    
    for tier in tiers:
        tier_dir = mask_dir / "xbd" / tier
        if not tier_dir.exists():
            print(f"  Tier directory not found: {tier_dir}")
            continue
        
        class_counts = defaultdict(int)
        
        # Find all mask files
        mask_files = list(tier_dir.glob("*/masks/*.png"))
        print(f"  {tier}: Found {len(mask_files)} mask files")
        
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
            bg_pixels = dict(zip(unique, counts)).get(0, 0)
            nb_pixels = total_pixels - bg_pixels
            bg_pct = bg_pixels / total_pixels * 100
            nb_pct = nb_pixels / total_pixels * 100
            tile_background_pct.append(bg_pct)
            tile_nonbackground_pct.append(nb_pct)

            # Building and damage
            building_pixels = sum(count for class_id, count in zip(unique, counts) if class_id in [1, 2, 3, 4])
            damaged_pixels = sum(count for class_id, count in zip(unique, counts) if class_id in [2, 3, 4])
            tile_building_pct.append(building_pixels / total_pixels * 100)
            tile_damaged_pct.append(damaged_pixels / total_pixels * 100)

            # Dominant class
            dominant = unique[np.argmax(counts)]
            tile_dominant_class.append(int(dominant))

            # Number of classes
            tile_num_classes.append(len(unique))

            # Dominant damage class (1-4) or 0 if no building
            damage_classes = {c: 0 for c in [1, 2, 3, 4]}
            for c, cnt in zip(unique, counts):
                if c in damage_classes:
                    damage_classes[c] = cnt
            if sum(damage_classes.values()) > 0:
                dom_damage = max(damage_classes.keys(), key=lambda x: damage_classes[x])
            else:
                dom_damage = 0
            tile_dominant_damage.append(int(dom_damage))

            # Connected components for buildings
            building_mask = (mask > 0).astype(np.uint8)
            num_components, _ = cv2.connectedComponents(building_mask, connectivity=8)
            # connectedComponents counts background as a component; subtract 1 when buildings exist
            if building_pixels > 0 and num_components > 0:
                num_components -= 1
            else:
                num_components = 0
            tile_components.append(int(num_components))
        
        distribution[tier] = dict(class_counts)
    
    tile_stats = {
        "background_pct": tile_background_pct,
        "nonbackground_pct": tile_nonbackground_pct,
        "building_pct": tile_building_pct,
        "damaged_pct": tile_damaged_pct,
        "dominant_class": tile_dominant_class,
        "num_classes": tile_num_classes,
        "dominant_damage": tile_dominant_damage,
        "components": tile_components,
    }
    return distribution, tile_stats


def compute_disaster_type_distribution(mask_dir: Path, tiers: List[str]) -> Dict[str, Dict[int, int]]:
    """
    Compute class distribution grouped by disaster type.
    
    Returns:
        Dictionary mapping disaster_type to {class_id: pixel_count}
    """
    distribution = defaultdict(lambda: defaultdict(int))
    
    for tier in tiers:
        tier_dir = mask_dir / "xbd" / tier
        if not tier_dir.exists():
            continue
        
        # Get all image directories
        image_dirs = [d for d in tier_dir.iterdir() if d.is_dir()]
        
        for img_dir in image_dirs:
            # Extract disaster type from directory name
            # Format: {disaster-type}_{id}
            dir_name = img_dir.name
            parts = dir_name.rsplit('_', 1)
            if len(parts) >= 1:
                disaster_name = parts[0]
                # Extract disaster type (e.g., "guatemala-volcano" -> "volcano")
                if '-' in disaster_name:
                    disaster_type = disaster_name.split('-')[-1]
                else:
                    disaster_type = disaster_name
            else:
                disaster_type = "unknown"
            
            # Read masks
            mask_files = list((img_dir / "masks").glob("*.png"))
            for mask_path in mask_files:
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    continue
                
                unique, counts = np.unique(mask, return_counts=True)
                for class_id, count in zip(unique, counts):
                    distribution[disaster_type][int(class_id)] += int(count)
    
    return {k: dict(v) for k, v in distribution.items()}


def get_sample_patches(mask_dir: Path, tier: str, num_samples: int = 9) -> Tuple[List[Path], List[Path]]:
    """
    Get sample image and mask paths.
    
    Returns:
        Tuple of (image_paths, mask_paths)
    """
    tier_dir = mask_dir / "xbd" / tier
    if not tier_dir.exists():
        return [], []
    
    image_paths = []
    mask_paths = []
    
    image_dirs = sorted([d for d in tier_dir.iterdir() if d.is_dir()])
    
    for img_dir in image_dirs:
        # Try to find npz files first, then png
        images_dir = img_dir / "images"
        masks_dir = img_dir / "masks"
        
        npz_files = sorted(images_dir.glob("*.npz"))
        png_files = sorted(images_dir.glob("*_post.png"))
        masks = sorted(masks_dir.glob("*.png"))
        
        if npz_files and masks:
            image_paths.append(npz_files[0])
            mask_paths.append(masks[0])
        elif png_files and masks:
            image_paths.append(png_files[0])
            mask_paths.append(masks[0])
        
        if len(image_paths) >= num_samples:
            break
    
    return image_paths[:num_samples], mask_paths[:num_samples]


def main():
    """Main exploration function."""
    print("=" * 70)
    print("xBD Dataset Exploration")
    print("=" * 70)
    
    # Set up paths
    data_dir = project_root / "data" / "processed"
    output_figures = project_root / "reports" / "figures" / "xbd"
    
    # Create output directories
    output_figures.mkdir(parents=True, exist_ok=True)
    
    tiers = ['tier1', 'tier3', 'hold']
    
    # 1. Compute class distribution by tier
    print("\n1. Computing class distribution from masks...")
    tier_distribution, tile_stats = compute_class_distribution_from_masks(data_dir, tiers)
    
    # 2. Calculate overall distribution
    print("\n2. Calculating overall statistics...")
    overall_dist = defaultdict(int)
    for tier_dist in tier_distribution.values():
        for class_id, count in tier_dist.items():
            overall_dist[class_id] += count
    
    total_pixels = sum(overall_dist.values())
    building_pixels = sum(overall_dist.get(c, 0) for c in [1, 2, 3, 4])
    damage_pixels = sum(overall_dist.get(c, 0) for c in [2, 3, 4])
    
    print("\nOverall Class Distribution:")
    print("-" * 50)
    for class_id in sorted(overall_dist.keys()):
        count = overall_dist[class_id]
        pct = count / total_pixels * 100 if total_pixels > 0 else 0
        print(f"  Class {class_id} ({XBD_CLASS_NAMES.get(class_id, 'Unknown'):12s}): "
              f"{count:15,} pixels ({pct:5.2f}%)")
    
    print(f"\nBuilding Coverage:")
    print(f"  Total building pixels: {building_pixels:,} ({building_pixels/total_pixels*100:.2f}%)")
    print(f"  Damaged pixels: {damage_pixels:,} ({damage_pixels/building_pixels*100:.2f}% of buildings)")
    
    # 3. Per-tier statistics
    print("\nPer-Tier Statistics:")
    print("-" * 50)
    for tier in tiers:
        if tier not in tier_distribution:
            continue
        tier_dist = tier_distribution[tier]
        tier_total = sum(tier_dist.values())
        num_patches = tier_total // (512 * 512) if tier_total > 0 else 0
        
        print(f"\n  {tier.upper()}:")
        print(f"    Total pixels: {tier_total:,}")
        print(f"    Approx patches: {num_patches:,}")
    
    # 4. Compute disaster type distribution
    print("\n3. Computing distribution by disaster type...")
    disaster_distribution = compute_disaster_type_distribution(data_dir, tiers)
    
    print("\nDistribution by Disaster Type:")
    print("-" * 50)
    for disaster_type in sorted(disaster_distribution.keys()):
        dist = disaster_distribution[disaster_type]
        disaster_total = sum(dist.values())
        damage_pct = sum(dist.get(c, 0) for c in [2, 3, 4]) / disaster_total * 100 if disaster_total > 0 else 0
        print(f"  {disaster_type:15s}: {disaster_total:15,} pixels (damage: {damage_pct:.2f}%)")
    
    # 5. Generate visualizations
    print("\n4. Generating visualizations...")
    
    # Overall class distribution
    plot_colors = [np.array(XBD_COLORS.get(c, (128, 128, 128))) / 255 
                   for c in sorted(overall_dist.keys())]
    
    plot_class_distribution(
        class_counts=dict(overall_dist),
        class_names=XBD_CLASS_NAMES,
        title="xBD Building Damage - Overall Class Distribution",
        output_path=output_figures / "damage_distribution.png",
        colors=plot_colors
    )
    
    # Per-tier distribution
    plot_grouped_bar_chart(
        data=tier_distribution,
        class_names=XBD_CLASS_NAMES,
        title="xBD Building Damage - Class Distribution by Tier",
        output_path=output_figures / "damage_by_tier.png"
    )
    
    # Per-disaster-type distribution
    plot_grouped_bar_chart(
        data=disaster_distribution,
        class_names=XBD_CLASS_NAMES,
        title="xBD Building Damage - Class Distribution by Disaster Type",
        output_path=output_figures / "damage_by_disaster_type.png"
    )
    
    # Sample patches
    print("\n5. Generating sample patch visualizations...")
    image_paths, mask_paths = get_sample_patches(data_dir, 'tier1', num_samples=9)
    
    if image_paths:
        plot_sample_patches(
            image_paths=image_paths,
            mask_paths=mask_paths,
            class_names=XBD_CLASS_NAMES,
            title="xBD - Sample Tier1 Patches",
            output_path=output_figures / "sample_patches.png",
            color_map=XBD_COLORS
        )
    
    # 6. Tile-level statistic visualizations
    print("\n6. Generating tile-level statistics visualizations...")
    bg = tile_stats["background_pct"]
    nb = tile_stats["nonbackground_pct"]
    bld = tile_stats["building_pct"]
    dmg = tile_stats["damaged_pct"]
    dom = tile_stats["dominant_class"]
    dom_dmg = tile_stats["dominant_damage"]
    numc = tile_stats["num_classes"]
    comps = tile_stats["components"]

    plot_histogram(
        data=bg,
        title="xBD - Tile Background Percentage",
        xlabel="Background % (class 0)",
        output_path=output_figures / "tiles_background_pct.png",
        bins=50,
        xlim=(0, 100),
    )

    plot_histogram(
        data=nb,
        title="xBD - Tile Non-Background Percentage",
        xlabel="Non-Background %",
        output_path=output_figures / "tiles_nonbackground_pct.png",
        bins=50,
        xlim=(0, 100),
    )

    plot_histogram(
        data=bld,
        title="xBD - Tile Building Coverage",
        xlabel="Building Pixels % (classes 1-4)",
        output_path=output_figures / "tiles_building_pct.png",
        bins=50,
        xlim=(0, 100),
    )

    plot_histogram(
        data=dmg,
        title="xBD - Tile Damaged Coverage",
        xlabel="Damaged Pixels % (classes 2-4)",
        output_path=output_figures / "tiles_damaged_pct.png",
        bins=50,
        xlim=(0, 100),
    )

    # Dominant class counts
    dom_counts = defaultdict(int)
    for c in dom:
        dom_counts[int(c)] += 1
    plot_class_distribution(
        class_counts=dict(dom_counts),
        class_names=XBD_CLASS_NAMES,
        title="xBD - Dominant Class per Tile",
        output_path=output_figures / "tiles_dominant_class.png",
    )

    # Dominant damage class counts (1-4)
    dom_damage_counts = defaultdict(int)
    for c in dom_dmg:
        dom_damage_counts[int(c)] += 1
    plot_class_distribution(
        class_counts=dict(dom_damage_counts),
        class_names=XBD_CLASS_NAMES,
        title="xBD - Dominant Damage Class per Tile",
        output_path=output_figures / "tiles_dominant_damage_class.png",
    )

    plot_histogram(
        data=numc,
        title="xBD - Number of Unique Classes per Tile",
        xlabel="Unique Classes",
        output_path=output_figures / "tiles_unique_classes.png",
        bins=range(1, max(numc) + 2 if numc else 2),
        xlim=(0.5, max(numc) + 0.5 if numc else 5.5),
    )

    plot_histogram(
        data=comps,
        title="xBD - Building Instance Count per Tile",
        xlabel="Connected Components (buildings)",
        output_path=output_figures / "tiles_building_components.png",
        bins=50,
        log_y=True,
    )

    print("\n" + "=" * 70)
    print("xBD Exploration Complete!")
    print("=" * 70)
    print(f"\nOutputs saved to:")
    print(f"  Figures: {output_figures}")


if __name__ == "__main__":
    main()


