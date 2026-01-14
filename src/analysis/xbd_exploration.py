"""
xBD Dataset Exploration Script.

Analyzes the processed xBD building damage dataset and generates:
- Damage class distribution statistics
- Per-tier and per-disaster-type breakdowns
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
    plot_sample_patches,
    plot_histogram,
)

# xBD class definitions
XBD_CLASS_NAMES = {
    0: "Background",
    1: "No Damage",
    2: "Minor Damage",
    3: "Major Damage",
    4: "Destroyed",
}

XBD_COLORS = {
    0: (0, 0, 0),          # Background - Black
    1: (0, 255, 0),        # No Damage - Green
    2: (255, 255, 0),      # Minor Damage - Yellow
    3: (255, 165, 0),      # Major Damage - Orange
    4: (255, 0, 0),        # Destroyed - Red
}


def compute_class_distribution_from_masks(
    mask_dir: Path,
    tiers: List[str],
) -> Tuple[Dict[str, Dict[int, int]], Dict[str, List]]:
    """
    Compute class distribution by reading all mask files.

    Args:
        mask_dir: Base directory containing processed data
        tiers: List of tier names (tier1, tier3, hold)

    Returns:
        (distribution, tile_stats)
        distribution: tier -> {class_id: pixel_count}
        tile_stats: tile-level lists for various stats
    """
    distribution = {}

    # Tile-level metrics
    tile_background_pct = []
    tile_nonbackground_pct = []
    tile_building_pct = []
    tile_damaged_pct = []
    tile_dominant_class = []
    tile_components = []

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
            per_mask_counts = dict(zip(unique.tolist(), counts.tolist()))
            for class_id, count in per_mask_counts.items():
                class_counts[int(class_id)] += int(count)

            # Tile-level stats
            total_pixels = mask.size
            bg_pixels = int(per_mask_counts.get(0, 0))
            nb_pixels = total_pixels - bg_pixels

            bg_pct = bg_pixels / total_pixels * 100
            nb_pct = nb_pixels / total_pixels * 100
            tile_background_pct.append(bg_pct)
            tile_nonbackground_pct.append(nb_pct)

            # Building and damage (classes 1-4 are building pixels; 2-4 are damaged)
            building_pixels = sum(per_mask_counts.get(c, 0) for c in [1, 2, 3, 4])
            damaged_pixels = sum(per_mask_counts.get(c, 0) for c in [2, 3, 4])
            tile_building_pct.append(building_pixels / total_pixels * 100)
            tile_damaged_pct.append(damaged_pixels / total_pixels * 100)

            # Dominant class (overall, including background)
            dominant = int(unique[np.argmax(counts)])
            tile_dominant_class.append(dominant)

            # Connected components for buildings (binary: mask > 0)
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
        "components": tile_components,
    }

    return distribution, tile_stats


def compute_disaster_type_distribution(mask_dir: Path, tiers: List[str]) -> Dict[str, Dict[int, int]]:
    """
    Compute class distribution grouped by disaster type.

    Returns:
        disaster_type -> {class_id: pixel_count}
    """
    distribution = defaultdict(lambda: defaultdict(int))

    for tier in tiers:
        tier_dir = mask_dir / "xbd" / tier
        if not tier_dir.exists():
            continue

        image_dirs = [d for d in tier_dir.iterdir() if d.is_dir()]

        for img_dir in image_dirs:
            dir_name = img_dir.name
            parts = dir_name.rsplit("_", 1)
            if len(parts) >= 1:
                disaster_name = parts[0]
                if "-" in disaster_name:
                    disaster_type = disaster_name.split("-")[-1]
                else:
                    disaster_type = disaster_name
            else:
                disaster_type = "unknown"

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
        (image_paths, mask_paths)
    """
    tier_dir = mask_dir / "xbd" / tier
    if not tier_dir.exists():
        return [], []

    image_paths = []
    mask_paths = []

    image_dirs = sorted([d for d in tier_dir.iterdir() if d.is_dir()])

    for img_dir in image_dirs:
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
    print("=" * 70)
    print("xBD Dataset Exploration")
    print("=" * 70)

    data_dir = project_root / "data" / "processed"
    output_figures = project_root / "reports" / "figures" / "xbd"
    output_json = project_root / "reports" / "json_results" / "xbd"
    output_figures.mkdir(parents=True, exist_ok=True)
    output_json.mkdir(parents=True, exist_ok=True)

    tiers = ["tier1", "tier3", "hold"]

    # 1. Compute class distribution by tier
    print("\n1. Computing class distribution from masks...")
    tier_distribution, tile_stats = compute_class_distribution_from_masks(data_dir, tiers)

    # 2. Overall distribution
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
        print(
            f"  Class {class_id} ({XBD_CLASS_NAMES.get(class_id, 'Unknown'):12s}): "
            f"{count:15,} pixels ({pct:5.2f}%)"
        )

    print(f"\nBuilding Coverage:")
    if total_pixels > 0:
        print(f"  Total building pixels: {building_pixels:,} ({building_pixels/total_pixels*100:.2f}%)")
    if building_pixels > 0:
        print(f"  Damaged pixels: {damage_pixels:,} ({damage_pixels/building_pixels*100:.2f}% of buildings)")

    # 3. Per-tier stats
    print("\nPer-Tier Statistics:")
    print("-" * 50)
    tier_stats_dict = {}
    for tier in tiers:
        if tier not in tier_distribution:
            continue
        tier_dist = tier_distribution[tier]
        tier_total = sum(tier_dist.values())
        num_patches = tier_total // (512 * 512) if tier_total > 0 else 0

        print(f"\n  {tier.upper()}:")
        print(f"    Total pixels: {tier_total:,}")
        print(f"    Approx patches: {num_patches:,}")
        
        # Store for JSON
        tier_stats_dict[tier] = {
            "total_pixels": int(tier_total),
            "approx_patches": int(num_patches),
            "class_distribution": {
                int(k): int(v) for k, v in tier_dist.items()
            },
            "class_distribution_percentages": {
                int(k): round(v / tier_total * 100, 2) if tier_total > 0 else 0.0
                for k, v in tier_dist.items()
            }
        }

    # 4. Disaster type distribution
    print("\n4. Computing distribution by disaster type...")
    disaster_distribution = compute_disaster_type_distribution(data_dir, tiers)

    print("\nDistribution by Disaster Type:")
    print("-" * 50)
    for disaster_type in sorted(disaster_distribution.keys()):
        dist = disaster_distribution[disaster_type]
        disaster_total = sum(dist.values())
        damage_pct = (
            sum(dist.get(c, 0) for c in [2, 3, 4]) / disaster_total * 100
            if disaster_total > 0
            else 0
        )
        print(f"  {disaster_type:15s}: {disaster_total:15,} pixels (damage: {damage_pct:.2f}%)")

    # 5. Visualizations
    print("\n5. Generating visualizations...")

    plot_colors = [np.array(XBD_COLORS.get(c, (128, 128, 128))) / 255 for c in sorted(overall_dist.keys())]

    plot_class_distribution(
        class_counts=dict(overall_dist),
        class_names=XBD_CLASS_NAMES,
        title="xBD Building Damage - Overall Class Distribution",
        output_path=output_figures / "damage_distribution.png",
        colors=plot_colors,
    )

    plot_grouped_bar_chart(
        data=tier_distribution,
        class_names=XBD_CLASS_NAMES,
        title="xBD Building Damage - Class Distribution by Tier",
        output_path=output_figures / "damage_by_tier.png",
    )

    plot_grouped_bar_chart(
        data=disaster_distribution,
        class_names=XBD_CLASS_NAMES,
        title="xBD Building Damage - Class Distribution by Disaster Type",
        output_path=output_figures / "damage_by_disaster_type.png",
    )

    # Sample patches
    print("\n5a. Generating sample patch visualizations...")
    image_paths, mask_paths = get_sample_patches(data_dir, "tier1", num_samples=9)

    if image_paths:
        plot_sample_patches(
            image_paths=image_paths,
            mask_paths=mask_paths,
            class_names=XBD_CLASS_NAMES,
            title="xBD - Sample Tier1 Patches",
            output_path=output_figures / "sample_patches.png",
            color_map=XBD_COLORS,
        )

    # 6. Tile-level stats visualizations
    print("\n6. Generating tile-level statistics visualizations...")
    bg = tile_stats["background_pct"]
    nb = tile_stats["nonbackground_pct"]
    bld = tile_stats["building_pct"]
    dmg = tile_stats["damaged_pct"]
    dom = tile_stats["dominant_class"]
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

    # Dominant class per tile
    dom_counts = defaultdict(int)
    for c in dom:
        dom_counts[int(c)] += 1

    plot_class_distribution(
        class_counts=dict(dom_counts),
        class_names=XBD_CLASS_NAMES,
        title="xBD - Dominant Class per Tile",
        output_path=output_figures / "tiles_dominant_class.png",
    )

    # Building instances histogram
    plot_histogram(
        data=comps,
        title="xBD - Building Instance Count per Tile",
        xlabel="Connected Components (buildings)",
        output_path=output_figures / "tiles_building_components.png",
        bins=50,
        log_y=True,
    )

    # 7. Save statistics as JSON
    print("\n7. Saving statistics as JSON...")
    
    # Compute tile-level summary statistics
    tile_summary_stats = {
        "background_pct": {
            "mean": float(np.mean(tile_stats["background_pct"])),
            "std": float(np.std(tile_stats["background_pct"])),
            "min": float(np.min(tile_stats["background_pct"])),
            "max": float(np.max(tile_stats["background_pct"])),
            "count": len(tile_stats["background_pct"])
        },
        "nonbackground_pct": {
            "mean": float(np.mean(tile_stats["nonbackground_pct"])),
            "std": float(np.std(tile_stats["nonbackground_pct"])),
            "min": float(np.min(tile_stats["nonbackground_pct"])),
            "max": float(np.max(tile_stats["nonbackground_pct"])),
            "count": len(tile_stats["nonbackground_pct"])
        },
        "building_pct": {
            "mean": float(np.mean(tile_stats["building_pct"])),
            "std": float(np.std(tile_stats["building_pct"])),
            "min": float(np.min(tile_stats["building_pct"])),
            "max": float(np.max(tile_stats["building_pct"])),
            "count": len(tile_stats["building_pct"])
        },
        "damaged_pct": {
            "mean": float(np.mean(tile_stats["damaged_pct"])),
            "std": float(np.std(tile_stats["damaged_pct"])),
            "min": float(np.min(tile_stats["damaged_pct"])),
            "max": float(np.max(tile_stats["damaged_pct"])),
            "count": len(tile_stats["damaged_pct"])
        },
        "building_components": {
            "mean": float(np.mean(tile_stats["components"])),
            "std": float(np.std(tile_stats["components"])),
            "min": int(np.min(tile_stats["components"])),
            "max": int(np.max(tile_stats["components"])),
            "count": len(tile_stats["components"])
        }
    }
    
    # Dominant class distribution
    dom_counts = defaultdict(int)
    for c in tile_stats["dominant_class"]:
        dom_counts[int(c)] += 1
    
    # Prepare JSON data
    json_data = {
        "dataset": "xBD",
        "overall_statistics": {
            "total_pixels": int(total_pixels),
            "building_pixels": int(building_pixels),
            "damage_pixels": int(damage_pixels),
            "building_coverage_percentage": round(building_pixels / total_pixels * 100, 2) if total_pixels > 0 else 0.0,
            "damage_percentage_of_buildings": round(damage_pixels / building_pixels * 100, 2) if building_pixels > 0 else 0.0,
            "class_distribution": {
                int(k): int(v) for k, v in overall_dist.items()
            },
            "class_distribution_percentages": {
                int(k): round(v / total_pixels * 100, 2) if total_pixels > 0 else 0.0
                for k, v in overall_dist.items()
            },
            "class_names": {int(k): v for k, v in XBD_CLASS_NAMES.items()}
        },
        "per_tier_statistics": tier_stats_dict,
        "per_disaster_type_statistics": {
            k: {
                "total_pixels": int(sum(v.values())),
                "class_distribution": {int(ck): int(cv) for ck, cv in v.items()},
                "class_distribution_percentages": {
                    int(ck): round(cv / sum(v.values()) * 100, 2) if sum(v.values()) > 0 else 0.0
                    for ck, cv in v.items()
                },
                "damage_percentage": round(
                    sum(v.get(c, 0) for c in [2, 3, 4]) / sum(v.values()) * 100, 2
                ) if sum(v.values()) > 0 else 0.0
            }
            for k, v in disaster_distribution.items()
        },
        "tile_level_statistics": {
            "summary": tile_summary_stats,
            "dominant_class_distribution": {
                int(k): int(v) for k, v in dom_counts.items()
            }
        }
    }
    
    # Save JSON
    json_output_path = output_json / "statistics.json"
    with open(json_output_path, 'w') as f:
        json.dump(json_data, f, indent=2)
    
    print(f"  Saved JSON statistics to: {json_output_path}")
    
    print("\n" + "=" * 70)
    print("xBD Exploration Complete!")
    print("=" * 70)
    print("\nOutputs saved to:")
    print(f"  Figures: {output_figures}")
    print(f"  JSON: {output_json}")


if __name__ == "__main__":
    main()
