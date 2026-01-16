#!/usr/bin/env python3
"""
Sanity check script for DeepGlobe validation masks.

Scans 200 random validation masks and reports:
- PIL mode
- Unique values (or unique colors if RGB)
- Per-class pixel counts
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
import random

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.data.indexing.splits import get_deepglobe_split
from src.data.preprocessing.preprocess_deepglobe import convert_deepglobe_rgb_to_class_ids


def analyze_mask(mask_path: Path) -> dict:
    """Analyze a single mask file."""
    try:
        mask_img = Image.open(mask_path)
        mode = mask_img.mode
        
        if mode == 'P':
            # Palette mode: use np.array directly
            mask_array = np.array(mask_img, dtype=np.int64)
            unique_vals = np.unique(mask_array)
            # Count pixels per class
            class_counts = {int(cls): int(np.sum(mask_array == cls)) for cls in unique_vals}
            return {
                'mode': mode,
                'unique_values': sorted(unique_vals.tolist()),
                'class_counts': class_counts,
                'shape': mask_array.shape
            }
        elif mode == 'RGB':
            # RGB mode: convert to class IDs first
            mask_rgb = np.array(mask_img, dtype=np.uint8)
            mask_array = convert_deepglobe_rgb_to_class_ids(mask_rgb).astype(np.int64)
            unique_vals = np.unique(mask_array)
            class_counts = {int(cls): int(np.sum(mask_array == cls)) for cls in unique_vals}
            
            # Also report unique RGB colors (sample up to 20 unique colors)
            unique_colors = set()
            h, w = mask_rgb.shape[:2]
            # Sample pixels to find unique colors (not all pixels for performance)
            sample_indices = random.sample(range(h * w), min(10000, h * w))
            for idx in sample_indices:
                r, c = idx // w, idx % w
                color = tuple(mask_rgb[r, c, :])
                unique_colors.add(color)
                if len(unique_colors) >= 20:
                    break
            
            return {
                'mode': mode,
                'unique_class_ids': sorted(unique_vals.tolist()),
                'class_counts': class_counts,
                'unique_colors_sample': sorted(list(unique_colors))[:10],  # First 10 colors
                'shape': mask_array.shape
            }
        elif mode == 'L':
            # Grayscale mode
            mask_array = np.array(mask_img, dtype=np.int64)
            unique_vals = np.unique(mask_array)
            class_counts = {int(cls): int(np.sum(mask_array == cls)) for cls in unique_vals}
            return {
                'mode': mode,
                'unique_values': sorted(unique_vals.tolist()),
                'class_counts': class_counts,
                'shape': mask_array.shape
            }
        else:
            return {
                'mode': mode,
                'error': f'Unsupported mode: {mode}'
            }
    except Exception as e:
        return {
            'mode': 'ERROR',
            'error': str(e)
        }


def main():
    print("=" * 80)
    print("DeepGlobe Validation Mask Sanity Check")
    print("=" * 80)
    
    # Load validation split directly (bypass path assertions for diagnostic purposes)
    print("\n[Loading validation split...]")
    try:
        from configs.base_config import BASE_CONFIG
        import pandas as pd
        metadata_path = BASE_CONFIG['deepglobe_metadata']
        metadata_path = Path(metadata_path)
        df = pd.read_csv(metadata_path)
        df = df[df['dataset_origin'] == 'DeepGlobe']
        val_df = df[df['split'] == 'valid'].copy()
        print(f"Loaded {len(val_df)} validation samples")
        print(f"  [NOTE] Bypassing path validation for diagnostic purposes")
    except Exception as e:
        print(f"ERROR: Failed to load validation split: {e}")
        return 1
    
    # Sample 200 random masks
    num_samples = min(200, len(val_df))
    sample_indices = random.sample(range(len(val_df)), num_samples)
    sample_df = val_df.iloc[sample_indices]
    
    print(f"\n[Analyzing {num_samples} random validation masks...]")
    
    results = []
    mode_counts = {}
    all_unique_classes = set()
    
    for idx, (_, row) in enumerate(sample_df.iterrows()):
        mask_path = Path(row['mask_path'])
        
        if idx % 50 == 0:
            print(f"  Processing {idx}/{num_samples}...")
        
        result = analyze_mask(mask_path)
        result['mask_path'] = str(mask_path)
        results.append(result)
        
        # Count modes
        mode = result.get('mode', 'UNKNOWN')
        mode_counts[mode] = mode_counts.get(mode, 0) + 1
        
        # Collect unique classes
        if 'unique_values' in result:
            all_unique_classes.update(result['unique_values'])
        elif 'unique_class_ids' in result:
            all_unique_classes.update(result['unique_class_ids'])
    
    # Print summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    print(f"\nPIL Mode Distribution:")
    for mode, count in sorted(mode_counts.items()):
        print(f"  {mode}: {count}/{num_samples} ({count*100/num_samples:.1f}%)")
    
    print(f"\nAll Unique Class IDs Found: {sorted(all_unique_classes)}")
    print(f"Expected classes: [0, 1, 2, 3, 4, 5, 6]")
    
    # Aggregate class counts across all masks
    total_class_counts = {}
    for result in results:
        if 'class_counts' in result:
            for cls, count in result['class_counts'].items():
                total_class_counts[cls] = total_class_counts.get(cls, 0) + count
    
    if total_class_counts:
        print(f"\nAggregated Pixel Counts per Class (across all {num_samples} masks):")
        for cls in sorted(total_class_counts.keys()):
            count = total_class_counts[cls]
            print(f"  Class {cls}: {count:,} pixels")
    
    # Check for issues
    print("\n" + "=" * 80)
    print("ISSUES DETECTED")
    print("=" * 80)
    
    issues = []
    
    # Check if all masks have multiple classes
    masks_with_single_class = sum(1 for r in results if 'class_counts' in r and len(r['class_counts']) <= 1)
    if masks_with_single_class > 0:
        issues.append(f"{masks_with_single_class}/{num_samples} masks have only 1 class")
    
    # Check if any masks are missing class 1 (Agriculture)
    masks_without_class1 = sum(1 for r in results if 'class_counts' in r and 1 not in r['class_counts'])
    if masks_without_class1 == num_samples:
        issues.append(f"WARNING: {masks_without_class1}/{num_samples} masks don't contain class 1 (Agriculture)")
    
    # Check if all masks only have class 1
    masks_only_class1 = sum(1 for r in results if 'class_counts' in r and set(r['class_counts'].keys()) == {1})
    if masks_only_class1 > num_samples * 0.5:
        issues.append(f"WARNING: {masks_only_class1}/{num_samples} masks contain ONLY class 1")
    
    # Check for errors
    error_count = sum(1 for r in results if 'error' in r)
    if error_count > 0:
        issues.append(f"ERROR: {error_count} masks failed to load")
        print("\nFailed masks:")
        for r in results:
            if 'error' in r:
                print(f"  {r['mask_path']}: {r['error']}")
    
    if issues:
        for issue in issues:
            print(f"  WARNING: {issue}")
    else:
        print("  OK: No major issues detected")
    
    # Print sample results
    print("\n" + "=" * 80)
    print("SAMPLE RESULTS (first 5 masks)")
    print("=" * 80)
    for i, result in enumerate(results[:5]):
        print(f"\nMask {i+1}: {Path(result['mask_path']).name}")
        print(f"  Mode: {result.get('mode', 'N/A')}")
        if 'unique_values' in result:
            print(f"  Unique values: {result['unique_values']}")
        if 'unique_class_ids' in result:
            print(f"  Unique class IDs: {result['unique_class_ids']}")
        if 'class_counts' in result:
            print(f"  Class counts: {result['class_counts']}")
        if 'error' in result:
            print(f"  ERROR: {result['error']}")
    
    print("\n" + "=" * 80)
    print("Done!")
    print("=" * 80)
    
    return 0 if error_count == 0 else 1


if __name__ == "__main__":
    random.seed(42)  # For reproducibility
    sys.exit(main())
