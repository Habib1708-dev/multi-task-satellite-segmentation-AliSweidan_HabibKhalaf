#verify_conversion.py
"""
Detailed verification script to check if xBD conversion was successful.
"""

import cv2
import numpy as np
from pathlib import Path
import sys
import json

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
from src.data.preprocessing.preprocess_xbd import (
    rasterize_xbd_mask,
    parse_xbd_json,
    XBD_CLASS_NAMES,
    XBD_DAMAGE_MAP
)


def verify_json_parsing():
    """Verify that JSON files are correctly parsed."""
    print("=" * 70)
    print("VERIFICATION 1: JSON Parsing and Polygon Extraction")
    print("=" * 70)
    
    # Find a JSON file with building annotations
    project_root = Path(__file__).parent.parent.parent
    xbd_data_dir = project_root / "data" / "raw" / "xBD Dataset" / "xbd"
    
    # Try to find a JSON file with buildings
    json_files = []
    for tier in ["tier1", "tier3", "hold"]:
        tier_labels = xbd_data_dir / tier / "labels"
        if tier_labels.exists():
            json_files.extend(list(tier_labels.glob("*_post_disaster.json")))
            if json_files:
                break
    
    if not json_files:
        print("Error: No JSON files found!")
        return False
    
    # Test with first JSON file
    test_json = json_files[0]
    print(f"\nTesting with: {test_json.name}")
    
    try:
        # Parse JSON
        buildings = parse_xbd_json(str(test_json))
        
        print(f"\nParsed {len(buildings)} buildings from JSON")
        
        if len(buildings) == 0:
            print("  WARNING: No buildings found in JSON (may be empty)")
            return True  # Not an error, just empty
        
        # Check damage class distribution
        damage_counts = {i: 0 for i in range(5)}
        for uid, (coords, class_id) in buildings.items():
            damage_counts[class_id] += 1
            if coords.shape[0] < 3:
                print(f"  WARNING: Building {uid} has <3 vertices")
        
        print(f"\nDamage Class Distribution:")
        for class_id in range(5):
            count = damage_counts[class_id]
            if count > 0:
                class_name = XBD_CLASS_NAMES.get(class_id, f"Class {class_id}")
                print(f"  Class {class_id} ({class_name:20s}): {count:4d} buildings")
        
        print(f"\n  OK: JSON parsing successful")
        return True
        
    except Exception as e:
        print(f"  ERROR: Failed to parse JSON: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def verify_mask_rasterization():
    """Verify that masks are correctly rasterized from JSON."""
    print("\n" + "=" * 70)
    print("VERIFICATION 2: Mask Rasterization")
    print("=" * 70)
    
    # Find a JSON file with building annotations
    project_root = Path(__file__).parent.parent.parent
    xbd_data_dir = project_root / "data" / "raw" / "xBD Dataset" / "xbd"
    
    json_files = []
    for tier in ["tier1", "tier3", "hold"]:
        tier_labels = xbd_data_dir / tier / "labels"
        if tier_labels.exists():
            json_files.extend(list(tier_labels.glob("*_post_disaster.json")))
            if json_files:
                break
    
    if not json_files:
        print("Error: No JSON files found!")
        return False
    
    # Test with first JSON file that has buildings
    test_json = None
    for json_file in json_files:
        buildings = parse_xbd_json(str(json_file))
        if len(buildings) > 0:
            test_json = json_file
            break
    
    if test_json is None:
        print("  WARNING: No JSON files with buildings found (skipping rasterization test)")
        return True
    
    print(f"\nTesting with: {test_json.name}")
    
    try:
        # Rasterize mask
        mask = rasterize_xbd_mask(str(test_json), image_shape=(1024, 1024))
        
        print(f"\nRasterized mask shape: {mask.shape}")
        print(f"Mask dtype: {mask.dtype}")
        print(f"Class ID range: [{mask.min()}, {mask.max()}]")
        print(f"Unique class IDs: {sorted(np.unique(mask))}")
        
        # Validate mask contains only valid class IDs [0-4]
        unique_ids = np.unique(mask)
        invalid_ids = [id for id in unique_ids if id not in range(5)]
        
        if invalid_ids:
            print(f"  ERROR: Mask contains invalid class IDs: {invalid_ids}")
            return False
        
        # Check class distribution
        print(f"\nClass Distribution in Rasterized Mask:")
        total_pixels = mask.size
        for class_id in sorted(unique_ids):
            count = np.sum(mask == class_id)
            percentage = (count / total_pixels) * 100
            class_name = XBD_CLASS_NAMES.get(class_id, f"Class {class_id}")
            print(f"  Class {class_id} ({class_name:20s}): {count:10,} pixels ({percentage:5.2f}%)")
        
        print(f"\n  OK: Mask rasterization successful")
        return True
        
    except Exception as e:
        print(f"  ERROR: Failed to rasterize mask: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def verify_patch_extraction():
    """Verify that patches are correctly extracted and synchronized."""
    print("\n" + "=" * 70)
    print("VERIFICATION 3: Patch Extraction and Synchronization")
    print("=" * 70)
    
    # Find processed patches
    project_root = Path(__file__).parent.parent.parent
    patch_base = project_root / "data" / "processed" / "xbd_test"
    
    if not patch_base.exists():
        print("  WARNING: Test output directory not found. Run test_xbd_preprocessing.py first.")
        return False
    
    # Find first processed image pair
    image_dirs = [d for d in patch_base.iterdir() if d.is_dir()]
    if not image_dirs:
        print("  WARNING: No processed image pairs found.")
        return False
    
    test_dir = image_dirs[0]
    images_dir = test_dir / "images"
    masks_dir = test_dir / "masks"
    
    if not images_dir.exists() or not masks_dir.exists():
        print(f"  WARNING: Image or mask directory not found in {test_dir}")
        return False
    
    # Get patch files
    mask_files = sorted(masks_dir.glob("*.png"))
    if not mask_files:
        print(f"  WARNING: No mask patches found in {masks_dir}")
        return False
    
    print(f"\nTesting with: {test_dir.name}")
    print(f"Found {len(mask_files)} mask patches")
    
    # Test a few patches
    test_patches = mask_files[:3]  # Test first 3 patches
    
    all_correct = True
    for mask_file in test_patches:
        # Extract coordinates from filename
        # Format: {base}_patch_{y}_{x}.png
        coords_str = mask_file.stem.split('_patch_')[-1]
        y, x = map(int, coords_str.split('_'))
        
        # Load patch
        mask_patch = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
        
        if mask_patch is None:
            print(f"  ERROR: Failed to load mask patch: {mask_file.name}")
            all_correct = False
            continue
        
        # Check dimensions
        if mask_patch.shape != (512, 512):
            print(f"  ERROR: {mask_file.name} has wrong shape: {mask_patch.shape}")
            all_correct = False
            continue
        
        # Check class IDs
        unique_ids = np.unique(mask_patch)
        invalid_ids = [id for id in unique_ids if id not in range(5)]
        
        if invalid_ids:
            print(f"  ERROR: {mask_file.name} contains invalid class IDs: {invalid_ids}")
            all_correct = False
            continue
        
        # Check class distribution
        class_counts = {id: np.sum(mask_patch == id) for id in unique_ids}
        
        print(f"\n  Patch at ({y}, {x}):")
        print(f"    Shape: {mask_patch.shape}")
        print(f"    Class IDs: {sorted(unique_ids)}")
        print(f"    Class distribution: {class_counts}")
    
    if all_correct:
        print(f"\n  OK: Patch extraction and synchronization verified")
    
    return all_correct


def verify_patch_quality():
    """Verify patch quality and class ID validity."""
    print("\n" + "=" * 70)
    print("VERIFICATION 4: Patch Quality and Class ID Validity")
    print("=" * 70)
    
    project_root = Path(__file__).parent.parent.parent
    patch_base = project_root / "data" / "processed" / "xbd_test"
    
    if not patch_base.exists():
        print("  WARNING: Test output directory not found.")
        return False, []
    
    # Find all mask patches
    mask_files = []
    for image_dir in patch_base.iterdir():
        if image_dir.is_dir():
            masks_dir = image_dir / "masks"
            if masks_dir.exists():
                mask_files.extend(list(masks_dir.glob("*.png")))
    
    if not mask_files:
        print("  WARNING: No mask patches found.")
        return False, []
    
    print(f"\nChecking {len(mask_files)} mask patches...")
    
    all_valid = True
    invalid_patches = []
    
    for mask_file in mask_files:
        mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
        
        if mask is None:
            print(f"  ERROR: Failed to load {mask_file.name}")
            invalid_patches.append(mask_file.name)
            all_valid = False
            continue
        
        # Check dimensions
        if mask.shape != (512, 512):
            print(f"  ERROR: {mask_file.name} has wrong shape: {mask.shape}")
            invalid_patches.append(mask_file.name)
            all_valid = False
            continue
        
        # Check class IDs are valid [0-4]
        unique_ids = np.unique(mask)
        invalid_ids = [id for id in unique_ids if id not in range(5)]
        
        if invalid_ids:
            print(f"  ERROR: {mask_file.name} contains invalid class IDs: {invalid_ids}")
            invalid_patches.append(mask_file.name)
            all_valid = False
    
    if all_valid:
        print(f"  OK: All {len(mask_files)} patches have valid class IDs and dimensions")
    
    return all_valid, invalid_patches


def verify_mask_polygon_match():
    """Verify that saved mask patches match re-rasterized JSON polygons."""
    print("\n" + "=" * 70)
    print("VERIFICATION 5: Mask-Polygon Match (JSON vs Saved Patches)")
    print("=" * 70)
    
    project_root = Path(__file__).parent.parent.parent
    patch_base = project_root / "data" / "processed" / "xbd_test"
    xbd_data_dir = project_root / "data" / "raw" / "xBD Dataset" / "xbd"
    
    if not patch_base.exists():
        print("  WARNING: Test output directory not found.")
        return False
    
    # Find first processed image pair
    image_dirs = [d for d in patch_base.iterdir() if d.is_dir()]
    if not image_dirs:
        print("  WARNING: No processed image pairs found.")
        return False
    
    test_dir = image_dirs[0]
    images_dir = test_dir / "images"
    masks_dir = test_dir / "masks"
    
    if not images_dir.exists() or not masks_dir.exists():
        print(f"  WARNING: Image or mask directory not found in {test_dir}")
        return False
    
    # Extract base name from directory (e.g., "guatemala-volcano_00000000")
    base_name = test_dir.name
    
    # Find corresponding JSON file
    json_path = None
    for tier in ["tier1", "tier3", "hold"]:
        tier_labels = xbd_data_dir / tier / "labels"
        if tier_labels.exists():
            potential_json = tier_labels / f"{base_name}_post_disaster.json"
            if potential_json.exists():
                json_path = potential_json
                break
    
    if json_path is None or not json_path.exists():
        print(f"  WARNING: JSON file not found for {base_name}")
        return False
    
    print(f"\nTesting with: {base_name}")
    print(f"JSON file: {json_path.name}")
    
    try:
        # Re-rasterize full mask from JSON
        full_mask = rasterize_xbd_mask(str(json_path), image_shape=(1024, 1024))
        print(f"Re-rasterized full mask shape: {full_mask.shape}")
        print(f"Full mask class IDs: {sorted(np.unique(full_mask))}")
        
        # Get a few mask patches to test
        mask_files = sorted(masks_dir.glob("*.png"))[:5]  # Test first 5 patches
        
        if not mask_files:
            print("  WARNING: No mask patches found.")
            return False
        
        all_match = True
        total_exact_match = 0
        total_pixels = 0
        
        # Per-class IoU tracking
        class_ious = {i: {'intersection': 0, 'union': 0} for i in range(5)}
        
        for mask_file in mask_files:
            # Extract patch coordinates from filename
            # Format: {base}_patch_{y}_{x}.png
            coords_str = mask_file.stem.split('_patch_')[-1]
            y, x = map(int, coords_str.split('_'))
            
            # Load saved patch mask
            saved_patch = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
            
            if saved_patch is None:
                print(f"  ERROR: Failed to load {mask_file.name}")
                all_match = False
                continue
            
            # Extract same patch from re-rasterized full mask
            expected_patch = full_mask[y:y+512, x:x+512].copy()
            
            if expected_patch.shape != saved_patch.shape:
                print(f"  ERROR: Shape mismatch for {mask_file.name}")
                print(f"    Expected: {expected_patch.shape}, Got: {saved_patch.shape}")
                all_match = False
                continue
            
            # Compute exact match
            exact_match = np.array_equal(saved_patch, expected_patch)
            match_pixels = np.sum(saved_patch == expected_patch)
            total_patch_pixels = saved_patch.size
            match_percentage = (match_pixels / total_patch_pixels) * 100
            
            total_exact_match += match_pixels
            total_pixels += total_patch_pixels
            
            # Compute IoU per class
            patch_ious = {}
            for class_id in range(5):
                saved_class = (saved_patch == class_id)
                expected_class = (expected_patch == class_id)
                
                intersection = np.sum(saved_class & expected_class)
                union = np.sum(saved_class | expected_class)
                
                if union > 0:
                    iou = intersection / union
                    patch_ious[class_id] = iou
                    
                    # Accumulate for overall IoU
                    class_ious[class_id]['intersection'] += intersection
                    class_ious[class_id]['union'] += union
                else:
                    patch_ious[class_id] = 1.0 if intersection == 0 else 0.0
            
            # Print results for this patch
            print(f"\n  Patch at ({y}, {x}):")
            print(f"    Exact match: {exact_match} ({match_percentage:.2f}% pixels)")
            
            if not exact_match:
                # Show differences
                diff_mask = (saved_patch != expected_patch)
                num_diffs = np.sum(diff_mask)
                print(f"    Differences: {num_diffs} pixels ({100 - match_percentage:.2f}%)")
                
                # Show which classes differ
                saved_classes = sorted(np.unique(saved_patch))
                expected_classes = sorted(np.unique(expected_patch))
                if saved_classes != expected_classes:
                    print(f"    Saved classes: {saved_classes}")
                    print(f"    Expected classes: {expected_classes}")
                
                # Show IoU per class
                print(f"    Per-class IoU:")
                for class_id in range(5):
                    if class_id in patch_ious:
                        iou = patch_ious[class_id]
                        class_name = XBD_CLASS_NAMES.get(class_id, f"Class {class_id}")
                        print(f"      {class_id} ({class_name:20s}): {iou:.4f}")
            
            if not exact_match:
                all_match = False
        
        # Print overall statistics
        overall_match_percentage = (total_exact_match / total_pixels * 100) if total_pixels > 0 else 0
        print(f"\n  Overall Statistics:")
        print(f"    Total pixels checked: {total_pixels:,}")
        print(f"    Exact matches: {total_exact_match:,} ({overall_match_percentage:.2f}%)")
        
        # Print overall IoU per class
        print(f"\n    Overall Per-Class IoU:")
        for class_id in range(5):
            intersection = class_ious[class_id]['intersection']
            union = class_ious[class_id]['union']
            if union > 0:
                iou = intersection / union
                class_name = XBD_CLASS_NAMES.get(class_id, f"Class {class_id}")
                print(f"      {class_id} ({class_name:20s}): {iou:.4f} (I={intersection:,}, U={union:,})")
        
        if all_match:
            print(f"\n  OK: All patches match re-rasterized JSON polygons exactly!")
        else:
            print(f"\n  WARNING: Some patches do not match exactly (see details above)")
        
        return all_match
        
    except Exception as e:
        print(f"  ERROR: Failed to verify mask-polygon match: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def verify_image_pair_synchronization():
    """Verify that pre/post images and masks are properly synchronized."""
    print("\n" + "=" * 70)
    print("VERIFICATION 6: Image Pair Synchronization")
    print("=" * 70)
    
    project_root = Path(__file__).parent.parent.parent
    patch_base = project_root / "data" / "processed" / "xbd_test"
    
    if not patch_base.exists():
        print("  WARNING: Test output directory not found.")
        return False
    
    # Find first processed image pair
    image_dirs = [d for d in patch_base.iterdir() if d.is_dir()]
    if not image_dirs:
        print("  WARNING: No processed image pairs found.")
        return False
    
    test_dir = image_dirs[0]
    images_dir = test_dir / "images"
    masks_dir = test_dir / "masks"
    
    # Get corresponding image and mask patches
    mask_files = sorted(masks_dir.glob("*.png"))
    if not mask_files:
        print("  WARNING: No mask patches found.")
        return False
    
    # Check if corresponding image patches exist
    all_synced = True
    for mask_file in mask_files[:5]:  # Check first 5
        # Find corresponding image patch
        # Could be .npz (6-channel) or .png
        base_name = mask_file.stem
        img_npz = images_dir / f"{base_name}.npz"
        img_png = images_dir / f"{base_name}.png"
        img_post_png = images_dir / f"{base_name}_post.png"
        
        if not (img_npz.exists() or img_png.exists() or img_post_png.exists()):
            print(f"  WARNING: No corresponding image patch for {mask_file.name}")
            all_synced = False
        else:
            print(f"  OK: Found synchronized pair for {mask_file.name}")
    
    if all_synced:
        print(f"\n  OK: Image-mask synchronization verified")
    
    return all_synced


def main():
    """Run all verification checks."""
    print("\n")
    print("=" * 70)
    print("xBD CONVERSION VERIFICATION")
    print("=" * 70)
    
    results = {}
    
    # Verification 1: JSON parsing
    results['json_parsing'] = verify_json_parsing()
    
    # Verification 2: Mask rasterization
    results['mask_rasterization'] = verify_mask_rasterization()
    
    # Verification 3: Patch extraction
    results['patch_extraction'] = verify_patch_extraction()
    
    # Verification 4: Patch quality
    results['patch_quality'], invalid_patches = verify_patch_quality()
    
    # Verification 5: Mask-polygon match
    results['mask_polygon_match'] = verify_mask_polygon_match()
    
    # Verification 6: Image pair synchronization
    results['synchronization'] = verify_image_pair_synchronization()
    
    # Summary
    print("\n" + "=" * 70)
    print("VERIFICATION SUMMARY")
    print("=" * 70)
    print(f"JSON Parsing:              {'PASS' if results['json_parsing'] else 'FAIL'}")
    print(f"Mask Rasterization:        {'PASS' if results['mask_rasterization'] else 'FAIL'}")
    print(f"Patch Extraction & Sync:  {'PASS' if results['patch_extraction'] else 'FAIL'}")
    print(f"Patch Quality & Validity: {'PASS' if results['patch_quality'] else 'FAIL'}")
    print(f"Mask-Polygon Match:        {'PASS' if results['mask_polygon_match'] else 'FAIL'}")
    print(f"Image Pair Synchronization: {'PASS' if results['synchronization'] else 'FAIL'}")
    
    if all(results.values()):
        print("\n" + "=" * 70)
        print("SUCCESS: All verifications passed!")
        print("=" * 70)
    else:
        print("\n" + "=" * 70)
        print("WARNING: Some verifications failed. Please review above.")
        print("=" * 70)
    
    return all(results.values())


if __name__ == "__main__":
    main()

