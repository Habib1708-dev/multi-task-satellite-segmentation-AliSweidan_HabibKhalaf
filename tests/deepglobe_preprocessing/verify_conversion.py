"""
Detailed verification script to check if DeepGlobe conversion was successful.
"""

import cv2
import numpy as np
from pathlib import Path
import sys

# Add project root to path (go up two levels from tests/deepglobe_preprocessing/)
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
from src.data.preprocessing.preprocess_deepglobe import convert_deepglobe_rgb_to_class_ids, DEEPGLOBE_CLASS_NAMES


def verify_rgb_to_class_conversion():
    """Verify that RGB masks are correctly converted to class IDs."""
    print("=" * 70)
    print("VERIFICATION 1: RGB to Class ID Conversion")
    print("=" * 70)
    
    # Load an original RGB mask (go up two levels from tests/deepglobe_preprocessing/)
    project_root = Path(__file__).parent.parent.parent
    original_mask_path = project_root / "data" / "raw" / "DeepGlobe Dataset" / "train" / "100694_mask.png"
    if not original_mask_path.exists():
        print(f"Error: Original mask not found: {original_mask_path}")
        return False
    
    mask_rgb = cv2.imread(str(original_mask_path))
    mask_rgb = cv2.cvtColor(mask_rgb, cv2.COLOR_BGR2RGB)
    
    print(f"\nOriginal RGB mask shape: {mask_rgb.shape}")
    print(f"RGB value range: [{mask_rgb.min()}, {mask_rgb.max()}]")
    
    # Convert to class IDs
    mask_class_ids = convert_deepglobe_rgb_to_class_ids(mask_rgb)
    
    print(f"\nConverted class mask shape: {mask_class_ids.shape}")
    print(f"Class ID range: [{mask_class_ids.min()}, {mask_class_ids.max()}]")
    print(f"Unique class IDs: {sorted(np.unique(mask_class_ids))}")
    
    # Check class distribution
    print(f"\nClass Distribution in Original Mask:")
    for class_id in sorted(np.unique(mask_class_ids)):
        count = np.sum(mask_class_ids == class_id)
        percentage = (count / mask_class_ids.size) * 100
        print(f"  Class {class_id} ({DEEPGLOBE_CLASS_NAMES[class_id]:12s}): {count:10,} pixels ({percentage:5.2f}%)")
    
    # Verify specific RGB colors are mapped correctly
    print(f"\nVerifying RGB Color Mappings:")
    test_colors = [
        ((0, 255, 255), 0, "Urban"),
        ((255, 255, 0), 1, "Agriculture"),
        ((0, 255, 0), 3, "Forest"),
        ((0, 0, 255), 4, "Water"),
        ((255, 255, 255), 5, "Barren"),
        ((0, 0, 0), 6, "Unknown/Void"),
    ]
    
    all_correct = True
    for (r, g, b), expected_id, name in test_colors:
        # Find pixels with this RGB color
        mask = (mask_rgb[:, :, 0] == r) & (mask_rgb[:, :, 1] == g) & (mask_rgb[:, :, 2] == b)
        if np.any(mask):
            actual_ids = mask_class_ids[mask]
            if np.all(actual_ids == expected_id):
                print(f"  OK: {name:12s} RGB({r:3d},{g:3d},{b:3d}) -> Class {expected_id}")
            else:
                print(f"  ERROR: {name:12s} RGB({r:3d},{g:3d},{b:3d}) -> Expected {expected_id}, got {np.unique(actual_ids)}")
                all_correct = False
    
    return all_correct


def verify_patch_extraction():
    """Verify that patches are correctly extracted and match the original."""
    print("\n" + "=" * 70)
    print("VERIFICATION 2: Patch Extraction and Synchronization")
    print("=" * 70)
    
    # Load original image and mask (go up two levels from tests/deepglobe_preprocessing/)
    project_root = Path(__file__).parent.parent.parent
    img_path = project_root / "data" / "raw" / "DeepGlobe Dataset" / "train" / "100694_sat.jpg"
    mask_path = project_root / "data" / "raw" / "DeepGlobe Dataset" / "train" / "100694_mask.png"
    
    original_img = cv2.imread(str(img_path))
    original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    
    original_mask_rgb = cv2.imread(str(mask_path))
    original_mask_rgb = cv2.cvtColor(original_mask_rgb, cv2.COLOR_BGR2RGB)
    original_mask_class = convert_deepglobe_rgb_to_class_ids(original_mask_rgb)
    
    print(f"\nOriginal image shape: {original_img.shape}")
    print(f"Original mask shape: {original_mask_class.shape}")
    
    # Load a few patches and verify they match
    project_root = Path(__file__).parent.parent.parent
    patch_dir = project_root / "data" / "processed" / "deepglobe_test" / "100694"
    
    # Test patches at different positions
    test_patches = [
        (0, 0, "top-left"),
        (484, 484, "center"),
        (1936, 1936, "bottom-right"),
    ]
    
    all_correct = True
    for y, x, position in test_patches:
        patch_img_path = patch_dir / "images" / f"100694_sat_patch_{y}_{x}.png"
        patch_mask_path = patch_dir / "masks" / f"100694_sat_patch_{y}_{x}.png"
        
        if not patch_img_path.exists() or not patch_mask_path.exists():
            print(f"\n  ERROR: Patch files not found for position ({y}, {x})")
            all_correct = False
            continue
        
        # Load patches
        patch_img = cv2.imread(str(patch_img_path))
        patch_img = cv2.cvtColor(patch_img, cv2.COLOR_BGR2RGB)
        patch_mask = cv2.imread(str(patch_mask_path), cv2.IMREAD_GRAYSCALE)
        
        # Extract corresponding region from original
        original_patch_img = original_img[y:y+512, x:x+512, :]
        original_patch_mask = original_mask_class[y:y+512, x:x+512]
        
        # Verify image patch matches
        img_match = np.array_equal(patch_img, original_patch_img)
        
        # Verify mask patch matches
        mask_match = np.array_equal(patch_mask, original_patch_mask)
        
        print(f"\n  Patch at ({y}, {x}) - {position}:")
        print(f"    Image patch shape: {patch_img.shape}, Match: {img_match}")
        print(f"    Mask patch shape: {patch_mask.shape}, Match: {mask_match}")
        print(f"    Mask class IDs: {sorted(np.unique(patch_mask))}")
        
        if not img_match:
            print(f"    WARNING: Image patch does not match original!")
            all_correct = False
        if not mask_match:
            print(f"    WARNING: Mask patch does not match original!")
            all_correct = False
    
    return all_correct


def verify_patch_quality():
    """Verify patch quality and class ID validity."""
    print("\n" + "=" * 70)
    print("VERIFICATION 3: Patch Quality and Class ID Validity")
    print("=" * 70)
    
    project_root = Path(__file__).parent.parent.parent
    patch_dir = project_root / "data" / "processed" / "deepglobe_test" / "100694" / "masks"
    mask_files = list(patch_dir.glob("*.png"))
    
    print(f"\nChecking {len(mask_files)} mask patches...")
    
    all_valid = True
    invalid_patches = []
    
    for mask_file in mask_files:
        mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
        
        # Check dimensions
        if mask.shape != (512, 512):
            print(f"  ERROR: {mask_file.name} has wrong shape: {mask.shape}")
            invalid_patches.append(mask_file.name)
            all_valid = False
            continue
        
        # Check class IDs are valid [0-6]
        unique_ids = np.unique(mask)
        invalid_ids = [id for id in unique_ids if id not in range(7)]
        
        if invalid_ids:
            print(f"  ERROR: {mask_file.name} contains invalid class IDs: {invalid_ids}")
            invalid_patches.append(mask_file.name)
            all_valid = False
        else:
            # Check for reasonable class distribution (not all one class unless it's valid)
            class_counts = {id: np.sum(mask == id) for id in unique_ids}
            total_pixels = 512 * 512
            
            # Check if patch is mostly unknown (>90%)
            if 6 in class_counts:
                unknown_ratio = class_counts[6] / total_pixels
                if unknown_ratio > 0.9:
                    print(f"  WARNING: {mask_file.name} has >90% Unknown pixels ({unknown_ratio*100:.1f}%)")
                    # This should have been filtered, but let's check
    
    if all_valid:
        print(f"  OK: All {len(mask_files)} patches have valid class IDs and dimensions")
    
    return all_valid, invalid_patches


def main():
    """Run all verification checks."""
    print("\n")
    print("=" * 70)
    print("DEEPGLOBE CONVERSION VERIFICATION")
    print("=" * 70)
    
    results = {}
    
    # Verification 1: RGB to Class ID conversion
    results['rgb_conversion'] = verify_rgb_to_class_conversion()
    
    # Verification 2: Patch extraction
    results['patch_extraction'] = verify_patch_extraction()
    
    # Verification 3: Patch quality
    results['patch_quality'], invalid_patches = verify_patch_quality()
    
    # Summary
    print("\n" + "=" * 70)
    print("VERIFICATION SUMMARY")
    print("=" * 70)
    print(f"RGB to Class ID Conversion: {'PASS' if results['rgb_conversion'] else 'FAIL'}")
    print(f"Patch Extraction & Sync:    {'PASS' if results['patch_extraction'] else 'FAIL'}")
    print(f"Patch Quality & Validity:    {'PASS' if results['patch_quality'] else 'FAIL'}")
    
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

