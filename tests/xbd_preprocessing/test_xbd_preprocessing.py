#tesst_xbd_preprocessing.py
"""
Test script for xBD preprocessing pipeline.

Processes 5 pre/post disaster image pairs and validates the conversion.
"""

import os
import sys
from pathlib import Path
import numpy as np
import cv2

# Add project root to path (go up two levels from tests/xbd_preprocessing/)
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.data.preprocessing.preprocess_xbd import (
    process_xbd_image_pair,
    find_xbd_image_pairs,
    rasterize_xbd_mask,
    XBD_CLASS_NAMES
)


def validate_patch_output(output_dir: str, metadata: list):
    """
    Validate the output patches to ensure they were created correctly.
    
    Args:
        output_dir: Output directory path
        metadata: List of metadata dictionaries from process_xbd_image_pair
        
    Returns:
        Dictionary with validation results
    """
    results = {
        'total_patches': len(metadata),
        'valid_patches': 0,
        'invalid_patches': 0,
        'patch_sizes': [],
        'class_distributions': [],
        'errors': []
    }
    
    for patch_info in metadata:
        img_path = patch_info['image_path']
        mask_path = patch_info['mask_path']
        
        # Check if files exist
        if not os.path.exists(img_path):
            results['errors'].append(f"Image patch not found: {img_path}")
            results['invalid_patches'] += 1
            continue
            
        if not os.path.exists(mask_path):
            results['errors'].append(f"Mask patch not found: {mask_path}")
            results['invalid_patches'] += 1
            continue
        
        # Load and validate patches
        try:
            # Handle .npz files (6-channel images) or .png files
            if img_path.endswith('.npz'):
                img_data = np.load(img_path)
                img_patch = img_data['image']
                # Check if it's 6-channel
                if len(img_patch.shape) == 3 and img_patch.shape[2] == 6:
                    # For validation, we'll check the post image (last 3 channels)
                    img_patch = img_patch[:, :, 3:6]
                img_data.close()
            else:
                img_patch = cv2.imread(img_path)
                if img_patch is not None:
                    img_patch = cv2.cvtColor(img_patch, cv2.COLOR_BGR2RGB)
            
            mask_patch = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
            # Check dimensions
            if img_patch is None or mask_patch is None:
                results['errors'].append(f"Failed to load patch: {img_path}")
                results['invalid_patches'] += 1
                continue
            
            h_img, w_img = img_patch.shape[:2]
            h_mask, w_mask = mask_patch.shape
            
            # Validate patch size
            if h_img != 512 or w_img != 512:
                results['errors'].append(
                    f"Invalid image patch size: {h_img}x{w_img} (expected 512x512)"
                )
                results['invalid_patches'] += 1
                continue
            
            if h_mask != 512 or w_mask != 512:
                results['errors'].append(
                    f"Invalid mask patch size: {h_mask}x{w_mask} (expected 512x512)"
                )
                results['invalid_patches'] += 1
                continue
            
            # Validate mask contains only valid class IDs [0-4]
            unique_classes = np.unique(mask_patch)
            if not all(c in range(5) for c in unique_classes):
                invalid_classes = [c for c in unique_classes if c not in range(5)]
                results['errors'].append(
                    f"Invalid class IDs in mask: {invalid_classes}"
                )
                results['invalid_patches'] += 1
                continue
            
            # Collect statistics
            results['valid_patches'] += 1
            results['patch_sizes'].append((h_img, w_img))
            
            # Calculate class distribution
            class_counts = {}
            for class_id in range(5):
                count = np.sum(mask_patch == class_id)
                class_counts[class_id] = count
            results['class_distributions'].append(class_counts)
            
        except Exception as e:
            results['errors'].append(f"Error validating {img_path}: {str(e)}")
            results['invalid_patches'] += 1
    
    return results


def main():
    """Main test function."""
    print("=" * 60)
    print("xBD Preprocessing Test - Processing 5 Image Pairs")
    print("=" * 60)
    
    # Set up paths
    project_root = Path(__file__).parent.parent.parent
    xbd_data_dir = project_root / "data" / "raw" / "xBD Dataset" / "xbd"
    output_base = project_root / "data" / "processed" / "xbd_test"
    
    if not xbd_data_dir.exists():
        print(f"Error: xBD data directory not found: {xbd_data_dir}")
        return
    
    # Try to find pairs in tier1 first, then tier3, then hold
    pairs = []
    for tier in ["tier1", "tier3", "hold"]:
        tier_pairs = find_xbd_image_pairs(xbd_data_dir, tier=tier)
        pairs.extend(tier_pairs[:5])  # Take up to 5 from each tier
        if len(pairs) >= 5:
            pairs = pairs[:5]
            break
    
    if not pairs:
        print("Error: No pre/post disaster image pairs found!")
        print(f"   Searched in: {xbd_data_dir}")
        return
    
    print(f"\n1. Finding pre/post disaster image pairs...")
    print(f"   Found {len(pairs)} image pairs:")
    for pre_path, post_path, json_path in pairs:
        pre_name = Path(pre_path).name
        post_name = Path(post_path).name
        print(f"   - {pre_name} <-> {post_name}")
    
    # Process each pair
    print(f"\n2. Processing {len(pairs)} image pairs...")
    all_metadata = []
    
    for idx, (pre_path, post_path, json_path) in enumerate(pairs, 1):
        print(f"\n   Processing pair {idx}/{len(pairs)}: {Path(pre_path).stem}")
        
        # Extract unique ID from filename
        # Format: {disaster}_{id}_pre_disaster.png
        base_name = Path(pre_path).stem.replace("_pre_disaster", "")
        output_dir = output_base / base_name
        
        try:
            metadata = process_xbd_image_pair(
                pre_image_path=pre_path,
                post_image_path=post_path,
                post_json_path=json_path,
                output_dir=str(output_dir),
                patch_size=512,
                stride=484,
                image_mode="concatenate"
            )
            
            all_metadata.extend(metadata)
            print(f"      OK Extracted {len(metadata)} patches")
            print(f"      OK Saved to: {output_dir}")
            
        except Exception as e:
            print(f"      X Error processing {pre_path}: {str(e)}")
            import traceback
            traceback.print_exc()
    
    # Validate output
    print(f"\n3. Validating output patches...")
    validation_results = validate_patch_output(str(output_base), all_metadata)
    
    # Print results
    print(f"\n4. Validation Results:")
    print(f"   Total patches created: {validation_results['total_patches']}")
    print(f"   Valid patches: {validation_results['valid_patches']}")
    print(f"   Invalid patches: {validation_results['invalid_patches']}")
    
    if validation_results['errors']:
        print(f"\n   Errors found:")
        for error in validation_results['errors'][:10]:  # Show first 10 errors
            print(f"   - {error}")
        if len(validation_results['errors']) > 10:
            print(f"   ... and {len(validation_results['errors']) - 10} more errors")
    
    # Print class distribution statistics
    if validation_results['class_distributions']:
        print(f"\n5. Class Distribution Statistics (across all patches):")
        total_pixels = sum(
            sum(dist.values()) for dist in validation_results['class_distributions']
        )
        
        class_totals = {i: 0 for i in range(5)}
        for dist in validation_results['class_distributions']:
            for class_id, count in dist.items():
                class_totals[class_id] += count
        
        for class_id in range(5):
            count = class_totals[class_id]
            percentage = (count / total_pixels * 100) if total_pixels > 0 else 0
            class_name = XBD_CLASS_NAMES.get(class_id, f"Class {class_id}")
            print(f"   {class_id} ({class_name:20s}): {count:10,} pixels ({percentage:5.2f}%)")
    
    print("\n" + "=" * 60)
    if validation_results['invalid_patches'] == 0:
        print("SUCCESS: All patches validated successfully!")
    else:
        print(f"WARNING: Found {validation_results['invalid_patches']} invalid patches")
    print("=" * 60)


if __name__ == "__main__":
    main()

