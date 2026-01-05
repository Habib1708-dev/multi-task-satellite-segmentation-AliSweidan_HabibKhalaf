"""
Test script for DeepGlobe preprocessing pipeline.

Processes 5 image-mask pairs and validates the conversion.
"""

import os
import sys
from pathlib import Path
import numpy as np
import cv2

# Add project root to path (go up two levels from tests/deepglobe_preprocessing/)
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.data.preprocessing.preprocess_deepglobe import (
    tile_deepglobe_image_pair,
    convert_deepglobe_rgb_to_class_ids,
    validate_deepglobe_mask
)


def find_image_mask_pairs(data_dir: str, num_pairs: int = 5):
    """
    Find image-mask pairs in the DeepGlobe dataset.
    
    Args:
        data_dir: Path to the train directory
        num_pairs: Number of pairs to find
        
    Returns:
        List of tuples: [(image_path, mask_path), ...]
    """
    data_path = Path(data_dir)
    image_files = sorted(data_path.glob("*_sat.jpg"))
    
    pairs = []
    for img_path in image_files[:num_pairs]:
        # Extract ID from image filename (e.g., "100694_sat.jpg" -> "100694")
        img_id = img_path.stem.replace("_sat", "")
        mask_path = data_path / f"{img_id}_mask.png"
        
        if mask_path.exists():
            pairs.append((str(img_path), str(mask_path)))
        else:
            print(f"Warning: Mask not found for {img_path.name}")
    
    return pairs


def validate_patch_output(output_dir: str, metadata: list):
    """
    Validate the output patches to ensure they were created correctly.
    
    Args:
        output_dir: Output directory path
        metadata: List of metadata dictionaries from tile_deepglobe_image_pair
        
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
            img_patch = cv2.imread(img_path)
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
            
            # Validate mask contains only valid class IDs [0-6]
            unique_classes = np.unique(mask_patch)
            if not all(c in range(7) for c in unique_classes):
                invalid_classes = [c for c in unique_classes if c not in range(7)]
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
            for class_id in range(7):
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
    print("DeepGlobe Preprocessing Test - Processing 5 Images")
    print("=" * 60)
    
    # Set up paths (go up two levels from tests/deepglobe_preprocessing/ to project root)
    project_root = Path(__file__).parent.parent.parent
    train_dir = project_root / "data" / "raw" / "DeepGlobe Dataset" / "train"
    output_base = project_root / "data" / "processed" / "deepglobe_test"
    
    if not train_dir.exists():
        print(f"Error: Training data directory not found: {train_dir}")
        return
    
    # Find image-mask pairs
    print(f"\n1. Finding image-mask pairs in: {train_dir}")
    pairs = find_image_mask_pairs(str(train_dir), num_pairs=5)
    
    if not pairs:
        print("Error: No image-mask pairs found!")
        return
    
    print(f"   Found {len(pairs)} image-mask pairs:")
    for img_path, mask_path in pairs:
        print(f"   - {Path(img_path).name} <-> {Path(mask_path).name}")
    
    # Process each pair
    print(f"\n2. Processing {len(pairs)} image-mask pairs...")
    all_metadata = []
    
    for idx, (img_path, mask_path) in enumerate(pairs, 1):
        print(f"\n   Processing pair {idx}/{len(pairs)}: {Path(img_path).stem}")
        
        # Create output directory for this image
        img_id = Path(img_path).stem.replace("_sat", "")
        output_dir = output_base / img_id
        
        try:
            metadata = tile_deepglobe_image_pair(
                image_path=img_path,
                mask_rgb_path=mask_path,
                output_dir=str(output_dir),
                patch_size=512,
                stride=484,
                filter_unknown=True,
                filter_unknown_threshold=0.9
            )
            
            all_metadata.extend(metadata)
            print(f"      OK Extracted {len(metadata)} patches")
            print(f"      OK Saved to: {output_dir}")
            
        except Exception as e:
            print(f"      X Error processing {img_path}: {str(e)}")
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
        
        class_names = {
            0: "Urban", 1: "Agriculture", 2: "Range", 3: "Forest",
            4: "Water", 5: "Barren", 6: "Unknown/Void"
        }
        
        class_totals = {i: 0 for i in range(7)}
        for dist in validation_results['class_distributions']:
            for class_id, count in dist.items():
                class_totals[class_id] += count
        
        for class_id in range(7):
            count = class_totals[class_id]
            percentage = (count / total_pixels * 100) if total_pixels > 0 else 0
            print(f"   {class_id} ({class_names[class_id]:12s}): {count:10,} pixels ({percentage:5.2f}%)")
    
    print("\n" + "=" * 60)
    if validation_results['invalid_patches'] == 0:
        print("SUCCESS: All patches validated successfully!")
    else:
        print(f"WARNING: Found {validation_results['invalid_patches']} invalid patches")
    print("=" * 60)


if __name__ == "__main__":
    main()

