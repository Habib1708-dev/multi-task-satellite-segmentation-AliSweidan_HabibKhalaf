# src/data/smoke_test_dataloading.py
"""
Smoke test for end-to-end dataloading pipeline.

This script tests:
- Loading samples from metadata splits
- Applying training transforms
- Verifying shapes, dtypes, and class ranges
- Printing summary statistics

No model inference is performed - this is purely a data pipeline test.
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.data.indexing.splits import get_deepglobe_split, get_xbd_split
from src.data.transforms.transforms import get_train_transforms


def load_deepglobe_image(image_path: Path) -> np.ndarray:
    """Load DeepGlobe PNG image (3-channel RGB).
    
    Args:
        image_path: Path to PNG image file
    
    Returns:
        Image array [H, W, 3] in uint8 format (0-255)
    """
    img = Image.open(image_path).convert('RGB')
    return np.array(img)


def load_xbd_image(image_path: Path) -> np.ndarray:
    """Load xBD NPZ image (6-channel: pre+post RGB).
    
    Args:
        image_path: Path to NPZ image file
    
    Returns:
        Image array [H, W, 6] in uint8 format (0-255)
    """
    data = np.load(image_path)
    # NPZ files typically have a single key, or we can use 'arr_0' or check keys
    if 'image' in data:
        img = data['image']
    elif 'arr_0' in data:
        img = data['arr_0']
    else:
        # Get first array in the NPZ file
        keys = list(data.keys())
        if len(keys) > 0:
            img = data[keys[0]]
        else:
            raise ValueError(f"No valid array found in NPZ file: {image_path}")
    
    # Ensure shape is [H, W, 6] or [6, H, W] (handle both)
    if img.ndim == 2:
        raise ValueError(f"Expected 3D array, got 2D with shape {img.shape}: {image_path}")
    
    # Handle channel-first format [6, H, W]
    if img.ndim == 3 and img.shape[0] == 6:
        img = np.transpose(img, (1, 2, 0))  # Convert to [H, W, 6]
    
    # Ensure shape is [H, W, 6]
    if img.ndim != 3 or img.shape[2] != 6:
        raise ValueError(
            f"Expected shape [H, W, 6] or [6, H, W], got {img.shape}: {image_path}"
        )
    
    return img.astype(np.uint8)


def load_mask(mask_path: Path) -> np.ndarray:
    """Load segmentation mask (single channel PNG).
    
    Args:
        mask_path: Path to PNG mask file
    
    Returns:
        Mask array [H, W] in uint8 format
    """
    mask = Image.open(mask_path)
    # Convert to grayscale if needed
    if mask.mode != 'L':
        mask = mask.convert('L')
    return np.array(mask)


def test_deepglobe_samples(
    num_samples: int = 8,
    split_name: str = 'train'
) -> Dict:
    """Test DeepGlobe dataloading pipeline.
    
    Args:
        num_samples: Number of samples to test
        split_name: Split name ('train', 'valid', 'test')
    
    Returns:
        Dictionary with test results and statistics
    """
    print(f"\n{'='*70}")
    print(f"Testing DeepGlobe {split_name} split (N={num_samples})")
    print(f"{'='*70}")
    
    # Get sample list from metadata
    df = get_deepglobe_split(split_name)
    if len(df) == 0:
        raise ValueError(f"No samples found in DeepGlobe {split_name} split")
    
    # Sample N rows
    num_samples = min(num_samples, len(df))
    sample_df = df.sample(n=num_samples, random_state=42)
    
    # Get transforms
    transforms = get_train_transforms('Land_Cover')
    
    # Statistics
    all_image_stats = []
    all_mask_values = []
    errors = []
    
    for idx, row in sample_df.iterrows():
        try:
            image_path = Path(row['file_path'])
            mask_path = Path(row['mask_path'])
            
            # Load raw data
            image = load_deepglobe_image(image_path)
            mask = load_mask(mask_path)
            
            # Apply transforms (Albumentations expects numpy arrays)
            transformed = transforms(image=image, mask=mask)
            image_tensor = transformed['image']  # [3, H, W] float32
            mask_tensor = transformed['mask']    # [H, W] int64
            
            # Assert shapes
            assert image_tensor.shape == (3, 512, 512), \
                f"Expected image shape [3, 512, 512], got {image_tensor.shape}"
            assert mask_tensor.shape == (512, 512), \
                f"Expected mask shape [512, 512], got {mask_tensor.shape}"
            
            # Assert dtypes
            assert image_tensor.dtype == torch.float32, \
                f"Expected image dtype float32, got {image_tensor.dtype}"
            assert mask_tensor.dtype == torch.int64, \
                f"Expected mask dtype int64, got {mask_tensor.dtype}"
            
            # Verify class ranges
            mask_values = mask_tensor.unique().cpu().numpy()
            invalid_values = mask_values[(mask_values < 0) | (mask_values > 6)]
            assert len(invalid_values) == 0, \
                f"Mask contains invalid values: {invalid_values}"
            
            # Collect statistics
            all_image_stats.append({
                'min': image_tensor.min().item(),
                'max': image_tensor.max().item(),
                'mean': image_tensor.mean().item(),
            })
            all_mask_values.extend(mask_values.tolist())
            
            print(f"  [OK] Sample {len(all_image_stats)}: {image_path.name}")
            
        except Exception as e:
            error_msg = f"Error processing {row.get('file_path', 'unknown')}: {e}"
            errors.append(error_msg)
            print(f"  [ERROR] {error_msg}")
    
    # Summary statistics
    if all_image_stats:
        image_min = min(s['min'] for s in all_image_stats)
        image_max = max(s['max'] for s in all_image_stats)
        image_mean = np.mean([s['mean'] for s in all_image_stats])
        
        unique_mask_values = sorted(set(all_mask_values))
        mask_value_counts = {val: all_mask_values.count(val) for val in unique_mask_values}
        
        # Check if class 6 (Unknown/Void) dominates
        if 6 in mask_value_counts:
            total_pixels = sum(mask_value_counts.values()) * (512 * 512)  # Approximate
            class6_ratio = mask_value_counts[6] / len(all_mask_values) if all_mask_values else 0
            if class6_ratio > 0.5:
                print(f"\n  [WARNING] Class 6 (Unknown/Void) dominates: {class6_ratio:.1%} of samples")
        
        print(f"\n  Summary:")
        print(f"    Image stats: min={image_min:.4f}, max={image_max:.4f}, mean={image_mean:.4f}")
        print(f"    Unique mask values: {unique_mask_values}")
        print(f"    Mask value distribution: {mask_value_counts}")
    
    if errors:
        print(f"\n  [ERRORS] {len(errors)} samples failed:")
        for error in errors[:5]:
            print(f"    - {error}")
        if len(errors) > 5:
            print(f"    ... and {len(errors) - 5} more errors")
    
    return {
        'success': len(errors) == 0,
        'num_tested': num_samples,
        'num_errors': len(errors),
        'errors': errors,
    }


def test_xbd_samples(
    num_samples: int = 8,
    split_name: str = 'train'
) -> Dict:
    """Test xBD dataloading pipeline.
    
    Args:
        num_samples: Number of samples to test
        split_name: Split name ('train' maps to tier3)
    
    Returns:
        Dictionary with test results and statistics
    """
    print(f"\n{'='*70}")
    print(f"Testing xBD {split_name} split (N={num_samples})")
    print(f"{'='*70}")
    
    # Get sample list from metadata
    df = get_xbd_split(split_name)
    if len(df) == 0:
        raise ValueError(f"No samples found in xBD {split_name} split")
    
    # Sample N rows
    num_samples = min(num_samples, len(df))
    sample_df = df.sample(n=num_samples, random_state=42)
    
    # Get transforms
    transforms = get_train_transforms('Damage')
    
    # Statistics
    all_image_stats = []
    all_mask_values = []
    errors = []
    
    for idx, row in sample_df.iterrows():
        try:
            image_path = Path(row['file_path'])
            mask_path = Path(row['mask_path'])
            
            # Load raw data
            image = load_xbd_image(image_path)
            mask = load_mask(mask_path)
            
            # Apply transforms (Albumentations expects numpy arrays)
            transformed = transforms(image=image, mask=mask)
            image_tensor = transformed['image']  # [6, H, W] float32
            mask_tensor = transformed['mask']    # [H, W] int64
            
            # Assert shapes
            assert image_tensor.shape == (6, 512, 512), \
                f"Expected image shape [6, 512, 512], got {image_tensor.shape}"
            assert mask_tensor.shape == (512, 512), \
                f"Expected mask shape [512, 512], got {mask_tensor.shape}"
            
            # Assert dtypes
            assert image_tensor.dtype == torch.float32, \
                f"Expected image dtype float32, got {image_tensor.dtype}"
            assert mask_tensor.dtype == torch.int64, \
                f"Expected mask dtype int64, got {mask_tensor.dtype}"
            
            # Verify class ranges
            mask_values = mask_tensor.unique().cpu().numpy()
            invalid_values = mask_values[(mask_values < 0) | (mask_values > 4)]
            assert len(invalid_values) == 0, \
                f"Mask contains invalid values: {invalid_values}"
            
            # Collect statistics
            all_image_stats.append({
                'min': image_tensor.min().item(),
                'max': image_tensor.max().item(),
                'mean': image_tensor.mean().item(),
            })
            all_mask_values.extend(mask_values.tolist())
            
            print(f"  [OK] Sample {len(all_image_stats)}: {image_path.name}")
            
        except Exception as e:
            error_msg = f"Error processing {row.get('file_path', 'unknown')}: {e}"
            errors.append(error_msg)
            print(f"  [ERROR] {error_msg}")
    
    # Summary statistics
    if all_image_stats:
        image_min = min(s['min'] for s in all_image_stats)
        image_max = max(s['max'] for s in all_image_stats)
        image_mean = np.mean([s['mean'] for s in all_image_stats])
        
        unique_mask_values = sorted(set(all_mask_values))
        mask_value_counts = {val: all_mask_values.count(val) for val in unique_mask_values}
        
        print(f"\n  Summary:")
        print(f"    Image stats: min={image_min:.4f}, max={image_max:.4f}, mean={image_mean:.4f}")
        print(f"    Unique mask values: {unique_mask_values}")
        print(f"    Mask value distribution: {mask_value_counts}")
    
    if errors:
        print(f"\n  [ERRORS] {len(errors)} samples failed:")
        for error in errors[:5]:
            print(f"    - {error}")
        if len(errors) > 5:
            print(f"    ... and {len(errors) - 5} more errors")
    
    return {
        'success': len(errors) == 0,
        'num_tested': num_samples,
        'num_errors': len(errors),
        'errors': errors,
    }


def main():
    """Run smoke tests for both datasets."""
    print("="*70)
    print("Data Loading Smoke Test")
    print("="*70)
    print("\nThis test verifies:")
    print("  - Sample loading from metadata splits")
    print("  - Training transform application")
    print("  - Shape and dtype assertions")
    print("  - Class range validation")
    print("  - Summary statistics")
    
    results = {}
    
    # Test DeepGlobe
    try:
        results['deepglobe'] = test_deepglobe_samples(num_samples=8, split_name='train')
    except Exception as e:
        print(f"\n[FATAL ERROR] DeepGlobe test failed: {e}")
        results['deepglobe'] = {'success': False, 'error': str(e)}
    
    # Test xBD
    try:
        results['xbd'] = test_xbd_samples(num_samples=8, split_name='train')
    except Exception as e:
        print(f"\n[FATAL ERROR] xBD test failed: {e}")
        results['xbd'] = {'success': False, 'error': str(e)}
    
    # Final summary
    print(f"\n{'='*70}")
    print("Test Summary")
    print(f"{'='*70}")
    print(f"DeepGlobe: {'PASS' if results.get('deepglobe', {}).get('success', False) else 'FAIL'}")
    print(f"xBD:       {'PASS' if results.get('xbd', {}).get('success', False) else 'FAIL'}")
    
    all_passed = all(r.get('success', False) for r in results.values())
    print(f"\nOverall: {'PASS' if all_passed else 'FAIL'}")
    print("="*70)
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    exit(main())

