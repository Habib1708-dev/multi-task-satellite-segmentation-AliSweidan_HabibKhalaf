"""
Preprocessing scripts for DeepGlobe Land Cover dataset.

This module handles the conversion of raw DeepGlobe datasets
into standardized 512x512 patches with synchronized semantic masks.
"""

import numpy as np
from typing import Tuple, Dict, List, Optional, Generator
from pathlib import Path
import cv2


# DeepGlobe Land Cover Color to Class ID Mapping
DEEPGLOBE_COLOR_MAP = {
    (0, 255, 255): 0,    # Urban
    (255, 255, 0): 1,    # Agriculture
    (255, 0, 255): 2,    # Range
    (0, 255, 0): 3,      # Forest
    (0, 0, 255): 4,      # Water
    (255, 255, 255): 5,  # Barren
    (0, 0, 0): 6,        # Unknown/Void
}

DEEPGLOBE_CLASS_NAMES = {
    0: "Urban",
    1: "Agriculture",
    2: "Range",
    3: "Forest",
    4: "Water",
    5: "Barren",
    6: "Unknown/Void"
}

#look up table for the conversion of rgb to class ids
def _build_deepglobe_lut() -> np.ndarray:
    """
    Build a NumPy Lookup Table (LUT) of size 256^3 for RGB-to-class-ID conversion.
    
    The LUT is precomputed once and reused for all conversions, enabling
    one-pass execution without loops.
    
    Returns:
        lut: NumPy array of shape (256^3,) with dtype=np.uint8
             Indexed as: lut[R * 65536 + G * 256 + B]
    """
    # Initialize LUT with default value 6 (Unknown/Void)
    lut = np.full(256**3, 6, dtype=np.uint8)
    
    # Map specific RGB colors to class IDs
    rgb_to_id = [
        ((0, 255, 255), 0),    # Urban
        ((255, 255, 0), 1),    # Agriculture
        ((255, 0, 255), 2),    # Range
        ((0, 255, 0), 3),      # Forest
        ((0, 0, 255), 4),      # Water
        ((255, 255, 255), 5),  # Barren
        ((0, 0, 0), 6),        # Unknown/Void
    ]
    
    for (r, g, b), class_id in rgb_to_id:
        # Compute linear index: R * 65536 + G * 256 + B
        index = r * 65536 + g * 256 + b
        lut[index] = class_id
    
    return lut


# Precompute LUT once at module import (lazy initialization)
_DEEPGLOBE_LUT = None


def _get_deepglobe_lut() -> np.ndarray:
    """Get or create the DeepGlobe LUT (lazy initialization)."""
    global _DEEPGLOBE_LUT
    if _DEEPGLOBE_LUT is None:
        _DEEPGLOBE_LUT = _build_deepglobe_lut()
    return _DEEPGLOBE_LUT


def convert_deepglobe_rgb_to_class_ids(mask_rgb: np.ndarray) -> np.ndarray:
    """
    Convert DeepGlobe RGB mask to integer class IDs [0-6] using optimized LUT.
    
    This is the first step in Phase 1 of preprocessing. Uses a precomputed
    NumPy Lookup Table (LUT) for one-pass execution, significantly faster
    than loop-based approaches.
    
    Process:
    1. Binarize input mask to handle non-pure colors (mask > 128 -> 255, else 0)
    2. Compute linear index: R * 65536 + G * 256 + B
    3. Apply LUT lookup in one pass
    
    Args:
        mask_rgb: RGB mask image of shape (H, W, 3) with values in [0, 255]
        
    Returns:
        mask_class_ids: Single-channel mask of shape (H, W) with class IDs [0-6]
                       dtype=np.uint8
        
    Example:
        >>> mask_rgb = cv2.imread('mask.png')  # BGR format from OpenCV
        >>> mask_rgb = cv2.cvtColor(mask_rgb, cv2.COLOR_BGR2RGB)  # Convert to RGB
        >>> mask_class_ids = convert_deepglobe_rgb_to_class_ids(mask_rgb)
    """
    if mask_rgb.shape[-1] != 3:
        raise ValueError(f"Expected RGB mask with 3 channels, got {mask_rgb.shape[-1]} channels")
    
    # Step 1: Binarize mask to handle non-pure colors (e.g., 254 instead of 255)
    # Values > 128 become 255, else 0
    mask_binarized = (mask_rgb > 128).astype(np.uint8) * 255
    
    # Step 2: Get precomputed LUT
    lut = _get_deepglobe_lut()
    
    # Step 3: Compute linear index map using dot product
    # Formula: index_map = R * 65536 + G * 256 + B
    # Convert to uint32 to avoid overflow when multiplying
    r, g, b = mask_binarized[:, :, 0].astype(np.uint32), mask_binarized[:, :, 1].astype(np.uint32), mask_binarized[:, :, 2].astype(np.uint32)
    index_map = r * 65536 + g * 256 + b
    
    # Step 4: Apply LUT lookup in one pass
    mask_class_ids = lut[index_map]
    
    return mask_class_ids


def validate_deepglobe_mask(mask_class_ids: np.ndarray) -> bool:
    """
    Validate that the mask contains only valid class IDs [0-6].
    
    Args:
        mask_class_ids: Single-channel mask with class IDs
        
    Returns:
        True if mask is valid, False otherwise
    """
    unique_values = np.unique(mask_class_ids)
    valid_ids = set(range(7))  # IDs 0-6
    
    if not set(unique_values).issubset(valid_ids):
        invalid_ids = set(unique_values) - valid_ids
        raise ValueError(f"Mask contains invalid class IDs: {invalid_ids}")
    
    return True


def extract_sliding_window_patches(
    image: np.ndarray,
    mask: np.ndarray,
    patch_size: int = 512,
    stride: int = 484,
    filter_unknown_threshold: float = 0.9,
    filter_unknown: bool = True
) -> List[Tuple[np.ndarray, np.ndarray, Tuple[int, int]]]:
    """
    Extract sliding window patches from DeepGlobe images and masks.
    
    Extracts 512×512 patches from 2448×2448 images using a sliding window
    with 484-pixel stride (approx. 6% overlap) to ensure edge coverage.
    
    Args:
        image: Input image of shape (H, W, C) or (H, W). Expected 2448×2448.
        mask: Input mask of shape (H, W) with class IDs [0-6]. Expected 2448×2448.
        patch_size: Size of each patch (default: 512)
        stride: Stride for sliding window (default: 484 pixels for ~6% overlap)
        filter_unknown_threshold: Threshold for filtering tiles with >X% Unknown pixels
                                 (default: 0.9 = 90%)
        filter_unknown: Whether to filter out tiles with >90% Unknown pixels
                       (default: True)
        
    Returns:
        List of tuples: [(image_patch, mask_patch, (y, x)), ...]
        - image_patch: Patch of shape (patch_size, patch_size, C) or (patch_size, patch_size)
        - mask_patch: Patch of shape (patch_size, patch_size) with class IDs
        - (y, x): Top-left coordinates of the patch in the original image
        
    Example:
        >>> image = np.random.randint(0, 255, (2448, 2448, 3), dtype=np.uint8)
        >>> mask = np.random.randint(0, 7, (2448, 2448), dtype=np.uint8)
        >>> patches = extract_sliding_window_patches(image, mask)
        >>> print(f"Extracted {len(patches)} patches")
    """
    # Validate input shapes
    if len(image.shape) == 2:
        h_img, w_img = image.shape
        has_channels = False
    elif len(image.shape) == 3:
        h_img, w_img, c_img = image.shape
        has_channels = True
    else:
        raise ValueError(f"Expected 2D or 3D image, got shape {image.shape}")
    
    h_mask, w_mask = mask.shape
    
    if h_img != h_mask or w_img != w_mask:
        raise ValueError(
            f"Image and mask dimensions must match. "
            f"Image: {image.shape}, Mask: {mask.shape}"
        )
    
    if h_img < patch_size or w_img < patch_size:
        raise ValueError(
            f"Image size ({h_img}, {w_img}) must be at least patch_size ({patch_size})"
        )
    
    patches = []
    
    # Calculate number of patches in each dimension
    # Add one patch to ensure we cover the edges even if stride doesn't divide evenly
    num_patches_y = (h_img - patch_size) // stride + 1
    num_patches_x = (w_img - patch_size) // stride + 1
    
    # Ensure we get the last patch if stride doesn't cover the full image
    if (h_img - patch_size) % stride != 0:
        num_patches_y += 1
    if (w_img - patch_size) % stride != 0:
        num_patches_x += 1
    
    # Extract patches using sliding window
    for i in range(num_patches_y):
        for j in range(num_patches_x):
            # Calculate top-left coordinates
            y = min(i * stride, h_img - patch_size)
            x = min(j * stride, w_img - patch_size)
            
            # Extract patches
            if has_channels:
                image_patch = image[y:y+patch_size, x:x+patch_size, :].copy()
            else:
                image_patch = image[y:y+patch_size, x:x+patch_size].copy()
            
            mask_patch = mask[y:y+patch_size, x:x+patch_size].copy()
            
            # Filter tiles with >90% Unknown pixels if requested
            if filter_unknown:
                unknown_pixels = np.sum(mask_patch == 6)  # Class ID 6 = Unknown/Void
                total_pixels = patch_size * patch_size
                unknown_ratio = unknown_pixels / total_pixels
                
                if unknown_ratio > filter_unknown_threshold:
                    continue  # Skip this patch
            
            patches.append((image_patch, mask_patch, (y, x)))
    
    return patches


def find_deepglobe_image_pairs(
    data_dir: Path,
    split: str
) -> List[Tuple[str, str]]:
    """
    Find all image-mask pairs in a given split directory.
    
    Args:
        data_dir: Path to the DeepGlobe dataset root
        split: Split name ('train', 'valid', 'test')
        
    Returns:
        List of tuples: [(image_path, mask_path), ...]
    """
    split_dir = data_dir / split
    if not split_dir.exists():
        print(f"Warning: Split directory not found: {split_dir}")
        return []
    
    image_files = sorted(split_dir.glob("*_sat.jpg"))
    pairs = []
    
    for img_path in image_files:
        # Extract ID from image filename (e.g., "100694_sat.jpg" -> "100694")
        img_id = img_path.stem.replace("_sat", "")
        mask_path = split_dir / f"{img_id}_mask.png"
        
        if mask_path.exists():
            pairs.append((str(img_path), str(mask_path)))
        else:
            print(f"Warning: Mask not found for {img_path.name}")
    
    return pairs


def process_deepglobe_image_pair(
    image_path: str,
    mask_rgb_path: str,
    output_dir: str,
    patch_size: int = 512,
    stride: int = 484,
    filter_unknown: bool = True,
    filter_unknown_threshold: float = 0.9
) -> List[Dict]:
    """
    Complete pipeline: Load, convert, tile, and save DeepGlobe image-mask pairs.
    
    This function orchestrates the full preprocessing pipeline for a single
    DeepGlobe image-mask pair:
    1. Load RGB image and mask
    2. Convert RGB mask to class IDs
    3. Extract sliding window patches
    4. Filter patches with >90% Unknown pixels
    5. Save patches to disk
    
    Args:
        image_path: Path to input RGB image (2448x2448)
        mask_rgb_path: Path to input RGB mask (2448x2448)
        output_dir: Directory to save extracted patches
        patch_size: Size of each patch (default: 512)
        stride: Stride for sliding window (default: 484)
        filter_unknown: Whether to filter tiles with >90% Unknown pixels
        filter_unknown_threshold: Threshold for filtering (default: 0.9)
        
    Returns:
        List of dictionaries with metadata for each saved patch:
        [{
            'image_path': str,
            'mask_path': str,
            'patch_coords': (y, x),
            'unknown_ratio': float
        }, ...]
    """
    import os
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'images'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'masks'), exist_ok=True)
    
    # Load images
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not load image from {image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
    
    mask_rgb = cv2.imread(mask_rgb_path)
    if mask_rgb is None:
        raise ValueError(f"Could not load mask from {mask_rgb_path}")
    mask_rgb = cv2.cvtColor(mask_rgb, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
    
    # Convert RGB mask to class IDs
    mask_class_ids = convert_deepglobe_rgb_to_class_ids(mask_rgb)
    
    # Extract patches
    patches = extract_sliding_window_patches(
        image=image,
        mask=mask_class_ids,
        patch_size=patch_size,
        stride=stride,
        filter_unknown=filter_unknown,
        filter_unknown_threshold=filter_unknown_threshold
    )
    
    # Save patches and collect metadata
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    metadata = []
    
    for idx, (img_patch, mask_patch, (y, x)) in enumerate(patches):
        # Generate filenames
        patch_name = f"{base_name}_patch_{y}_{x}.png"
        img_patch_path = os.path.join(output_dir, 'images', patch_name)
        mask_patch_path = os.path.join(output_dir, 'masks', patch_name)
        
        # Save image patch (convert RGB back to BGR for OpenCV)
        img_bgr = cv2.cvtColor(img_patch, cv2.COLOR_RGB2BGR)
        cv2.imwrite(img_patch_path, img_bgr)
        
        # Save mask patch (single channel, uint8)
        cv2.imwrite(mask_patch_path, mask_patch)
        
        # Calculate unknown ratio for metadata
        unknown_ratio = np.sum(mask_patch == 6) / (patch_size * patch_size)
        
        metadata.append({
            'image_path': img_patch_path,
            'mask_path': mask_patch_path,
            'patch_coords': (y, x),
            'unknown_ratio': float(unknown_ratio)
        })
    
    return metadata

