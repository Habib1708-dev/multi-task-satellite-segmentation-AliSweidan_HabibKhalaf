"""
Preprocessing scripts for xBD Building Damage dataset.

This module handles the conversion of raw xBD datasets
into standardized 512x512 patches with synchronized semantic masks.
"""

import json
import re
import numpy as np
from typing import Tuple, Dict, List, Optional
from pathlib import Path
import cv2


# xBD Damage Subtype to Class ID Mapping
XBD_DAMAGE_MAP = {
    "no-damage": 1,
    "minor-damage": 2,
    "major-damage": 3,
    "destroyed": 4,
    "un-classified": 1,  # Treat un-classified as no-damage
}

XBD_CLASS_NAMES = {
    0: "Background/No Building",
    1: "No Damage",
    2: "Minor Damage",
    3: "Major Damage",
    4: "Destroyed"
}


def parse_wkt_polygon(wkt_string: str) -> np.ndarray:
    """
    Parse WKT polygon string to extract pixel coordinates.
    
    Args:
        wkt_string: WKT format string like "POLYGON ((x1 y1, x2 y2, ...))"
        
    Returns:
        Array of shape (N, 2) with pixel coordinates [[x1, y1], [x2, y2], ...]
        dtype=np.int32
    """
    # Extract coordinates from WKT string
    # Pattern: POLYGON ((x1 y1, x2 y2, ...))
    match = re.search(r'POLYGON\s*\(\((.*?)\)\)', wkt_string)
    if not match:
        raise ValueError(f"Invalid WKT format: {wkt_string[:100]}")
    
    coords_str = match.group(1)
    # Split by comma and parse coordinates
    coords = []
    for coord_pair in coords_str.split(','):
        coord_pair = coord_pair.strip()
        if not coord_pair:
            continue
        parts = coord_pair.split()
        if len(parts) >= 2:
            x, y = float(parts[0]), float(parts[1])
            coords.append([x, y])
    
    if len(coords) < 3:
        raise ValueError(f"Polygon must have at least 3 points, got {len(coords)}")
    
    # Convert to numpy array and round to integers
    coords_array = np.array(coords, dtype=np.float32)
    coords_array = np.round(coords_array).astype(np.int32)
    
    return coords_array


def parse_xbd_json(json_path: str) -> Dict[str, Tuple[np.ndarray, int]]:
    """
    Parse xBD JSON file to extract building polygons and damage labels.
    
    Args:
        json_path: Path to JSON annotation file
        
    Returns:
        Dictionary mapping building UIDs to (polygon_coords, class_id):
        {uid: (coords_array, class_id), ...}
        - coords_array: Array of shape (N, 2) with pixel coordinates
        - class_id: Integer class ID [0-4]
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    buildings = {}
    
    # Extract features from 'xy' field (pixel coordinates)
    features = data.get('features', {})
    xy_features = features.get('xy', [])
    
    for feature in xy_features:
        properties = feature.get('properties', {})
        feature_type = properties.get('feature_type', '')
        
        # Only process building features
        if feature_type != 'building':
            continue
        
        uid = properties.get('uid', '')
        subtype = properties.get('subtype', 'un-classified')
        
        # Map damage subtype to class ID
        class_id = XBD_DAMAGE_MAP.get(subtype, 0)
        if class_id == 0 and subtype != 'un-classified':
            # Unknown subtype, skip or treat as background
            continue
        
        # Parse WKT polygon
        wkt_string = feature.get('wkt', '')
        if not wkt_string:
            continue
        
        try:
            coords = parse_wkt_polygon(wkt_string)
            buildings[uid] = (coords, class_id)
        except (ValueError, Exception) as e:
            # Skip invalid polygons
            print(f"Warning: Failed to parse polygon for {uid}: {e}")
            continue
    
    return buildings


def rasterize_xbd_mask(
    json_path: str,
    image_shape: Tuple[int, int] = (1024, 1024)
) -> np.ndarray:
    """
    Rasterize building polygons from JSON into a damage mask.
    
    Creates a 1024×1024 mask with 5-class integer labels:
    - 0: Background/No Building
    - 1: No Damage
    - 2: Minor Damage
    - 3: Major Damage
    - 4: Destroyed
    
    Args:
        json_path: Path to JSON annotation file
        image_shape: Shape of the output mask (height, width). Default: (1024, 1024)
        
    Returns:
        Single-channel mask of shape (H, W) with class IDs [0-4], dtype=np.uint8
    """
    # Parse JSON to get building polygons
    buildings = parse_xbd_json(json_path)
    
    # Create blank mask initialized to 0 (background)
    mask = np.zeros(image_shape, dtype=np.uint8)
    
    # Rasterize each building polygon
    for uid, (coords, class_id) in buildings.items():
        if coords.shape[0] < 3:
            continue  # Skip invalid polygons
        
        # Reshape coordinates for OpenCV fillPoly
        # fillPoly expects shape (1, N, 2) or (N, 1, 2)
        coords_reshaped = coords.reshape((-1, 1, 2))
        
        # Fill polygon with class ID
        cv2.fillPoly(mask, [coords_reshaped], int(class_id))
    
    # Validate mask contains only valid class IDs
    unique_values = np.unique(mask)
    valid_ids = set(range(5))  # IDs 0-4
    
    if not set(unique_values).issubset(valid_ids):
        invalid_ids = set(unique_values) - valid_ids
        raise ValueError(f"Mask contains invalid class IDs: {invalid_ids}")
    
    return mask


def find_xbd_image_pairs(
    data_dir: Path,
    tier: str = "tier1"
) -> List[Tuple[str, str, str]]:
    """
    Find all valid Pre/Post disaster image pairs in a tier directory.
    
    Args:
        data_dir: Path to xBD dataset root (e.g., "data/raw/xBD Dataset/xbd")
        tier: Tier name ('tier1', 'tier3', 'hold', 'test')
        
    Returns:
        List of tuples: [(pre_image_path, post_image_path, post_json_path), ...]
        Only includes pairs where both images and post JSON exist.
    """
    tier_dir = data_dir / tier
    if not tier_dir.exists():
        return []
    
    images_dir = tier_dir / "images"
    labels_dir = tier_dir / "labels"
    
    if not images_dir.exists() or not labels_dir.exists():
        return []
    
    # Find all pre-disaster images
    pre_images = sorted(images_dir.glob("*_pre_disaster.png"))
    
    pairs = []
    for pre_image_path in pre_images:
        # Extract unique ID from filename
        # Format: {disaster}_{id}_pre_disaster.png
        filename = pre_image_path.stem  # Remove .png extension
        base_name = filename.replace("_pre_disaster", "")
        
        # Find corresponding post-disaster image
        post_image_path = images_dir / f"{base_name}_post_disaster.png"
        
        # Find corresponding post-disaster JSON (contains damage labels)
        post_json_path = labels_dir / f"{base_name}_post_disaster.json"
        
        # Only include pairs where all files exist
        if post_image_path.exists() and post_json_path.exists():
            pairs.append((
                str(pre_image_path),
                str(post_image_path),
                str(post_json_path)
            ))
    
    return pairs


def prepare_xbd_image_pair(
    pre_image: np.ndarray,
    post_image: np.ndarray,
    mode: str = "concatenate"
) -> np.ndarray:
    """
    Prepare Pre/Post disaster image pair for model input.
    
    Args:
        pre_image: Pre-disaster RGB image of shape (H, W, 3)
        post_image: Post-disaster RGB image of shape (H, W, 3)
        mode: "concatenate" to create 6-channel image, or "siamese" to return tuple
        
    Returns:
        If mode="concatenate": 6-channel image of shape (H, W, 6)
        If mode="siamese": Tuple of (pre_image, post_image)
    """
    if mode == "concatenate":
        # Concatenate along channel dimension: [Pre_RGB, Post_RGB]
        combined = np.concatenate([pre_image, post_image], axis=2)
        return combined
    elif mode == "siamese":
        return (pre_image, post_image)
    else:
        raise ValueError(f"Unknown mode: {mode}. Use 'concatenate' or 'siamese'")


def extract_sliding_window_patches_xbd(
    image: np.ndarray,
    mask: np.ndarray,
    patch_size: int = 512,
    stride: int = 484
) -> List[Tuple[np.ndarray, np.ndarray, Tuple[int, int]]]:
    """
    Extract sliding window patches from xBD images and masks.
    
    Extracts 512×512 patches from 1024×1024 images using a sliding window
    with 484-pixel stride to create overlapping patches.
    
    Args:
        image: Input image of shape (H, W, C). Expected 1024×1024.
        mask: Input mask of shape (H, W) with class IDs [0-4]. Expected 1024×1024.
        patch_size: Size of each patch (default: 512)
        stride: Stride for sliding window (default: 484 pixels)
        
    Returns:
        List of tuples: [(image_patch, mask_patch, (y, x)), ...]
        - image_patch: Patch of shape (patch_size, patch_size, C)
        - mask_patch: Patch of shape (patch_size, patch_size) with class IDs
        - (y, x): Top-left coordinates of the patch in the original image
    """
    # Validate input shapes
    if len(image.shape) != 3:
        raise ValueError(f"Expected 3D image (H, W, C), got shape {image.shape}")
    
    h_img, w_img, c_img = image.shape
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
            image_patch = image[y:y+patch_size, x:x+patch_size, :].copy()
            mask_patch = mask[y:y+patch_size, x:x+patch_size].copy()
            
            patches.append((image_patch, mask_patch, (y, x)))
    
    return patches


def process_xbd_image_pair(
    pre_image_path: str,
    post_image_path: str,
    post_json_path: str,
    output_dir: str,
    patch_size: int = 512,
    stride: int = 484,
    image_mode: str = "concatenate"
) -> List[Dict]:
    """
    Complete pipeline: Process a single xBD Pre/Post image pair.
    
    This function orchestrates the full preprocessing pipeline:
    1. Load Pre and Post disaster images
    2. Load and rasterize Post-disaster JSON annotations
    3. Concatenate Pre/Post images (or keep separate for Siamese)
    4. Extract sliding window patches with synchronized masks
    5. Save patches to disk
    
    Args:
        pre_image_path: Path to Pre-disaster RGB image (1024×1024)
        post_image_path: Path to Post-disaster RGB image (1024×1024)
        post_json_path: Path to Post-disaster JSON annotations
        output_dir: Directory to save extracted patches
        patch_size: Size of each patch (default: 512)
        stride: Stride for sliding window (default: 484)
        image_mode: "concatenate" for 6-channel or "siamese" for separate streams
        
    Returns:
        List of dictionaries with metadata for each saved patch:
        [{
            'image_path': str,
            'mask_path': str,
            'patch_coords': (y, x),
            'class_distribution': dict
        }, ...]
    """
    import os
    
    # Create output directory structure
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'images'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'masks'), exist_ok=True)
    
    # Load images
    pre_image = cv2.imread(pre_image_path)
    if pre_image is None:
        raise ValueError(f"Could not load image from {pre_image_path}")
    pre_image = cv2.cvtColor(pre_image, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
    
    post_image = cv2.imread(post_image_path)
    if post_image is None:
        raise ValueError(f"Could not load image from {post_image_path}")
    post_image = cv2.cvtColor(post_image, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB
    
    # Rasterize mask from JSON
    mask = rasterize_xbd_mask(post_json_path, image_shape=(1024, 1024))
    
    # Prepare image pair (concatenate or keep separate)
    if image_mode == "concatenate":
        combined_image = prepare_xbd_image_pair(pre_image, post_image, mode="concatenate")
    else:
        # For siamese mode, we'll use post_image for now (can be extended)
        combined_image = post_image
    
    # Extract patches
    patches = extract_sliding_window_patches_xbd(
        image=combined_image,
        mask=mask,
        patch_size=patch_size,
        stride=stride
    )
    
    # Save patches and collect metadata
    base_name = Path(pre_image_path).stem.replace("_pre_disaster", "")
    metadata = []
    
    for idx, (img_patch, mask_patch, (y, x)) in enumerate(patches):
        # Generate filenames
        patch_name = f"{base_name}_patch_{y}_{x}"
        mask_patch_path = os.path.join(output_dir, 'masks', f"{patch_name}.png")
        
        # Save image patch(s)
        if image_mode == "concatenate":
            # For 6-channel images, save as .npz (numpy compressed format)
            # This preserves all 6 channels (pre + post RGB)
            img_patch_path = os.path.join(output_dir, 'images', f"{patch_name}.npz")
            np.savez_compressed(img_patch_path, image=img_patch)
            
            # Also save post image as PNG for visualization
            post_img_path = os.path.join(output_dir, 'images', f"{patch_name}_post.png")
            post_bgr = cv2.cvtColor(img_patch[:, :, 3:6], cv2.COLOR_RGB2BGR)
            cv2.imwrite(post_img_path, post_bgr)
        else:
            # For siamese mode, save as regular PNG
            img_patch_path = os.path.join(output_dir, 'images', f"{patch_name}.png")
            img_bgr = cv2.cvtColor(img_patch, cv2.COLOR_RGB2BGR)
            cv2.imwrite(img_patch_path, img_bgr)
        
        # Save mask patch (single channel, uint8)
        cv2.imwrite(mask_patch_path, mask_patch)
        
        # Calculate class distribution for metadata
        unique, counts = np.unique(mask_patch, return_counts=True)
        class_distribution = {int(c): int(cnt) for c, cnt in zip(unique, counts)}
        
        metadata.append({
            'image_path': img_patch_path,
            'mask_path': mask_patch_path,
            'patch_coords': (y, x),
            'class_distribution': class_distribution
        })
    
    return metadata
