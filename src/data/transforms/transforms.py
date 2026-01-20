# src/data/transforms/transforms.py
"""
Task-safe data augmentation pipelines for DeepGlobe and xBD datasets.

This module provides augmentation pipelines that respect mask boundaries
and apply appropriate transforms for 3-channel (DeepGlobe) and 6-channel (xBD) inputs.
"""

import json
from pathlib import Path
from typing import Dict, Any

import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2


def normalize_to_01_clipped(image, **kwargs):
    """Normalize uint8 image [0, 255] to float32 [0, 1] with clipping."""
    return np.clip(image.astype(np.float32) / 255.0, 0.0, 1.0)


def normalize_to_01(image, **kwargs):
    """Normalize uint8 image [0, 255] to float32 [0, 1] without clipping."""
    return image.astype(np.float32) / 255.0


def load_normalization_stats() -> Dict[str, Any]:
    """Load normalization statistics from JSON file.
    
    Expected path: <project_root>/data/metadata/normalization_stats.json
    
    Returns:
        Dictionary containing mean and std for 'deepglobe' and 'xbd' datasets.
        Expected structure:
        {
            'deepglobe': {'mean': [r, g, b], 'std': [r, g, b]},
            'xbd': {'mean': [pre_r, pre_g, pre_b, post_r, post_g, post_b], 
                    'std': [pre_r, pre_g, pre_b, post_r, post_g, post_b]}
        }
    
    Raises:
        FileNotFoundError: If normalization_stats.json is not found.
        ValueError: If DeepGlobe stats don't have 3 channels or xBD stats don't have 6 channels for mean/std.
    """
    # Path resolution: from src/data/transforms/transforms.py to root/data/metadata/normalization_stats.json
    stats_path = Path(__file__).parent.parent.parent.parent / "data" / "metadata" / "normalization_stats.json"
    
    if not stats_path.exists():
        raise FileNotFoundError(
            f"Normalization stats file not found at: {stats_path.resolve()}. "
            f"Please ensure the file exists at the expected location."
        )
    
    with open(stats_path, 'r') as f:
        stats = json.load(f)
    
    # Fail fast if required keys are missing
    required = ["deepglobe", "xbd"]
    missing = [k for k in required if k not in stats]
    if missing:
        raise ValueError(
            f"Missing keys in normalization_stats.json: {missing}. Expected {required}."
        )
    
    # Validate DeepGlobe stats have 3 channels
    if 'deepglobe' in stats:
        dg_stats = stats['deepglobe']
        if 'mean' in dg_stats and len(dg_stats['mean']) != 3:
            raise ValueError(
                f"DeepGlobe normalization mean must have 3 values (got {len(dg_stats['mean'])}). "
                f"Expected: [R, G, B]"
            )
        if 'std' in dg_stats and len(dg_stats['std']) != 3:
            raise ValueError(
                f"DeepGlobe normalization std must have 3 values (got {len(dg_stats['std'])}). "
                f"Expected: [R, G, B]"
            )
    
    # Validate xBD stats have 6 channels
    if 'xbd' in stats:
        xbd_stats = stats['xbd']
        if 'mean' in xbd_stats and len(xbd_stats['mean']) != 6:
            raise ValueError(
                f"xBD normalization mean must have 6 values (got {len(xbd_stats['mean'])}). "
                f"Expected: [pre_R, pre_G, pre_B, post_R, post_G, post_B]"
            )
        if 'std' in xbd_stats and len(xbd_stats['std']) != 6:
            raise ValueError(
                f"xBD normalization std must have 6 values (got {len(xbd_stats['std'])}). "
                f"Expected: [pre_R, pre_G, pre_B, post_R, post_G, post_B]"
            )
    
    return stats


def get_deepglobe_train_transforms() -> A.Compose:
    """
    DeepGlobe (3-channel) training transforms.
    
    Includes:
    - Geometric augmentations (mask-safe): HorizontalFlip, VerticalFlip, RandomRotate90
    - Mild photometric augmentations (image-only): RandomBrightnessContrast, GaussNoise
    - Normalization using saved statistics
    - Tensor conversion
    
    Returns:
        Albumentations Compose object for training.
    """
    stats = load_normalization_stats()
    deepglobe_stats = stats['deepglobe']
    
    return A.Compose([
        # Geometric augmentations (mask-safe, use nearest-neighbor for masks)
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),  # Avoids arbitrary rotation to prevent mask interpolation artifacts
        
        # Mild photometric augmentations (image-only)
        A.RandomBrightnessContrast(
            brightness_limit=0.10,
            contrast_limit=0.10,
            p=0.20
        ),
        # Note: GaussNoise in albumentations 2.0+ uses different parameter names
        # Removing var_limit to avoid deprecation warning (using default variance)
        A.GaussNoise(p=0.10),
        
        # Normalization using saved statistics
        # Note: Images are uint8 [0, 255], stats are computed on [0, 1] normalized images
        # Using max_pixel_value=1.0 means we expect images already in [0, 1] range
        # So we first convert to float32 and divide by 255.0, then clamp to [0, 1]
        A.Lambda(
            image=normalize_to_01_clipped,
            name="normalize_to_01"
        ),
        A.Normalize(
            mean=deepglobe_stats['mean'],
            std=deepglobe_stats['std'],
            max_pixel_value=1.0
        ),
        
        # Tensor conversion: image [3, H, W], mask [H, W] int64
        ToTensorV2()
    ])


def get_deepglobe_val_transforms() -> A.Compose:
    """
    DeepGlobe (3-channel) validation transforms.
    
    No augmentation, only normalization and tensor conversion.
    
    Returns:
        Albumentations Compose object for validation.
    """
    stats = load_normalization_stats()
    deepglobe_stats = stats['deepglobe']
    
    return A.Compose([
        # Normalization using saved statistics
        # Note: Images are uint8 [0, 255], stats are computed on [0, 1] normalized images
        # Using max_pixel_value=1.0 means we expect images already in [0, 1] range
        # So we first convert to float32 and divide by 255.0, then clamp to [0, 1]
        A.Lambda(
            image=normalize_to_01_clipped,
            name="normalize_to_01"
        ),
        A.Normalize(
            mean=deepglobe_stats['mean'],
            std=deepglobe_stats['std'],
            max_pixel_value=1.0
        ),
        ToTensorV2()
    ])


def get_xbd_train_transforms() -> A.Compose:
    """
    xBD (6-channel) training transforms.
    
    Input is a single 6-channel tensor (pre+post concatenated), so geometry
    is naturally paired. Photometric augmentations are applied consistently
    to all 6 channels.
    
    Includes:
    - Geometric augmentations: HorizontalFlip, VerticalFlip, RandomRotate90
    - Conservative photometric augmentation: RandomBrightnessContrast (applied to all channels)
    - Normalization using saved statistics
    - Tensor conversion
    
    Returns:
        Albumentations Compose object for training.
    """
    stats = load_normalization_stats()
    xbd_stats = stats['xbd']
    
    return A.Compose([
        # Geometric augmentations (mask-safe, use nearest-neighbor for masks)
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        
        # Conservative photometric augmentation (applied consistently to all 6 channels)
        # Note: This applies the same brightness/contrast adjustment to all 6 channels,
        # which maintains the relative relationship between pre/post images. If pre/post
        # images have very different brightness distributions, this might reduce realism
        # slightly, but ensures paired consistency. This is a modeling choice, not a bug.
        A.RandomBrightnessContrast(
            brightness_limit=0.07,
            contrast_limit=0.07,
            p=0.15
        ),
        
        # Normalization using saved statistics (6-channel mean/std)
        # Note: Images are uint8 [0, 255], stats are computed on [0, 1] normalized images
        # Using max_pixel_value=1.0 means we expect images already in [0, 1] range
        # So we first convert to float32 and divide by 255.0
        # xbd_stats['mean'] and xbd_stats['std'] must be lists/arrays of length 6
        # corresponding to [pre_R, pre_G, pre_B, post_R, post_G, post_B]
        A.Lambda(
            image=normalize_to_01_clipped,  # Use clipped version for numerical stability
            name="normalize_to_01"
        ),
        A.Normalize(
            mean=xbd_stats['mean'],
            std=xbd_stats['std'],
            max_pixel_value=1.0
        ),

        # Tensor conversion: image [6, H, W], mask [H, W] int64
        ToTensorV2()
    ])


def get_xbd_val_transforms() -> A.Compose:
    """
    xBD (6-channel) validation transforms.
    
    No augmentation, only normalization and tensor conversion.
    
    Returns:
        Albumentations Compose object for validation.
    """
    stats = load_normalization_stats()
    xbd_stats = stats['xbd']
    
    return A.Compose([
        # Normalization using saved statistics (6-channel mean/std)
        # Note: Images are uint8 [0, 255], stats are computed on [0, 1] normalized images
        # Using max_pixel_value=1.0 means we expect images already in [0, 1] range
        # So we first convert to float32 and divide by 255.0, then clamp to [0, 1]
        # xbd_stats['mean'] and xbd_stats['std'] must be lists/arrays of length 6
        # corresponding to [pre_R, pre_G, pre_B, post_R, post_G, post_B]
        A.Lambda(
            image=normalize_to_01_clipped,
            name="normalize_to_01"
        ),
        A.Normalize(
            mean=xbd_stats['mean'],
            std=xbd_stats['std'],
            max_pixel_value=1.0
        ),
        ToTensorV2()
    ])


def get_train_transforms(task: str) -> A.Compose:
    """
    Get training transforms for a given task.
    
    Args:
        task: Task name, either 'Land_Cover' (DeepGlobe) or 'Damage' (xBD).
              Also accepts 'deepglobe' or 'xbd' as alternatives.
    
    Returns:
        Albumentations Compose object for training.
    
    Raises:
        ValueError: If task name is not recognized.
    """
    task_lower = task.lower()
    
    if task_lower in ['land_cover', 'deepglobe']:
        return get_deepglobe_train_transforms()
    elif task_lower in ['damage', 'xbd']:
        return get_xbd_train_transforms()
    else:
        raise ValueError(
            f"Unknown task: {task}. "
            f"Expected 'Land_Cover'/'deepglobe' or 'Damage'/'xbd'."
        )


def get_val_transforms(task: str) -> A.Compose:
    """
    Get validation transforms for a given task.
    
    Args:
        task: Task name, either 'Land_Cover' (DeepGlobe) or 'Damage' (xBD).
              Also accepts 'deepglobe' or 'xbd' as alternatives.
    
    Returns:
        Albumentations Compose object for validation.
    
    Raises:
        ValueError: If task name is not recognized.
    """
    task_lower = task.lower()
    
    if task_lower in ['land_cover', 'deepglobe']:
        return get_deepglobe_val_transforms()
    elif task_lower in ['damage', 'xbd']:
        return get_xbd_val_transforms()
    else:
        raise ValueError(
            f"Unknown task: {task}. "
            f"Expected 'Land_Cover'/'deepglobe' or 'Damage'/'xbd'."
        )

