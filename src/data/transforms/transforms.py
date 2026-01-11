"""
Task-safe data augmentation pipelines for DeepGlobe and xBD datasets.

This module provides augmentation pipelines that respect mask boundaries
and apply appropriate transforms for 3-channel (DeepGlobe) and 6-channel (xBD) inputs.
"""

import json
from pathlib import Path
from typing import Dict, Any

import albumentations as A
from albumentations.pytorch import ToTensorV2


def load_normalization_stats() -> Dict[str, Any]:
    """Load normalization statistics from JSON file.
    
    Returns:
        Dictionary containing mean and std for 'deepglobe' and 'xbd' datasets.
    
    Raises:
        FileNotFoundError: If normalization_stats.json is not found.
    """
    # Path resolution: from src/data/transforms/transforms.py to root/data/metadata/normalization_stats.json
    stats_path = Path(__file__).parent.parent.parent.parent / "data" / "metadata" / "normalization_stats.json"
    
    if not stats_path.exists():
        raise FileNotFoundError(
            f"Normalization stats file not found at: {stats_path}. "
            f"Please ensure the file exists."
        )
    
    with open(stats_path, 'r') as f:
        return json.load(f)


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
        A.GaussNoise(
            var_limit=(0.0, 10.0),  # Works on 0-255 scale
            p=0.10
        ),
        
        # Normalization using saved statistics
        A.Normalize(
            mean=deepglobe_stats['mean'],
            std=deepglobe_stats['std'],
            max_pixel_value=255.0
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
        A.Normalize(
            mean=deepglobe_stats['mean'],
            std=deepglobe_stats['std'],
            max_pixel_value=255.0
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
        A.RandomBrightnessContrast(
            brightness_limit=0.07,
            contrast_limit=0.07,
            p=0.15
        ),
        
        # Normalization using saved statistics (6-channel mean/std)
        # Note: xbd_stats['mean'] and xbd_stats['std'] must be lists/arrays of length 6
        # corresponding to [pre_R, pre_G, pre_B, post_R, post_G, post_B]
        A.Normalize(
            mean=xbd_stats['mean'],
            std=xbd_stats['std'],
            max_pixel_value=255.0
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
        # Note: xbd_stats['mean'] and xbd_stats['std'] must be lists/arrays of length 6
        # corresponding to [pre_R, pre_G, pre_B, post_R, post_G, post_B]
        A.Normalize(
            mean=xbd_stats['mean'],
            std=xbd_stats['std'],
            max_pixel_value=255.0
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

