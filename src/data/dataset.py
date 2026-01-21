# src/data/dataset.py
"""PyTorch Dataset classes for DeepGlobe and xBD datasets."""

import numpy as np
import torch
from pathlib import Path
from torch.utils.data import Dataset
from PIL import Image

from .transforms.transforms import (
    get_deepglobe_train_transforms,
    get_deepglobe_val_transforms,
    get_xbd_train_transforms,
    get_xbd_val_transforms
)


class DeepGlobeDataset(Dataset):
    """Dataset for DeepGlobe land cover segmentation.
    
    Loads 3-channel RGB images and single-channel integer masks.
    """
    
    def __init__(self, metadata_df, transform=None, split='train'):
        """Initialize DeepGlobe dataset.
        
        Args:
            metadata_df: DataFrame with 'file_path' and 'mask_path' columns
            transform: Optional Albumentations transform (if None, uses default for split)
            split: 'train' or 'valid' (determines default transforms)
        """
        self.metadata_df = metadata_df.reset_index(drop=True)
        self.split = split
        
        # Log dataset initialization
        print(f"    DeepGlobeDataset({split}): {len(self.metadata_df)} tiles loaded")
        
        # NOTE: No filtering based on ignore_index ratio is performed here.
        # If filtering was done during preprocessing, it should have been done before
        # creating the metadata CSV. All tiles in metadata_df are included.
        
        if transform is None:
            if split == 'train':
                self.transform = get_deepglobe_train_transforms()
            else:
                self.transform = get_deepglobe_val_transforms()
        else:
            self.transform = transform
    
    def __len__(self):
        return len(self.metadata_df)
    
    def __getitem__(self, idx):
        row = self.metadata_df.iloc[idx]
        image_path = Path(row['file_path'])
        mask_path = Path(row['mask_path'])
        
        # Load image (3-channel RGB)
        image = np.array(Image.open(image_path).convert('RGB'), dtype=np.uint8)
        
        # Load mask (single-channel integer)
        mask = np.array(Image.open(mask_path), dtype=np.int64)

        # Guard against NaN/Inf and invalid class ids in raw data
        if not np.isfinite(image).all():
            image = np.nan_to_num(image, nan=0.0, posinf=255.0, neginf=0.0).astype(np.uint8)
        if not np.isfinite(mask).all():
            mask = np.nan_to_num(mask, nan=0.0, posinf=6.0, neginf=0.0).astype(np.int64)
        if mask.min() < 0 or mask.max() > 6:
            print(f"[WARN] DeepGlobe mask out of range at idx={idx}: "
                  f"min={mask.min()} max={mask.max()} (clipping to [0,6])")
            mask = np.clip(mask, 0, 6).astype(np.int64)
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image, mask=mask)
            image = transformed['image']
            mask = transformed['mask']
        
        # Ensure mask is torch.long (int64) for CrossEntropyLoss compatibility
        if isinstance(mask, torch.Tensor):
            mask = mask.long()
        elif isinstance(mask, np.ndarray):
            mask = torch.from_numpy(mask).long()
        
        # Return index for OHEM loss tracking
        return image, mask, idx


class XBDDataset(Dataset):
    """Dataset for xBD building damage segmentation.
    
    Loads 6-channel images (pre+post RGB) and single-channel integer masks.
    """
    
    def __init__(self, metadata_df, transform=None, split='train'):
        """Initialize xBD dataset.
        
        Args:
            metadata_df: DataFrame with 'file_path' and 'mask_path' columns
            transform: Optional Albumentations transform (if None, uses default for split)
            split: 'train' or 'val' (determines default transforms)
        """
        self.metadata_df = metadata_df.reset_index(drop=True)
        self.split = split
        
        if transform is None:
            if split == 'train':
                self.transform = get_xbd_train_transforms()
            else:
                self.transform = get_xbd_val_transforms()
        else:
            self.transform = transform
    
    def __len__(self):
        return len(self.metadata_df)
    
    def __getitem__(self, idx):
        row = self.metadata_df.iloc[idx]
        image_path = Path(row['file_path'])
        mask_path = Path(row['mask_path'])
        
        # Load 6-channel image from .npz
        if image_path.suffix == '.npz':
            # Use context manager to safely close file handle
            with np.load(image_path) as image_data:
                # Assume key is 'image' or first array
                if 'image' in image_data:
                    image = image_data['image']
                else:
                    image = image_data[image_data.files[0]]
            
            # Handle dtype conversion properly (avoid data corruption)
            if image.dtype == np.float32 or image.dtype == np.float64:
                # Float in [0, 1] range - convert to uint8 [0, 255]
                if image.max() <= 1.0:
                    image = (image * 255.0).astype(np.uint8)
                else:
                    # Float in [0, 255] range - clamp and convert
                    image = np.clip(image, 0, 255).astype(np.uint8)
            elif image.dtype in [np.int16, np.int32, np.int64]:
                # Integer types - clamp to [0, 255] and convert
                image = np.clip(image, 0, 255).astype(np.uint8)
            elif image.dtype == np.uint8:
                # Already uint8 - no conversion needed
                pass
            else:
                # Unknown dtype - try safe conversion
                image = np.clip(image, 0, 255).astype(np.uint8)
            
            # Ensure correct shape: [H, W, 6]
            if len(image.shape) == 3 and image.shape[2] == 6:
                pass  # Correct shape [H, W, 6]
            elif len(image.shape) == 3 and image.shape[0] == 6:
                image = np.transpose(image, (1, 2, 0))  # [6, H, W] -> [H, W, 6]
            else:
                raise ValueError(f"Unexpected image shape: {image.shape}, expected [H, W, 6]")
        else:
            raise ValueError(f"Expected .npz file for xBD, got {image_path.suffix}")
        
        # Load mask (single-channel integer)
        mask = np.array(Image.open(mask_path), dtype=np.int64)

        # Guard against NaN/Inf and invalid class ids in raw data
        if not np.isfinite(image).all():
            image = np.nan_to_num(image, nan=0.0, posinf=255.0, neginf=0.0).astype(np.uint8)
        if not np.isfinite(mask).all():
            mask = np.nan_to_num(mask, nan=0.0, posinf=4.0, neginf=0.0).astype(np.int64)
        if mask.min() < 0 or mask.max() > 4:
            print(f"[WARN] xBD mask out of range at idx={idx}: "
                  f"min={mask.min()} max={mask.max()} (clipping to [0,4])")
            mask = np.clip(mask, 0, 4).astype(np.int64)
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image, mask=mask)
            image = transformed['image']
            mask = transformed['mask']
        
        # Ensure mask is torch.long (int64) for CrossEntropyLoss compatibility
        if isinstance(mask, torch.Tensor):
            mask = mask.long()
        elif isinstance(mask, np.ndarray):
            mask = torch.from_numpy(mask).long()
        
        # Return index for OHEM loss tracking
        return image, mask, idx

