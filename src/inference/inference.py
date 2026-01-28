# src/inference/inference.py
"""Segmentation inference engine for DeepGlobe and xBD tasks.

This module provides a unified interface for running inference on:
- DeepGlobe land cover segmentation (Task A): Single RGB image -> 7-class mask
- xBD damage assessment (Task B): Pre/post disaster image pair -> 5-class mask
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..models.model import MultiTaskSegmentationModel


# =============================================================================
# CONSTANTS
# =============================================================================

# Expected input dimensions
EXPECTED_TILE_SIZE = 512
DEEPGLOBE_CHANNELS = 3
XBD_CHANNELS = 6  # Pre (3) + Post (3) concatenated

# DeepGlobe class definitions (7 classes)
DEEPGLOBE_CLASSES = {
    0: "Urban",
    1: "Agriculture",
    2: "Rangeland",
    3: "Forest",
    4: "Water",
    5: "Barren",
    6: "Unknown",
}

# DeepGlobe class colors (RGB) - matching original dataset colors
DEEPGLOBE_COLORS = {
    0: (0, 255, 255),    # Urban - Cyan
    1: (255, 255, 0),    # Agriculture - Yellow
    2: (255, 0, 255),    # Rangeland - Magenta
    3: (0, 255, 0),      # Forest - Green
    4: (0, 0, 255),      # Water - Blue
    5: (255, 255, 255),  # Barren - White
    6: (0, 0, 0),        # Unknown - Black
}

# xBD damage class definitions (5 classes)
XBD_CLASSES = {
    0: "Background",
    1: "No Damage",
    2: "Minor Damage",
    3: "Major Damage",
    4: "Destroyed",
}

# xBD damage class colors (RGB) - following standard damage assessment colors
XBD_COLORS = {
    0: (0, 0, 0),        # Background - Black
    1: (0, 255, 0),      # No Damage - Green
    2: (255, 255, 0),    # Minor Damage - Yellow
    3: (255, 165, 0),    # Major Damage - Orange
    4: (255, 0, 0),      # Destroyed - Red
}


# =============================================================================
# VALIDATION ERRORS
# =============================================================================

class InferenceValidationError(Exception):
    """Raised when input validation fails."""
    pass


class ImageSizeError(InferenceValidationError):
    """Raised when image dimensions don't match expected size."""
    pass


class ImageChannelError(InferenceValidationError):
    """Raised when image channels don't match expected count."""
    pass


class CheckpointError(Exception):
    """Raised when checkpoint loading fails."""
    pass


# =============================================================================
# SEGMENTATION INFERENCE ENGINE
# =============================================================================

class SegmentationInference:
    """Inference engine for multi-task satellite segmentation.

    This class provides methods for running inference on:
    - DeepGlobe land cover segmentation (single RGB image)
    - xBD damage assessment (pre/post disaster image pair)

    Attributes:
        model: The loaded multi-task segmentation model.
        device: The device (CPU/CUDA) for inference.
        normalization_stats: Per-channel normalization statistics.
        tile_size: Expected input tile size (default 512x512).

    Example:
        >>> engine = SegmentationInference("checkpoints/best_model.pth")
        >>> mask, colored = engine.predict_land_cover("image.png")
        >>> mask, colored = engine.predict_damage("pre.png", "post.png")
    """

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
        encoder_type: str = "resnet50",
        decoder_type: str = "unet",
        tile_size: int = EXPECTED_TILE_SIZE,
    ):
        """Initialize the inference engine.

        Args:
            checkpoint_path: Path to model checkpoint (.pth file).
                If None, model is initialized with random weights.
            device: Device for inference ('cuda', 'cpu', or None for auto-detect).
            encoder_type: Encoder architecture ('resnet50' or 'efficientnet_b4').
            decoder_type: Decoder architecture ('unet' or 'fpn').
            tile_size: Expected input tile size (must match training config).

        Raises:
            CheckpointError: If checkpoint cannot be loaded.
            FileNotFoundError: If checkpoint path doesn't exist.
        """
        self.tile_size = tile_size
        self.encoder_type = encoder_type
        self.decoder_type = decoder_type

        # Auto-detect device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Load normalization statistics
        self.normalization_stats = self._load_normalization_stats()

        # Initialize model
        self.model = self._initialize_model(checkpoint_path)
        
        # Set up output directories
        self._setup_output_directories()

    def _setup_output_directories(self) -> None:
        """Create output directories for saving generated masks."""
        base_dir = Path(__file__).parent / "outputs"
        self.output_dir_deepglobe = base_dir / "deepglobe"
        self.output_dir_xbd = base_dir / "xbd"
        
        # Create directories if they don't exist
        self.output_dir_deepglobe.mkdir(parents=True, exist_ok=True)
        self.output_dir_xbd.mkdir(parents=True, exist_ok=True)

    def _load_normalization_stats(self) -> Dict:
        """Load normalization statistics from JSON file.

        Returns:
            Dictionary with 'deepglobe' and 'xbd' normalization stats.

        Raises:
            FileNotFoundError: If normalization stats file not found.
        """
        # Path relative to this file: src/inference/inference.py -> data/metadata/
        stats_path = Path(__file__).parent.parent.parent / "data" / "metadata" / "normalization_stats.json"

        if not stats_path.exists():
            raise FileNotFoundError(
                f"Normalization stats file not found at: {stats_path.resolve()}. "
                f"Please ensure the file exists."
            )

        with open(stats_path, "r") as f:
            stats = json.load(f)

        # Validate required keys
        for key in ["deepglobe", "xbd"]:
            if key not in stats:
                raise ValueError(f"Missing '{key}' in normalization stats.")
            if "mean" not in stats[key] or "std" not in stats[key]:
                raise ValueError(f"Missing 'mean' or 'std' for '{key}' in normalization stats.")

        return stats

    def _initialize_model(
        self,
        checkpoint_path: Optional[Union[str, Path]]
    ) -> MultiTaskSegmentationModel:
        """Initialize and optionally load model from checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file, or None for random weights.

        Returns:
            Initialized model in eval mode.

        Raises:
            CheckpointError: If checkpoint loading fails.
            FileNotFoundError: If checkpoint path doesn't exist.
        """
        # Initialize model architecture
        model = MultiTaskSegmentationModel(
            encoder_pretrained=False,  # Don't load ImageNet weights for inference
            encoder_type=self.encoder_type,
            decoder_type=self.decoder_type,
        )

        # Load checkpoint if provided
        if checkpoint_path is not None:
            checkpoint_path = Path(checkpoint_path)

            if not checkpoint_path.exists():
                raise FileNotFoundError(
                    f"Checkpoint not found at: {checkpoint_path.resolve()}"
                )

            try:
                # Load checkpoint with weights_only=False to allow scheduler objects
                # This is safe for locally created checkpoints
                checkpoint = torch.load(
                    checkpoint_path, 
                    map_location=self.device,
                    weights_only=False
                )

                # Handle different checkpoint formats
                if "model_state_dict" in checkpoint:
                    state_dict = checkpoint["model_state_dict"]
                elif "state_dict" in checkpoint:
                    state_dict = checkpoint["state_dict"]
                else:
                    # Assume checkpoint is the state dict itself
                    state_dict = checkpoint

                model.load_state_dict(state_dict)
                print(f"Loaded checkpoint from: {checkpoint_path}")

            except Exception as e:
                raise CheckpointError(
                    f"Failed to load checkpoint from {checkpoint_path}: {e}"
                )

        # Move to device and set eval mode
        model = model.to(self.device)
        model.eval()

        return model

    def _validate_image_size(
        self,
        image: np.ndarray,
        image_name: str = "image"
    ) -> None:
        """Validate that image has expected dimensions.

        Args:
            image: Image array with shape (H, W, C) or (H, W).
            image_name: Name for error messages.

        Raises:
            ImageSizeError: If image dimensions don't match tile_size.
        """
        if len(image.shape) == 3:
            h, w, _ = image.shape
        elif len(image.shape) == 2:
            h, w = image.shape
        else:
            raise ImageSizeError(
                f"{image_name} must be 2D (H, W) or 3D (H, W, C), got shape {image.shape}"
            )

        if h != self.tile_size or w != self.tile_size:
            raise ImageSizeError(
                f"{image_name} must be {self.tile_size}x{self.tile_size}, "
                f"got {h}x{w}. Please resize or tile your images."
            )

    def _validate_channels(
        self,
        image: np.ndarray,
        expected_channels: int,
        image_name: str = "image"
    ) -> None:
        """Validate that image has expected number of channels.

        Args:
            image: Image array with shape (H, W, C).
            expected_channels: Expected number of channels.
            image_name: Name for error messages.

        Raises:
            ImageChannelError: If channel count doesn't match expected.
        """
        if len(image.shape) != 3:
            raise ImageChannelError(
                f"{image_name} must have 3 dimensions (H, W, C), got shape {image.shape}"
            )

        actual_channels = image.shape[2]
        if actual_channels != expected_channels:
            raise ImageChannelError(
                f"{image_name} must have {expected_channels} channels, "
                f"got {actual_channels} channels."
            )

    def _load_image(self, image_input: Union[str, Path, np.ndarray]) -> np.ndarray:
        """Load image from path or validate numpy array.

        Args:
            image_input: Path to image file or numpy array (H, W, C) in RGB format.
                Supports .png, .jpg, .jpeg, and .npz files.

        Returns:
            Image as numpy array (H, W, C) in uint8 format.
            For .npz files, returns the concatenated image (H, W, 6) for xBD.

        Raises:
            FileNotFoundError: If image path doesn't exist.
            ValueError: If image format is invalid.
        """
        if isinstance(image_input, (str, Path)):
            image_path = Path(image_input)
            if not image_path.exists():
                raise FileNotFoundError(f"Image not found at: {image_path.resolve()}")

            # Handle .npz files (for xBD pre+post concatenated images)
            if image_path.suffix.lower() == '.npz':
                npz_data = np.load(image_path)
                if 'image' in npz_data:
                    image = npz_data['image']
                elif 'pre' in npz_data and 'post' in npz_data:
                    # If separate pre and post, concatenate them
                    pre = npz_data['pre']
                    post = npz_data['post']
                    image = np.concatenate([pre, post], axis=2)
                else:
                    # Try to get the first array
                    keys = list(npz_data.keys())
                    if keys:
                        image = npz_data[keys[0]]
                    else:
                        raise ValueError(f"No valid image data found in npz file: {image_path}")
                
                # Ensure uint8 format
                if image.dtype != np.uint8:
                    if image.max() <= 1.0:
                        image = (image * 255).astype(np.uint8)
                    else:
                        image = image.astype(np.uint8)
                
                npz_data.close()
            else:
                # Load image using PIL (automatically handles various formats)
                image = Image.open(image_path).convert("RGB")
                image = np.array(image)

        elif isinstance(image_input, np.ndarray):
            image = image_input.copy()

            # Convert to uint8 if float
            if image.dtype in [np.float32, np.float64]:
                if image.max() <= 1.0:
                    image = (image * 255).astype(np.uint8)
                else:
                    image = image.astype(np.uint8)
        else:
            raise ValueError(
                f"image_input must be a path (str/Path) or numpy array, "
                f"got {type(image_input)}"
            )

        return image

    def _normalize_image(
        self,
        image: np.ndarray,
        task: str
    ) -> torch.Tensor:
        """Normalize image using per-channel statistics.

        Args:
            image: Image array (H, W, C) in uint8 [0, 255].
            task: Task name ('deepglobe' or 'xbd').

        Returns:
            Normalized tensor (1, C, H, W) ready for model input.
        """
        # Convert to float32 [0, 1]
        image_float = image.astype(np.float32) / 255.0
        image_float = np.clip(image_float, 0.0, 1.0)

        # Get normalization statistics
        stats = self.normalization_stats[task]
        mean = np.array(stats["mean"], dtype=np.float32)
        std = np.array(stats["std"], dtype=np.float32)

        # Normalize: (x - mean) / std
        image_normalized = (image_float - mean) / std

        # Convert to tensor: (H, W, C) -> (C, H, W) -> (1, C, H, W)
        tensor = torch.from_numpy(image_normalized).permute(2, 0, 1).unsqueeze(0)
        tensor = tensor.to(self.device)

        return tensor

    def _class_mask_to_colored(
        self,
        mask: np.ndarray,
        color_map: Dict[int, Tuple[int, int, int]]
    ) -> np.ndarray:
        """Convert class mask to colored RGB image.

        Args:
            mask: Class mask array (H, W) with integer class IDs.
            color_map: Dictionary mapping class ID to RGB tuple.

        Returns:
            Colored mask array (H, W, 3) in uint8.
        """
        h, w = mask.shape
        colored = np.zeros((h, w, 3), dtype=np.uint8)

        for class_id, color in color_map.items():
            colored[mask == class_id] = color

        return colored

    def predict_land_cover(
        self,
        image: Union[str, Path, np.ndarray],
        return_probabilities: bool = False,
    ) -> Union[
        Tuple[np.ndarray, np.ndarray],
        Tuple[np.ndarray, np.ndarray, np.ndarray]
    ]:
        """Predict land cover segmentation from a single RGB image.

        This method performs inference for Task A (DeepGlobe land cover).

        Args:
            image: Input image as:
                - Path to image file (str or Path)
                - Numpy array (H, W, 3) in RGB format, uint8 [0, 255]
            return_probabilities: If True, also return class probabilities.

        Returns:
            Tuple of:
                - mask: Class prediction array (H, W) with values 0-6
                - colored_mask: RGB visualization (H, W, 3)
                - probabilities (optional): Class probabilities (H, W, 7)

        Raises:
            ImageSizeError: If image is not 512x512.
            ImageChannelError: If image doesn't have 3 channels.
            FileNotFoundError: If image path doesn't exist.

        Example:
            >>> engine = SegmentationInference("checkpoint.pth")
            >>> mask, colored = engine.predict_land_cover("satellite_image.png")
            >>> print(f"Classes found: {np.unique(mask)}")
        """
        # Load and validate image
        image_array = self._load_image(image)
        self._validate_image_size(image_array, "DeepGlobe image")
        self._validate_channels(image_array, DEEPGLOBE_CHANNELS, "DeepGlobe image")

        # Normalize and convert to tensor
        input_tensor = self._normalize_image(image_array, "deepglobe")

        # Run inference
        with torch.no_grad():
            logits = self.model.forward("deepglobe", input_tensor)  # (1, 7, H, W)
            probabilities = F.softmax(logits, dim=1)  # (1, 7, H, W)
            predictions = logits.argmax(dim=1)  # (1, H, W)

        # Convert to numpy
        mask = predictions.squeeze(0).cpu().numpy().astype(np.uint8)  # (H, W)
        probs = probabilities.squeeze(0).cpu().numpy()  # (7, H, W)

        # Create colored mask
        colored_mask = self._class_mask_to_colored(mask, DEEPGLOBE_COLORS)

        if return_probabilities:
            # Transpose probabilities to (H, W, 7)
            probs = probs.transpose(1, 2, 0)
            return mask, colored_mask, probs

        return mask, colored_mask

    def predict_damage(
        self,
        pre_image: Union[str, Path, np.ndarray],
        post_image: Optional[Union[str, Path, np.ndarray]] = None,
        return_probabilities: bool = False,
    ) -> Union[
        Tuple[np.ndarray, np.ndarray],
        Tuple[np.ndarray, np.ndarray, np.ndarray]
    ]:
        """Predict damage assessment from pre/post disaster image pair.

        This method performs inference for Task B (xBD damage assessment).

        Args:
            pre_image: Pre-disaster image or .npz file containing concatenated image:
                - Path to image file (str or Path) - single image or .npz file
                - Path to .npz file with 'image' key containing (H, W, 6) concatenated pre+post
                - Numpy array (H, W, 3) in RGB format, uint8 [0, 255]
            post_image: Post-disaster image (optional if pre_image is .npz):
                - Path to image file (str or Path)
                - Numpy array (H, W, 3) in RGB format, uint8 [0, 255]
                - If pre_image is .npz, this is ignored
            return_probabilities: If True, also return class probabilities.

        Returns:
            Tuple of:
                - mask: Class prediction array (H, W) with values 0-4
                - colored_mask: RGB visualization (H, W, 3)
                - probabilities (optional): Class probabilities (H, W, 5)

        Raises:
            ImageSizeError: If images are not 512x512.
            ImageChannelError: If images don't have expected channels.
            FileNotFoundError: If image paths don't exist.

        Example:
            >>> engine = SegmentationInference("checkpoint.pth")
            >>> # Using separate pre/post images
            >>> mask, colored = engine.predict_damage("pre.png", "post.png")
            >>> # Using .npz file with concatenated image
            >>> mask, colored = engine.predict_damage("pre_post.npz")
            >>> print(f"Damage classes found: {np.unique(mask)}")
        """
        # Check if pre_image is an .npz file
        pre_path = Path(pre_image) if isinstance(pre_image, (str, Path)) else None
        
        if pre_path and pre_path.suffix.lower() == '.npz':
            # Load concatenated image from .npz file
            combined = self._load_image(pre_image)
            self._validate_image_size(combined, "xBD image")
            self._validate_channels(combined, XBD_CHANNELS, "xBD image")
        else:
            # Load and validate pre-disaster image
            pre_array = self._load_image(pre_image)
            self._validate_image_size(pre_array, "Pre-disaster image")
            self._validate_channels(pre_array, DEEPGLOBE_CHANNELS, "Pre-disaster image")

            # Load and validate post-disaster image
            if post_image is None:
                raise ValueError(
                    "post_image is required when pre_image is not an .npz file. "
                    "For .npz files, only pre_image is needed."
                )
            post_array = self._load_image(post_image)
            self._validate_image_size(post_array, "Post-disaster image")
            self._validate_channels(post_array, DEEPGLOBE_CHANNELS, "Post-disaster image")

            # Concatenate pre and post images: (H, W, 3) + (H, W, 3) -> (H, W, 6)
            combined = np.concatenate([pre_array, post_array], axis=2)

        # Normalize and convert to tensor
        input_tensor = self._normalize_image(combined, "xbd")

        # Run inference
        with torch.no_grad():
            logits = self.model.forward("xbd", input_tensor)  # (1, 5, H, W)
            probabilities = F.softmax(logits, dim=1)  # (1, 5, H, W)
            predictions = logits.argmax(dim=1)  # (1, H, W)

        # Convert to numpy
        mask = predictions.squeeze(0).cpu().numpy().astype(np.uint8)  # (H, W)
        probs = probabilities.squeeze(0).cpu().numpy()  # (5, H, W)

        # Create colored mask
        colored_mask = self._class_mask_to_colored(mask, XBD_COLORS)

        if return_probabilities:
            # Transpose probabilities to (H, W, 5)
            probs = probs.transpose(1, 2, 0)
            return mask, colored_mask, probs

        return mask, colored_mask

    def predict(
        self,
        task: str,
        image_path: Union[str, Path],
        post_image_path: Optional[Union[str, Path]] = None,
        output_filename: Optional[str] = None,
        save_output: bool = True,
        return_probabilities: bool = False,
    ) -> Union[
        Tuple[np.ndarray, np.ndarray],
        Tuple[np.ndarray, np.ndarray, np.ndarray]
    ]:
        """Unified prediction method for both tasks.
        
        This is a convenience method that automatically handles:
        - Task A (DeepGlobe): Single image input
        - Task B (xBD): Pre/post image pair input
        - Automatic saving to appropriate output folder
        
        Args:
            task: Task type - 'a', 'A', 'deepglobe' for Task A, or 'b', 'B', 'xbd' for Task B.
            image_path: Path to input image(s):
                - For Task A: Single RGB image path
                - For Task B: Pre-disaster image path
            post_image_path: Required for Task B - path to post-disaster image.
                Ignored for Task A.
            output_filename: Optional custom filename for saved mask.
                If None, generates filename from input image name.
            save_output: If True, automatically saves colored mask to output folder.
            return_probabilities: If True, also return class probabilities.
        
        Returns:
            Tuple of:
                - mask: Class prediction array (H, W)
                - colored_mask: RGB visualization (H, W, 3)
                - probabilities (optional): Class probabilities (H, W, num_classes)
        
        Raises:
            ValueError: If task is not recognized or missing required images.
            ImageSizeError: If images are not 512x512.
            ImageChannelError: If images don't have expected channels.
            FileNotFoundError: If image paths don't exist.
        
        Example:
            >>> engine = SegmentationInference("checkpoint.pth")
            >>> # Task A (DeepGlobe) - single image
            >>> mask, colored = engine.predict("a", "satellite_image.png")
            >>> # Task B (xBD) - pre/post pair
            >>> mask, colored = engine.predict("b", "pre.png", "post.png")
        """
        task_lower = task.lower()
        
        # Determine task type
        if task_lower in ["a", "deepglobe", "task_a"]:
            # Task A: DeepGlobe land cover segmentation
            if post_image_path is not None:
                raise ValueError(
                    "Task A (DeepGlobe) requires only one image. "
                    "Do not provide post_image_path for Task A."
                )
            
            result = self.predict_land_cover(
                image_path, 
                return_probabilities=return_probabilities
            )
            
            if return_probabilities:
                mask, colored_mask, probs = result
            else:
                mask, colored_mask = result
            
            # Save output if requested
            if save_output:
                if output_filename is None:
                    # Generate filename from input image
                    input_name = Path(image_path).stem
                    output_filename = f"{input_name}_landcover_mask.png"
                
                output_path = self.output_dir_deepglobe / output_filename
                save_colored_mask(colored_mask, output_path)
                print(f"Saved DeepGlobe mask to: {output_path}")
            
            if return_probabilities:
                return mask, colored_mask, probs
            return mask, colored_mask
            
        elif task_lower in ["b", "xbd", "task_b"]:
            # Task B: xBD damage assessment
            # Check if image_path is an .npz file (contains both pre and post)
            image_path_obj = Path(image_path) if isinstance(image_path, (str, Path)) else None
            is_npz = image_path_obj and image_path_obj.suffix.lower() == '.npz'
            
            if is_npz:
                # .npz file contains concatenated pre+post image
                if post_image_path is not None:
                    print("Note: .npz file detected, ignoring post_image_path (using concatenated image from .npz)")
                result = self.predict_damage(
                    image_path,
                    post_image=None,  # Not needed for .npz
                    return_probabilities=return_probabilities
                )
            else:
                # Separate pre and post images
                if post_image_path is None:
                    raise ValueError(
                        "Task B (xBD) requires either:\n"
                        "  - A single .npz file with concatenated pre+post image, OR\n"
                        "  - Two separate images (pre and post).\n"
                        "Please provide post_image_path or use a .npz file."
                    )
                result = self.predict_damage(
                    image_path,
                    post_image_path,
                    return_probabilities=return_probabilities
                )
            
            if return_probabilities:
                mask, colored_mask, probs = result
            else:
                mask, colored_mask = result
            
            # Save output if requested
            if save_output:
                if output_filename is None:
                    # Generate filename from input images
                    pre_name = Path(image_path).stem
                    post_name = Path(post_image_path).stem
                    output_filename = f"{pre_name}_{post_name}_damage_mask.png"
                
                output_path = self.output_dir_xbd / output_filename
                save_colored_mask(colored_mask, output_path)
                print(f"Saved xBD mask to: {output_path}")
            
            if return_probabilities:
                return mask, colored_mask, probs
            return mask, colored_mask
            
        else:
            raise ValueError(
                f"Unknown task '{task}'. "
                "Use 'a'/'A'/'deepglobe' for Task A (DeepGlobe) or "
                "'b'/'B'/'xbd' for Task B (xBD)."
            )

    def get_class_names(self, task: str) -> Dict[int, str]:
        """Get class names for a task.

        Args:
            task: Task name ('deepglobe' or 'xbd').

        Returns:
            Dictionary mapping class ID to class name.

        Raises:
            ValueError: If task is not recognized.
        """
        task_lower = task.lower()
        if task_lower == "deepglobe":
            return DEEPGLOBE_CLASSES.copy()
        elif task_lower == "xbd":
            return XBD_CLASSES.copy()
        else:
            raise ValueError(
                f"Unknown task '{task}'. Expected 'deepglobe' or 'xbd'."
            )

    def get_class_colors(self, task: str) -> Dict[int, Tuple[int, int, int]]:
        """Get class colors for a task.

        Args:
            task: Task name ('deepglobe' or 'xbd').

        Returns:
            Dictionary mapping class ID to RGB color tuple.

        Raises:
            ValueError: If task is not recognized.
        """
        task_lower = task.lower()
        if task_lower == "deepglobe":
            return DEEPGLOBE_COLORS.copy()
        elif task_lower == "xbd":
            return XBD_COLORS.copy()
        else:
            raise ValueError(
                f"Unknown task '{task}'. Expected 'deepglobe' or 'xbd'."
            )

    def compute_class_statistics(
        self,
        mask: np.ndarray,
        task: str
    ) -> Dict[str, Dict]:
        """Compute per-class statistics from a prediction mask.

        Args:
            mask: Prediction mask array (H, W) with integer class IDs.
            task: Task name ('deepglobe' or 'xbd').

        Returns:
            Dictionary with class statistics:
                {
                    "class_name": {
                        "class_id": int,
                        "pixel_count": int,
                        "percentage": float
                    },
                    ...
                }
        """
        class_names = self.get_class_names(task)
        total_pixels = mask.size

        stats = {}
        for class_id, class_name in class_names.items():
            pixel_count = int(np.sum(mask == class_id))
            percentage = (pixel_count / total_pixels) * 100

            stats[class_name] = {
                "class_id": class_id,
                "pixel_count": pixel_count,
                "percentage": round(percentage, 2),
            }

        return stats

    @property
    def expected_tile_size(self) -> int:
        """Return the expected input tile size."""
        return self.tile_size

    @property
    def deepglobe_num_classes(self) -> int:
        """Return number of classes for DeepGlobe task."""
        return len(DEEPGLOBE_CLASSES)

    @property
    def xbd_num_classes(self) -> int:
        """Return number of classes for xBD task."""
        return len(XBD_CLASSES)


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def create_inference_engine(
    checkpoint_path: Optional[Union[str, Path]] = None,
    device: Optional[str] = None,
) -> SegmentationInference:
    """Factory function to create an inference engine.

    Args:
        checkpoint_path: Path to model checkpoint.
        device: Device for inference ('cuda', 'cpu', or None for auto).

    Returns:
        Configured SegmentationInference instance.
    """
    return SegmentationInference(
        checkpoint_path=checkpoint_path,
        device=device,
    )


def save_colored_mask(
    mask: np.ndarray,
    output_path: Union[str, Path],
) -> None:
    """Save a colored mask to file.

    Args:
        mask: Colored mask array (H, W, 3) in uint8.
        output_path: Path to save the image.
    """
    Image.fromarray(mask).save(output_path)


def create_legend_image(
    task: str,
    cell_size: int = 30,
    font_size: int = 12,
) -> np.ndarray:
    """Create a legend image showing class colors and names.

    Args:
        task: Task name ('deepglobe' or 'xbd').
        cell_size: Size of color cell in pixels.
        font_size: Font size for text (not used in simple version).

    Returns:
        Legend image as numpy array (H, W, 3).
    """
    if task.lower() == "deepglobe":
        classes = DEEPGLOBE_CLASSES
        colors = DEEPGLOBE_COLORS
    elif task.lower() == "xbd":
        classes = XBD_CLASSES
        colors = XBD_COLORS
    else:
        raise ValueError(f"Unknown task '{task}'")

    num_classes = len(classes)
    # Simple legend: color block + class name
    legend_width = 200
    legend_height = num_classes * cell_size

    legend = np.ones((legend_height, legend_width, 3), dtype=np.uint8) * 255

    for class_id, class_name in classes.items():
        y_start = class_id * cell_size
        y_end = y_start + cell_size

        # Draw color block
        legend[y_start:y_end, 0:cell_size] = colors[class_id]

        # Add border
        legend[y_start:y_end, cell_size-1:cell_size] = (0, 0, 0)
        legend[y_end-1:y_end, 0:cell_size] = (0, 0, 0)

    return legend
