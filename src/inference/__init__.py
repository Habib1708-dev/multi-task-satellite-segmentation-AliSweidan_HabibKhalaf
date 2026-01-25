# src/inference/__init__.py
"""Inference module for multi-task satellite segmentation.

This module provides easy-to-use inference capabilities for:
- Task A (DeepGlobe): Land cover segmentation from single RGB images
- Task B (xBD): Damage assessment from pre/post disaster image pairs

Example usage:
    from src.inference import SegmentationInference

    # Initialize with checkpoint
    engine = SegmentationInference(checkpoint_path="checkpoints/best_model.pth")

    # Unified interface - Task A (DeepGlobe)
    mask, colored_mask = engine.predict("a", "path/to/image.png")
    
    # Unified interface - Task B (xBD)
    mask, colored_mask = engine.predict("b", "path/to/pre.png", "path/to/post.png")

    # Or use specific methods
    mask, colored_mask = engine.predict_land_cover("path/to/image.png")
    mask, colored_mask = engine.predict_damage("path/to/pre.png", "path/to/post.png")
"""

from src.inference.inference import (
    SegmentationInference,
    save_colored_mask,
    create_inference_engine,
)

__all__ = ["SegmentationInference", "save_colored_mask", "create_inference_engine"]
