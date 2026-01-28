"""Training engine for multi-task segmentation."""

from .trainer import train_multi_task, validate, CheckpointManager

__all__ = ['train_multi_task', 'validate', 'CheckpointManager']

