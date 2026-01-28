"""
Logging utilities for training
Supports TensorBoard and optional Weights & Biases integration
"""

import torch
from pathlib import Path
from typing import Optional, Dict, Any
from torch.utils.tensorboard import SummaryWriter


class TrainingLogger:
    """
    Unified logger for training that supports TensorBoard and optional WandB.

    Args:
        log_dir: Directory to save logs
        use_tensorboard: Enable TensorBoard logging
        use_wandb: Enable Weights & Biases logging
        project_name: Project name for WandB (required if use_wandb=True)
        run_name: Run name for WandB (optional)
        config: Configuration dict to log (optional)
    """

    def __init__(
        self,
        log_dir: str = "runs/",
        use_tensorboard: bool = True,
        use_wandb: bool = False,
        project_name: Optional[str] = None,
        run_name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None
    ):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.use_tensorboard = use_tensorboard
        self.use_wandb = use_wandb

        # Initialize TensorBoard
        self.tb_writer = None
        if self.use_tensorboard:
            self.tb_writer = SummaryWriter(log_dir=str(self.log_dir))
            print(f"TensorBoard logging enabled: {self.log_dir}")

        # Initialize Weights & Biases (optional)
        self.wandb_run = None
        if self.use_wandb:
            try:
                import wandb
                if project_name is None:
                    raise ValueError("project_name required for WandB logging")
                self.wandb_run = wandb.init(
                    project=project_name,
                    name=run_name,
                    config=config
                )
                print(f"W&B logging enabled: project={project_name}")
            except ImportError:
                print("WARNING: wandb not installed. Disabling W&B logging.")
                print("Install with: pip install wandb")
                self.use_wandb = False

    def log_scalar(self, tag: str, value: float, step: int):
        """Log a scalar value"""
        if self.tb_writer is not None:
            self.tb_writer.add_scalar(tag, value, step)

        if self.use_wandb and self.wandb_run is not None:
            import wandb
            wandb.log({tag: value}, step=step)

    def log_scalars(self, main_tag: str, tag_scalar_dict: Dict[str, float], step: int):
        """Log multiple scalars with a common prefix"""
        if self.tb_writer is not None:
            self.tb_writer.add_scalars(main_tag, tag_scalar_dict, step)

        if self.use_wandb and self.wandb_run is not None:
            import wandb
            log_dict = {f"{main_tag}/{k}": v for k, v in tag_scalar_dict.items()}
            wandb.log(log_dict, step=step)

    def log_image(self, tag: str, image: torch.Tensor, step: int):
        """
        Log an image

        Args:
            tag: Image tag
            image: Image tensor (C, H, W) or (B, C, H, W)
            step: Global step
        """
        if self.tb_writer is not None:
            self.tb_writer.add_image(tag, image, step)

        if self.use_wandb and self.wandb_run is not None:
            import wandb
            # Convert to numpy for WandB
            img_np = image.cpu().numpy()
            wandb.log({tag: wandb.Image(img_np)}, step=step)

    def log_histogram(self, tag: str, values: torch.Tensor, step: int):
        """Log a histogram of values"""
        if self.tb_writer is not None:
            self.tb_writer.add_histogram(tag, values, step)

        if self.use_wandb and self.wandb_run is not None:
            import wandb
            wandb.log({tag: wandb.Histogram(values.cpu().numpy())}, step=step)

    def log_text(self, tag: str, text: str, step: int):
        """Log text"""
        if self.tb_writer is not None:
            self.tb_writer.add_text(tag, text, step)

        if self.use_wandb and self.wandb_run is not None:
            import wandb
            wandb.log({tag: text}, step=step)

    def log_learning_rate(self, lr: float, step: int):
        """Log current learning rate"""
        self.log_scalar("training/learning_rate", lr, step)

    def log_train_metrics(self, metrics: Dict[str, float], step: int, task: str = ""):
        """
        Log training metrics

        Args:
            metrics: Dictionary of metrics
            step: Global step
            task: Optional task name prefix (e.g., "deepglobe", "xbd")
        """
        prefix = f"train/{task}" if task else "train"
        for key, value in metrics.items():
            self.log_scalar(f"{prefix}/{key}", value, step)

    def log_val_metrics(self, metrics: Dict[str, float], epoch: int, task: str = ""):
        """
        Log validation metrics

        Args:
            metrics: Dictionary of metrics
            epoch: Epoch number
            task: Optional task name prefix (e.g., "deepglobe", "xbd")
        """
        prefix = f"val/{task}" if task else "val"
        
        # Only log scalar metrics (skip per-class lists)
        scalar_keys = ['mIoU', 'dice_macro', 'pixel_accuracy', 
                       'iou_macro', 'iou_destroyed', 'iou_major',
                       'dice_macro', 'dice_destroyed', 'dice_major']
        
        for key in scalar_keys:
            if key in metrics:
                value = metrics[key]
                # Convert to float if needed, skip if not scalar
                try:
                    if isinstance(value, (int, float)):
                        self.log_scalar(f"{prefix}/{key}", float(value), epoch)
                    elif hasattr(value, 'item'):  # torch.Tensor scalar
                        self.log_scalar(f"{prefix}/{key}", float(value.item()), epoch)
                except (ValueError, TypeError):
                    # Skip if conversion fails (likely not a scalar)
                    continue

    def close(self):
        """Close all loggers"""
        if self.tb_writer is not None:
            self.tb_writer.close()
            print("TensorBoard writer closed")

        if self.use_wandb and self.wandb_run is not None:
            import wandb
            wandb.finish()
            print("W&B run finished")

    def __enter__(self):
        """Context manager entry"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.close()


def create_logger(config: Dict[str, Any], run_name: Optional[str] = None) -> Optional[TrainingLogger]:
    """
    Factory function to create a logger from config

    Args:
        config: Configuration dictionary with 'logging' section
        run_name: Optional run name for WandB

    Returns:
        TrainingLogger instance or None if logging disabled
    """
    logging_config = config.get("logging", {})

    use_tensorboard = logging_config.get("use_tensorboard", False)
    use_wandb = logging_config.get("use_wandb", False)

    if not use_tensorboard and not use_wandb:
        print("No logging enabled (TensorBoard and W&B both disabled)")
        return None

    log_dir = logging_config.get("log_dir", "runs/")

    logger = TrainingLogger(
        log_dir=log_dir,
        use_tensorboard=use_tensorboard,
        use_wandb=use_wandb,
        project_name="multi-task-segmentation" if use_wandb else None,
        run_name=run_name,
        config=config if use_wandb else None
    )

    return logger
