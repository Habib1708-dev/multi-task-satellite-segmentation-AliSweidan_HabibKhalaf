"""
Training utilities including:
- Learning rate schedulers with warmup
- Early stopping
- Optimizer factory
- GPU auto-configuration
"""

import torch
import torch.nn as nn
from itertools import chain
from torch.optim import Optimizer, AdamW, Adam, SGD
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    ReduceLROnPlateau,
    StepLR,
    ExponentialLR,
    LambdaLR,
    _LRScheduler
)
from typing import Dict, Any, Optional

# Import GPU utilities
from .gpu_utils import get_gpu_config, apply_gpu_config, get_gpu_info, print_gpu_summary


class WarmupScheduler(_LRScheduler):
    """
    Learning rate scheduler with linear warmup followed by another scheduler.

    Args:
        optimizer: Wrapped optimizer
        warmup_epochs: Number of epochs for linear warmup
        warmup_start_lr: Starting learning rate for warmup
        after_scheduler: Scheduler to use after warmup (optional)
    """

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_epochs: int,
        warmup_start_lr: float = 1e-6,
        after_scheduler: Optional[_LRScheduler] = None
    ):
        self.warmup_epochs = warmup_epochs
        self.warmup_start_lr = warmup_start_lr
        self.after_scheduler = after_scheduler
        self.base_lrs = [group['lr'] for group in optimizer.param_groups]
        self.finished_warmup = False
        super().__init__(optimizer)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            # Linear warmup
            alpha = self.last_epoch / self.warmup_epochs
            return [
                self.warmup_start_lr + (base_lr - self.warmup_start_lr) * alpha
                for base_lr in self.base_lrs
            ]
        else:
            if not self.finished_warmup and self.after_scheduler is not None:
                self.finished_warmup = True
                # Initialize after_scheduler's epoch counter
                self.after_scheduler.last_epoch = self.last_epoch - self.warmup_epochs

            if self.after_scheduler is not None:
                return self.after_scheduler.get_last_lr()
            else:
                return self.base_lrs

    def step(self, epoch=None):
        if self.last_epoch >= self.warmup_epochs and self.after_scheduler is not None:
            self.after_scheduler.step(epoch)
        super().step(epoch)


def create_optimizer(
    model: nn.Module,
    config: Dict[str, Any],
    extra_params: Optional[Any] = None
) -> Optimizer:
    """
    Create optimizer from config

    Args:
        model: Model to optimize
        config: Configuration dictionary with 'optimizer' section

    Returns:
        Optimizer instance
    """
    opt_config = config.get("optimizer", {})

    opt_type = opt_config.get("type", "adamw").lower()
    lr = opt_config.get("lr", 3e-4)
    weight_decay = opt_config.get("weight_decay", 1e-4)

    params = model.parameters()
    if extra_params is not None:
        params = chain(model.parameters(), extra_params)

    if opt_type == "adamw":
        betas = tuple(opt_config.get("adamw_betas", [0.9, 0.999]))
        eps = opt_config.get("adamw_eps", 1e-8)
        optimizer = AdamW(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay
        )
    elif opt_type == "adam":
        betas = tuple(opt_config.get("adamw_betas", [0.9, 0.999]))
        eps = opt_config.get("adamw_eps", 1e-8)
        optimizer = Adam(
            params,
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay
        )
    elif opt_type == "sgd":
        momentum = opt_config.get("sgd_momentum", 0.9)
        nesterov = opt_config.get("sgd_nesterov", True)
        optimizer = SGD(
            params,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov
        )
    else:
        raise ValueError(f"Unknown optimizer type: {opt_type}")

    print(f"Optimizer: {opt_type.upper()} (lr={lr}, weight_decay={weight_decay})")
    return optimizer


def create_scheduler(
    optimizer: Optimizer,
    config: Dict[str, Any],
    num_epochs: int
) -> Optional[_LRScheduler]:
    """
    Create learning rate scheduler from config

    Args:
        optimizer: Optimizer to schedule
        config: Configuration dictionary with 'lr_scheduler' section
        num_epochs: Total number of training epochs

    Returns:
        Scheduler instance or None if disabled
    """
    scheduler_config = config.get("lr_scheduler", {})

    if not scheduler_config.get("enabled", False):
        print("LR Scheduler: Disabled (constant learning rate)")
        return None

    scheduler_type = scheduler_config.get("type", "cosine").lower()
    warmup_epochs = scheduler_config.get("warmup_epochs", 0)
    warmup_start_lr = scheduler_config.get("warmup_start_lr", 1e-6)

    # Create base scheduler (after warmup)
    after_scheduler = None

    if scheduler_type == "cosine":
        T_max = scheduler_config.get("cosine_T_max", num_epochs)
        eta_min = scheduler_config.get("cosine_eta_min", 1e-6)
        # Adjust T_max for warmup
        T_max_adjusted = max(T_max - warmup_epochs, 1)
        after_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=T_max_adjusted,
            eta_min=eta_min
        )
        print(f"LR Scheduler: CosineAnnealingLR (T_max={T_max_adjusted}, eta_min={eta_min}, warmup={warmup_epochs})")

    elif scheduler_type == "plateau":
        patience = scheduler_config.get("plateau_patience", 5)
        factor = scheduler_config.get("plateau_factor", 0.5)
        metric = scheduler_config.get("plateau_metric", "combined_score")
        after_scheduler = ReduceLROnPlateau(
            optimizer,
            mode='max',  # Assuming higher is better for our metrics
            patience=patience,
            factor=factor,
            verbose=True
        )
        print(f"LR Scheduler: ReduceLROnPlateau (patience={patience}, factor={factor}, metric={metric}, warmup={warmup_epochs})")
        # Note: ReduceLROnPlateau doesn't support warmup wrapper cleanly
        # Return it directly and handle warmup separately
        if warmup_epochs > 0:
            print("WARNING: ReduceLROnPlateau does not support warmup wrapper. Using only ReduceLROnPlateau.")
        return after_scheduler

    elif scheduler_type == "step":
        step_size = scheduler_config.get("step_size", 10)
        gamma = scheduler_config.get("step_gamma", 0.1)
        after_scheduler = StepLR(
            optimizer,
            step_size=step_size,
            gamma=gamma
        )
        print(f"LR Scheduler: StepLR (step_size={step_size}, gamma={gamma}, warmup={warmup_epochs})")

    elif scheduler_type == "exponential":
        gamma = scheduler_config.get("exp_gamma", 0.95)
        after_scheduler = ExponentialLR(
            optimizer,
            gamma=gamma
        )
        print(f"LR Scheduler: ExponentialLR (gamma={gamma}, warmup={warmup_epochs})")

    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")

    # Wrap with warmup if needed
    if warmup_epochs > 0:
        scheduler = WarmupScheduler(
            optimizer,
            warmup_epochs=warmup_epochs,
            warmup_start_lr=warmup_start_lr,
            after_scheduler=after_scheduler
        )
    else:
        scheduler = after_scheduler

    return scheduler


class EarlyStopping:
    """
    Early stopping to stop training when a monitored metric stops improving.

    Args:
        patience: Number of epochs with no improvement after which training will be stopped
        min_delta: Minimum change in monitored value to qualify as an improvement
        metric_name: Name of the metric being monitored
        mode: 'max' if higher is better, 'min' if lower is better
        verbose: Whether to print messages
    """

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        metric_name: str = "combined_score",
        mode: str = "max",
        verbose: bool = True
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.metric_name = metric_name
        self.mode = mode
        self.verbose = verbose

        self.counter = 0
        self.best_score = None
        self.early_stop = False

        if mode == "max":
            self.is_better = lambda new, best: new > best + min_delta
            self.best_score = -float('inf')
        elif mode == "min":
            self.is_better = lambda new, best: new < best - min_delta
            self.best_score = float('inf')
        else:
            raise ValueError(f"mode must be 'max' or 'min', got {mode}")

    def __call__(self, metric_value: float, epoch: int) -> bool:
        """
        Check if training should stop

        Args:
            metric_value: Current value of the monitored metric
            epoch: Current epoch number

        Returns:
            True if training should stop, False otherwise
        """
        if self.is_better(metric_value, self.best_score):
            # Improvement
            if self.verbose:
                print(f"EarlyStopping: {self.metric_name} improved from {self.best_score:.6f} to {metric_value:.6f}")
            self.best_score = metric_value
            self.counter = 0
        else:
            # No improvement
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping: No improvement for {self.counter}/{self.patience} epochs (best={self.best_score:.6f}, current={metric_value:.6f})")

            if self.counter >= self.patience:
                if self.verbose:
                    print(f"EarlyStopping: Patience exceeded. Stopping at epoch {epoch}.")
                self.early_stop = True

        return self.early_stop

    def reset(self):
        """Reset the early stopping state"""
        self.counter = 0
        self.best_score = -float('inf') if self.mode == "max" else float('inf')
        self.early_stop = False


def setup_training_config(
    config: Dict[str, Any],
    device: Optional[torch.device] = None,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Setup training configuration with automatic GPU detection.

    This is a convenience function that applies GPU-detected settings
    to the configuration and prints a summary.

    Args:
        config: Training configuration dictionary
        device: Target device. If None, auto-detects CUDA availability.
        verbose: Whether to print configuration summary

    Returns:
        Updated configuration dictionary with GPU-optimized settings
    """
    # Determine device if not specified
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Apply GPU configuration
    config = apply_gpu_config(config, device=device, verbose=verbose)

    return config


def create_early_stopping(config: Dict[str, Any]) -> Optional[EarlyStopping]:
    """
    Create early stopping from config

    Args:
        config: Configuration dictionary with 'early_stopping' section

    Returns:
        EarlyStopping instance or None if disabled
    """
    es_config = config.get("early_stopping", {})

    if not es_config.get("enabled", False):
        print("Early Stopping: Disabled")
        return None

    patience = es_config.get("patience", 15)
    min_delta = es_config.get("min_delta", 0.0001)
    metric = es_config.get("metric", "combined_score")

    # Determine mode based on metric name
    mode = "max"  # Most metrics are "higher is better"
    if "loss" in metric.lower():
        mode = "min"

    early_stopping = EarlyStopping(
        patience=patience,
        min_delta=min_delta,
        metric_name=metric,
        mode=mode,
        verbose=True
    )

    print(f"Early Stopping: Enabled (patience={patience}, min_delta={min_delta}, metric={metric}, mode={mode})")
    return early_stopping
