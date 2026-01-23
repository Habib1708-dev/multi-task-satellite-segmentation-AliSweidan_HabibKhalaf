"""
Production Training Entry Point - Multi-Task Satellite Segmentation

Main entry point for training with production defaults and optional smoke test configuration.

Features:
- Production defaults: ResNet50 + U-Net, advanced losses, Uncertainty MTL, OHEM, Early Stopping
- Curriculum Learning: Stage A (DG-only warmup) + Stage B (multi-task)
- Configurable epochs and steps for smoke testing
- Checkpoint resume support
- Advanced logging and plot verification
- GPU auto-configuration
"""

import argparse
import ast
import json
import shutil
import torch
import torch.nn as nn
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, Tuple, List, Set
import sys

from configs.base_config import BASE_CONFIG
from src.models.model import MultiTaskSegmentationModel
from src.data.dataloaders import create_dataloaders
from src.engine.trainer import train_multi_task
from src.losses.losses import compute_dg_class_weights, UncertaintyWeightedMTL
from src.utils.training_utils import create_optimizer, create_scheduler, create_early_stopping
from src.utils.logger import create_logger
from src.utils.gpu_utils import get_gpu_config, print_gpu_summary
from src.utils.plotting import (
    generate_training_plots,
    extract_tensorboard_scalars,
    export_training_results_json,
    filter_latest_run_steps,
)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Production Training for Multi-Task Satellite Segmentation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Training mode arguments
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of training epochs (default: 100 for production)"
    )
    parser.add_argument(
        "--max-steps-per-epoch",
        type=int,
        default=None,
        help="Limit training steps per epoch (None = full epoch, default for production)"
    )
    parser.add_argument(
        "--warmup-steps-per-epoch",
        type=int,
        default=None,
        help="Limit warmup steps per epoch (None = full epoch, default for production)"
    )
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=2,
        help="Number of Stage A warmup epochs (default: 2)"
    )
    parser.add_argument(
        "--max-val-steps",
        type=int,
        default=None,
        help="Limit validation batches per dataset (None = full validation, default for production)"
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Convenience flag for smoke test: epochs=2, max_steps_per_epoch=20, warmup_steps=10, max_val_steps=5"
    )
    
    # Architecture overrides (optional)
    parser.add_argument(
        "--encoder",
        type=str,
        default=None,
        choices=["resnet50", "efficientnet_b4"],
        help="Encoder type (default: from config, typically resnet50)"
    )
    parser.add_argument(
        "--decoder",
        type=str,
        default=None,
        choices=["unet", "fpn"],
        help="Decoder type (default: from config, typically unet)"
    )
    
    # Feature flags (optional overrides)
    parser.add_argument(
        "--no-uncertainty-mtl",
        action="store_true",
        help="Disable uncertainty-weighted multi-task learning"
    )
    parser.add_argument(
        "--no-ohem",
        action="store_true",
        help="Disable Online Hard Example Mining (OHEM)"
    )
    parser.add_argument(
        "--no-curriculum",
        action="store_true",
        help="Disable curriculum learning (train both tasks from start)"
    )
    parser.add_argument(
        "--no-early-stopping",
        action="store_true",
        help="Disable early stopping"
    )
    parser.add_argument(
        "--loss",
        type=str,
        default=None,
        choices=["ce_dice", "ce_dice_focal", "advanced"],
        help="Loss type for both tasks (default: from config, typically advanced)"
    )
    
    # Checkpoint management
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint file to resume training"
    )
    parser.add_argument(
        "--resume-latest",
        action="store_true",
        help="Resume from the most recent checkpoint in the run directory"
    )
    parser.add_argument(
        "--show-last-results",
        action="store_true",
        help="Print summary of the most recent checkpoint and exit"
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints",
        help="Base directory for checkpoints (default: checkpoints)"
    )
    parser.add_argument(
        "--step-checkpoint",
        action="store_true",
        help="Enable step-level checkpointing for power outage recovery"
    )
    parser.add_argument(
        "--step-checkpoint-interval",
        type=int,
        default=50,
        help="Save step checkpoint every N steps (default: 50). Only used with --step-checkpoint"
    )

    # Config override
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to custom config file (JSON or YAML)"
    )
    
    # Run name
    parser.add_argument(
        "--run-name",
        type=str,
        default="production_run",
        help="Base name for run directory (default: production_run)"
    )
    
    return parser.parse_args()


def validate_args(args):
    """Validate command line arguments."""
    errors = []
    
    if args.epochs <= 0:
        errors.append("--epochs must be > 0")
    
    if args.max_steps_per_epoch is not None and args.max_steps_per_epoch < 0:
        errors.append("--max-steps-per-epoch must be >= 0")
    
    if args.warmup_steps_per_epoch is not None and args.warmup_steps_per_epoch < 0:
        errors.append("--warmup-steps-per-epoch must be >= 0")
    
    if args.max_val_steps is not None and args.max_val_steps < 0:
        errors.append("--max-val-steps must be >= 0")
    
    if args.warmup_epochs < 0:
        errors.append("--warmup-epochs must be >= 0")
    
    if args.warmup_epochs >= args.epochs:
        errors.append(f"--warmup-epochs ({args.warmup_epochs}) must be < --epochs ({args.epochs})")
        errors.append("  Hint: For smoke tests with few epochs, try --warmup-epochs 1 or 0")
    
    if args.resume is not None and args.resume_latest:
        errors.append("Use only one of --resume or --resume-latest")

    if args.resume is not None:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            errors.append(f"Checkpoint file not found: {args.resume}")
        elif not resume_path.is_file():
            errors.append(f"Checkpoint path is not a file: {args.resume}")
    
    if args.config is not None:
        config_path = Path(args.config)
        if not config_path.exists():
            errors.append(f"Config file not found: {args.config}")
        elif not config_path.is_file():
            errors.append(f"Config path is not a file: {args.config}")
    
    if errors:
        print("Argument validation errors:")
        for error in errors:
            print(f"  - {error}")
        sys.exit(1)


def load_config(custom_config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load configuration, merging custom config with base config.
    
    Args:
        custom_config_path: Optional path to custom config file
        
    Returns:
        Merged configuration dictionary
    """
    config = BASE_CONFIG.copy()
    
    if custom_config_path is not None:
        config_path = Path(custom_config_path)
        if config_path.suffix == '.json':
            with open(config_path, 'r') as f:
                custom_config = json.load(f)
        elif config_path.suffix in ['.yaml', '.yml']:
            try:
                import yaml
                with open(config_path, 'r') as f:
                    custom_config = yaml.safe_load(f)
            except ImportError:
                raise ImportError("PyYAML is required for YAML config files. Install with: pip install pyyaml")
        else:
            raise ValueError(f"Unsupported config file format: {config_path.suffix}")
        
        # Deep merge custom config into base config
        def deep_merge(base: dict, custom: dict) -> dict:
            result = base.copy()
            for key, value in custom.items():
                if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                    result[key] = deep_merge(result[key], value)
                else:
                    result[key] = value
            return result
        
        config = deep_merge(config, custom_config)
    
    return config


def _coerce_arg_value(raw_value: str) -> Any:
    """Convert args.txt string values into Python types when possible."""
    raw_value = raw_value.strip()
    if raw_value == "":
        return raw_value
    try:
        return ast.literal_eval(raw_value)
    except (ValueError, SyntaxError):
        return raw_value


def load_saved_args(args_path: Path) -> Dict[str, Any]:
    """Load saved CLI args from args.txt into a dict."""
    if not args_path.exists():
        return {}
    saved_args: Dict[str, Any] = {}
    with open(args_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("=") or line.startswith("Command line arguments"):
                continue
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            saved_args[key.strip()] = _coerce_arg_value(value)
    return saved_args


def load_saved_config(run_dir: Path) -> Optional[Dict[str, Any]]:
    """Load saved run config.json if present (raw JSON)."""
    config_path = run_dir / "config.json"
    if not config_path.exists():
        return None
    with open(config_path, "r") as f:
        return json.load(f)


def collect_cli_overrides(argv: List[str]) -> Set[str]:
    """Detect which args were explicitly provided on the CLI."""
    flag_map = {
        "epochs": "--epochs",
        "max_steps_per_epoch": "--max-steps-per-epoch",
        "warmup_steps_per_epoch": "--warmup-steps-per-epoch",
        "warmup_epochs": "--warmup-epochs",
        "max_val_steps": "--max-val-steps",
        "smoke_test": "--smoke-test",
        "encoder": "--encoder",
        "decoder": "--decoder",
        "loss": "--loss",
        "no_uncertainty_mtl": "--no-uncertainty-mtl",
        "no_ohem": "--no-ohem",
        "no_curriculum": "--no-curriculum",
        "no_early_stopping": "--no-early-stopping",
        "step_checkpoint": "--step-checkpoint",
        "step_checkpoint_interval": "--step-checkpoint-interval",
        "config": "--config",
    }
    overrides: Set[str] = set()
    for key, flag in flag_map.items():
        if flag in argv:
            overrides.add(key)
    return overrides


def apply_saved_args(
    args: argparse.Namespace,
    saved_args: Dict[str, Any],
    overrides: Set[str]
) -> Dict[str, Tuple[Any, Any]]:
    """Apply saved args unless overridden by CLI."""
    keys_to_apply = [
        "epochs",
        "max_steps_per_epoch",
        "warmup_steps_per_epoch",
        "warmup_epochs",
        "max_val_steps",
        "smoke_test",
        "encoder",
        "decoder",
        "loss",
        "no_uncertainty_mtl",
        "no_ohem",
        "no_curriculum",
        "no_early_stopping",
        "step_checkpoint",
        "step_checkpoint_interval",
    ]
    changes: Dict[str, Tuple[Any, Any]] = {}
    for key in keys_to_apply:
        if key in saved_args and key not in overrides:
            current_value = getattr(args, key, None)
            saved_value = saved_args[key]
            if current_value != saved_value:
                setattr(args, key, saved_value)
                changes[key] = (current_value, saved_value)
    return changes


def log_resume_settings_audit(
    run_dir: Path,
    saved_args: Dict[str, Any],
    cli_overrides: Set[str],
    args: argparse.Namespace,
    config: Dict[str, Any],
    saved_config: Optional[Dict[str, Any]],
    using_saved_config: bool,
) -> None:
    """Log a resume audit to highlight mismatches."""
    print("\n" + "=" * 70)
    print("RESUME SETTINGS AUDIT")
    print("=" * 70)
    print(f"  Run directory: {run_dir}")
    print(f"  Config source: {'saved config.json' if using_saved_config else 'CLI/base config'}")

    if not saved_args:
        print("  Saved args: NOT FOUND (using current CLI/defaults)")
    else:
        print("\n  [CLI Args]")
        keys = [
            "epochs",
            "warmup_epochs",
            "max_steps_per_epoch",
            "warmup_steps_per_epoch",
            "max_val_steps",
            "loss",
            "encoder",
            "decoder",
            "no_uncertainty_mtl",
            "no_ohem",
            "no_curriculum",
            "no_early_stopping",
            "step_checkpoint",
            "step_checkpoint_interval",
            "smoke_test",
        ]
        for key in keys:
            if key not in saved_args:
                continue
            saved_val = saved_args.get(key)
            effective_val = getattr(args, key, None)
            if key in cli_overrides:
                note = "CLI override"
            else:
                note = "match" if saved_val == effective_val else "changed"
            print(f"  {key}: saved={saved_val} -> effective={effective_val} [{note}]")

    def get_nested(cfg: Dict[str, Any], path: List[str]) -> Any:
        current = cfg
        for part in path:
            if not isinstance(current, dict):
                return None
            current = current.get(part)
        return current

    if saved_config is not None:
        print("\n  [Config Flags]")
        config_keys = {
            "ohem.enabled": ["ohem", "enabled"],
            "uncertainty_mtl.enabled": ["uncertainty_mtl", "enabled"],
            "early_stopping.enabled": ["early_stopping", "enabled"],
            "use_curriculum": ["use_curriculum"],
            "curriculum_warmup_epochs": ["curriculum_warmup_epochs"],
            "warmup_epochs": ["warmup_epochs"],
            "num_epochs": ["num_epochs"],
        }
        for label, path in config_keys.items():
            saved_val = get_nested(saved_config, path)
            effective_val = get_nested(config, path)
            if saved_val != effective_val:
                print(f"  {label}: saved={saved_val} -> effective={effective_val} [changed]")
            else:
                print(f"  {label}: {effective_val} [match]")

    if config.get("num_epochs") is not None and config.get("num_epochs") != args.epochs:
        print(
            f"\n  [WARN] args.epochs ({args.epochs}) != config.num_epochs ({config.get('num_epochs')})"
        )

    print("=" * 70 + "\n")


def setup_checkpoint_dir(
    run_name: str,
    base_dir: str = "checkpoints",
    reset: bool = True
) -> Path:
    """
    Create (or reset) checkpoint directory.
    
    Args:
        run_name: Base name for the run
        base_dir: Base directory for checkpoints
        reset: If True, remove existing run directory contents
        
    Returns:
        Path to checkpoint directory
    """
    base_dir_path = Path(base_dir)
    base_dir_path.mkdir(parents=True, exist_ok=True)

    checkpoint_dir = base_dir_path / run_name
    if reset and checkpoint_dir.exists():
        shutil.rmtree(checkpoint_dir, ignore_errors=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Create subdirectories
    (checkpoint_dir / "checkpoints").mkdir(exist_ok=True)
    (checkpoint_dir / "plots").mkdir(exist_ok=True)
    (checkpoint_dir / "logs").mkdir(exist_ok=True)
    
    return checkpoint_dir


def resolve_latest_checkpoint(
    base_dir: Path,
    run_name: Optional[str] = None,
    prefer_step: bool = True
) -> Optional[Path]:
    """Resolve the most recent checkpoint path under the checkpoints base directory."""
    if not base_dir.exists():
        return None

    search_dirs = []
    if run_name:
        run_dir = base_dir / run_name
        if run_dir.exists():
            search_dirs.append(run_dir)
        search_dirs.extend([p for p in base_dir.glob(f"{run_name}_*") if p.is_dir()])
    else:
        search_dirs = [p for p in base_dir.iterdir() if p.is_dir()]

    candidates = []
    for run_dir in search_dirs:
        step_path = run_dir / "checkpoints" / "step_checkpoint.pth"
        latest_path = run_dir / "checkpoints" / "latest.pth"
        if step_path.exists():
            candidates.append((step_path, True, step_path.stat().st_mtime))
        if latest_path.exists():
            candidates.append((latest_path, False, latest_path.stat().st_mtime))

    if not candidates:
        return None

    if prefer_step:
        step_candidates = [c for c in candidates if c[1]]
        if step_candidates:
            candidates = step_candidates

    candidates.sort(key=lambda item: item[2], reverse=True)
    return candidates[0][0]


def validate_model_weights(model: nn.Module, context: str = "checkpoint") -> None:
    """Validate that all model weights are finite (no NaN/Inf).

    Args:
        model: Model to validate
        context: Context string for error messages (e.g., "checkpoint path/to/file")

    Raises:
        RuntimeError: If any parameter contains NaN or Inf values
    """
    for name, param in model.named_parameters():
        if not torch.isfinite(param.data).all():
            param_min = param.data.min().item() if torch.isfinite(param.data).any() else float('nan')
            param_max = param.data.max().item() if torch.isfinite(param.data).any() else float('nan')
            raise RuntimeError(
                f"Non-finite weights detected in {context}: parameter '{name}' "
                f"(min={param_min:.4f}, max={param_max:.4f}, shape={param.shape}). "
                f"This checkpoint may be corrupted from a previous training crash."
            )
    print(f"  Weight validation passed: all parameters finite")


def load_checkpoint_summary(checkpoint_path: Path) -> Dict[str, Any]:
    """Load a checkpoint and return summary info without restoring training state."""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    return {
        "epoch": checkpoint.get("epoch"),
        "global_step": checkpoint.get("global_step"),
        "best_scores": checkpoint.get("best_scores", {}),
        "val_metrics": checkpoint.get("val_metrics", {}),
        "is_step_checkpoint": checkpoint.get("is_step_checkpoint", False),
    }


def load_checkpoint(
    checkpoint_path: Path,
    model: MultiTaskSegmentationModel,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any] = None
) -> Tuple[int, Dict[str, float], int]:
    """
    Load checkpoint and resume training state.
    
    Args:
        checkpoint_path: Path to checkpoint file
        model: Model to load state into
        optimizer: Optimizer to load state into
        scheduler: Optional scheduler to load state into
        
    Returns:
        Tuple of (start_epoch, best_scores, global_step)
    """
    print(f"\nLoading checkpoint: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # Load model state
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print("  Model state loaded")
        # Validate loaded weights are finite (detect corrupted checkpoints)
        validate_model_weights(model, context=f"checkpoint {checkpoint_path}")
    else:
        raise ValueError("Checkpoint missing 'model_state_dict'")
    
    # Load optimizer state
    if 'optimizer_state_dict' in checkpoint:
        try:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print("  Optimizer state loaded")
        except ValueError as exc:
            print(f"  [WARN] Optimizer state not loaded: {exc}")
            print("  [WARN] Training will continue with fresh optimizer state")
    
    # Load scheduler state
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        print("  Scheduler state loaded")
    
    # Get start epoch
    start_epoch = checkpoint.get('epoch', 0) + 1
    global_step = checkpoint.get('global_step', 0)
    print(f"  Resuming from epoch {start_epoch}")
    
    # Get best scores
    best_scores = checkpoint.get('best_scores', {
        'dg_mIoU': -1.0,
        'xbd_iou_destroyed': -1.0,
        'combined': -1.0
    })
    print(f"  Best scores so far:")
    print(f"    DeepGlobe mIoU: {best_scores.get('dg_mIoU', -1.0):.4f}")
    print(f"    xBD IoU (destroyed): {best_scores.get('xbd_iou_destroyed', -1.0):.4f}")
    print(f"    Combined score: {best_scores.get('combined', -1.0):.4f}")
    
    return start_epoch, best_scores, global_step


def load_step_checkpoint(
    checkpoint_path: Path,
    model: MultiTaskSegmentationModel,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Load step-level checkpoint for mid-epoch resumption.

    Args:
        checkpoint_path: Path to step checkpoint file
        model: Model to load state into
        optimizer: Optimizer to load state into
        scheduler: Optional scheduler to load state into

    Returns:
        Dict with resumption info (epoch, step_in_epoch, global_step, best_scores, is_warmup)
    """
    import random
    import numpy as np

    print(f"\nLoading step checkpoint: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    # Verify it's a step checkpoint
    if not checkpoint.get('is_step_checkpoint', False):
        raise ValueError(f"Checkpoint is not a step checkpoint: {checkpoint_path}")

    # Load model state
    model.load_state_dict(checkpoint['model_state_dict'])
    print("  Model state loaded")
    # Validate loaded weights are finite (detect corrupted checkpoints)
    validate_model_weights(model, context=f"step checkpoint {checkpoint_path}")

    # Load optimizer state
    try:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print("  Optimizer state loaded")
    except ValueError as exc:
        print(f"  [WARN] Optimizer state not loaded: {exc}")
        print("  [WARN] Training will continue with fresh optimizer state")

    # Load scheduler state
    if scheduler is not None and checkpoint.get('scheduler_state_dict') is not None:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        print("  Scheduler state loaded")

    # Restore random states for reproducibility
    random_states = checkpoint.get('random_states', {})
    if random_states:
        if 'torch_rng_state' in random_states:
            torch.set_rng_state(random_states['torch_rng_state'])
        if 'torch_cuda_rng_state' in random_states and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(random_states['torch_cuda_rng_state'])
        if 'numpy_rng_state' in random_states:
            np.random.set_state(random_states['numpy_rng_state'])
        if 'python_rng_state' in random_states:
            random.setstate(random_states['python_rng_state'])
        print("  Random states restored")

    print(f"  Resuming from epoch {checkpoint['epoch']}, step {checkpoint['step_in_epoch'] + 1}")
    print(f"  Global step: {checkpoint['global_step']}")
    print(f"  Is warmup: {checkpoint['is_warmup']}")

    return {
        'epoch': checkpoint['epoch'],
        'step_in_epoch': checkpoint['step_in_epoch'],
        'global_step': checkpoint['global_step'],
        'best_scores': checkpoint['best_scores'],
        'is_warmup': checkpoint['is_warmup'],
        'dg_iter_count': checkpoint.get('dg_iter_count', 0),
        'xbd_iter_count': checkpoint.get('xbd_iter_count', 0),
    }


def save_config(
    config: Dict[str, Any],
    args: argparse.Namespace,
    checkpoint_dir: Path,
    resume_active: bool = False,
    preserve_existing: bool = True,
):
    """
    Save configuration and CLI arguments to checkpoint directory.
    
    Args:
        config: Configuration dictionary
        args: Parsed command line arguments
        checkpoint_dir: Checkpoint directory
    """
    # Save config as JSON (avoid overwriting original on resume)
    config_path = checkpoint_dir / "config.json"
    args_path = checkpoint_dir / "args.txt"
    if resume_active and preserve_existing and config_path.exists():
        config_path = checkpoint_dir / "config.resume.json"
        args_path = checkpoint_dir / "args.resume.txt"
        print("  [Resume] Preserving original config/args; writing resume copies")
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"  Saved config to: {config_path}")
    
    # Save CLI arguments
    with open(args_path, 'w') as f:
        f.write("Command line arguments:\n")
        f.write("=" * 80 + "\n")
        for key, value in vars(args).items():
            f.write(f"{key}: {value}\n")
    print(f"  Saved arguments to: {args_path}")


def print_training_summary(
    config: Dict[str, Any],
    args: argparse.Namespace,
    gpu_config: Dict[str, Any],
    checkpoint_dir: Path,
    use_curriculum: bool,
    warmup_epochs: int,
    start_epoch: int = 1,
    start_global_step: int = 0,
    resume_active: bool = False,
):
    """Print comprehensive training summary."""
    print("\n" + "=" * 80)
    print("TRAINING CONFIGURATION SUMMARY")
    print("=" * 80)
    
    print(f"\n[Model Architecture]")
    encoder_type = args.encoder if args.encoder else config.get("encoder_type", "resnet50")
    decoder_type = args.decoder if args.decoder else config.get("decoder_type", "unet")
    print(f"  Encoder: {encoder_type.upper()}")
    print(f"  Decoder: {decoder_type.upper()}")
    
    print(f"\n[Training Plan]")
    print(f"  Total Epochs: {args.epochs}")
    if use_curriculum:
        print(f"  Stage A (Warmup): {warmup_epochs} epochs (DeepGlobe only)")
        print(f"  Stage B (Multi-task): {args.epochs - warmup_epochs} epochs")
    else:
        print(f"  Multi-task from start: {args.epochs} epochs")
    if resume_active:
        print(f"  Resume Start Epoch: {start_epoch}")
        print(f"  Resume Global Step: {start_global_step}")
    
    if args.max_steps_per_epoch is not None:
        print(f"  Max steps per epoch: {args.max_steps_per_epoch} (smoke test mode)")
    if args.warmup_steps_per_epoch is not None:
        print(f"  Max warmup steps per epoch: {args.warmup_steps_per_epoch} (smoke test mode)")
    if args.max_val_steps is not None:
        print(f"  Max validation steps: {args.max_val_steps} (smoke test mode)")
    
    print(f"\n[Training Features]")
    print(f"  Loss Type: {config.get('loss_type_lc', 'advanced')}")
    print(f"  Uncertainty MTL: {'Enabled' if config['uncertainty_mtl']['enabled'] else 'Disabled'}")
    print(f"  OHEM: {'Enabled' if config['ohem']['enabled'] else 'Disabled'}")
    print(f"  Early Stopping: {'Enabled' if config['early_stopping']['enabled'] else 'Disabled'}")
    if config['early_stopping']['enabled']:
        print(f"    Patience: {config['early_stopping']['patience']} epochs")
        print(f"    Metric: {config['early_stopping']['metric']}")
    print(f"  Curriculum Learning: {'Enabled' if use_curriculum else 'Disabled'}")
    
    print(f"\n[GPU Configuration]")
    print(f"  GPU: {gpu_config.get('gpu_name', 'CPU')}")
    print(f"  VRAM: {gpu_config.get('gpu_memory_gb', 0):.1f} GB")
    print(f"  Batch Size: {config['batch_size_lc']}")
    print(f"\n[Optimization]")
    print(f"  Learning Rate: {config['optimizer']['lr']}")
    print(f"  Weight Decay: {config['optimizer']['weight_decay']}")
    print(f"  LR Scheduler: {config['lr_scheduler']['type']}")
    print(f"  Gradient Clipping: {config['training']['max_grad_norm']}")
    
    print(f"\n[Checkpoints & Logging]")
    print(f"  Checkpoint Directory: {checkpoint_dir}")
    print(f"  TensorBoard: {'Enabled' if config['logging']['use_tensorboard'] else 'Disabled'}")
    if config['logging']['use_tensorboard']:
        print(f"    Log Directory: {config['logging']['log_dir']}")
    
    if args.resume:
        print(f"  Resuming from: {args.resume}")
    if args.resume_latest:
        print("  Resuming from: latest checkpoint")
    
    print()


def verify_plots(
    plots_dir: Path,
    best_scores: Dict[str, float],
    log_dir: Path
) -> bool:
    """
    Verify plot accuracy by comparing with TensorBoard logs and best_scores.
    
    Args:
        plots_dir: Directory containing plot files
        best_scores: Dictionary of best scores from training
        log_dir: Directory containing TensorBoard logs
        
    Returns:
        True if verification passed, False otherwise
    """
    print("\n" + "=" * 80)
    print("PLOT VERIFICATION")
    print("=" * 80)
    
    plots_dir = Path(plots_dir)
    verification_report = []
    all_passed = True
    
    # Expected plot files
    expected_plots = [
        "loss_curves.png",
        "metrics_curves.png",
        "learning_rate.png",
        "mtl_weights.png",
        "combined_score.png",
        "final_scores.png"
    ]
    
    # Check file existence
    print("\n[File Existence Check]")
    for plot_file in expected_plots:
        plot_path = plots_dir / plot_file
        if plot_path.exists():
            print(f"  [OK] {plot_file} exists")
            verification_report.append(f"[OK] {plot_file} exists")
        else:
            print(f"  [MISSING] {plot_file} MISSING")
            verification_report.append(f"[MISSING] {plot_file} MISSING")
            all_passed = False
    
    # Extract TensorBoard scalars for comparison
    print("\n[Data Consistency Check]")
    scalars = extract_tensorboard_scalars(log_dir)
    
    if scalars:
        print(f"  Extracted {len(scalars)} scalar metrics from TensorBoard")
        
        # Verify final_scores.png matches best_scores dict
        # Note: We can't extract exact values from PNG, but we can verify the data exists
        required_metrics = ['dg_mIoU', 'xbd_iou_destroyed', 'combined']
        for metric in required_metrics:
            if metric in best_scores:
                print(f"  [OK] best_scores['{metric}'] = {best_scores[metric]:.4f}")
                verification_report.append(f"[OK] best_scores['{metric}'] = {best_scores[metric]:.4f}")
            else:
                print(f"  [MISSING] best_scores['{metric}'] MISSING")
                verification_report.append(f"[MISSING] best_scores['{metric}'] MISSING")
                all_passed = False
        
        # Verify key metrics exist in TensorBoard logs
        key_metrics = [
            'train/deepglobe/loss',
            'train/xbd/loss',
            'val/deepglobe/mIoU',
            'val/xbd/iou_destroyed'
        ]
        for metric in key_metrics:
            if metric in scalars:
                print(f"  [OK] TensorBoard metric '{metric}' found ({len(scalars[metric])} points)")
                verification_report.append(f"[OK] TensorBoard metric '{metric}' found")
            else:
                print(f"  [WARN] TensorBoard metric '{metric}' not found (may be normal)")
                verification_report.append(f"[WARN] TensorBoard metric '{metric}' not found")
        else:
            print("  [WARN] No TensorBoard data found for verification")
            verification_report.append("[WARN] No TensorBoard data found")

    # Verify JSON results file
    print("\n[JSON Results Check]")
    results_path = plots_dir / "results.json"
    if results_path.exists():
        try:
            with open(results_path, "r", encoding="utf-8") as f:
                results_json = json.load(f)
            required_keys = ["best_scores", "per_epoch", "metric_series"]
            missing = [key for key in required_keys if key not in results_json]
            if missing:
                print(f"  [WARN] results.json missing keys: {missing}")
                verification_report.append(f"[WARN] results.json missing keys: {missing}")
                all_passed = False
            else:
                print("  [OK] results.json present with required keys")
                verification_report.append("[OK] results.json present with required keys")

            if scalars and not results_json.get("per_epoch"):
                print("  [WARN] TensorBoard data found but per_epoch is empty in results.json")
                verification_report.append("[WARN] results.json per_epoch empty with TB data")
                all_passed = False

            for metric in key_metrics:
                if metric in scalars:
                    filtered = filter_latest_run_steps(scalars.get(metric, []))
                    json_series = results_json.get("metric_series", {}).get(metric, [])
                    if json_series and len(json_series) != len(filtered):
                        print(
                            f"  [WARN] results.json series length mismatch for {metric} "
                            f"(json={len(json_series)}, tb={len(filtered)})"
                        )
                        verification_report.append(
                            f"[WARN] results.json series length mismatch for {metric}"
                        )
        except Exception as exc:
            print(f"  [WARN] Failed to read results.json: {exc}")
            verification_report.append(f"[WARN] Failed to read results.json: {exc}")
            all_passed = False
    else:
        print("  [MISSING] results.json MISSING")
        verification_report.append("[MISSING] results.json MISSING")
        all_passed = False
    
    # Save verification report
    report_path = plots_dir / "verification_report.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("Plot Verification Report\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("Best Scores:\n")
        for key, value in best_scores.items():
            f.write(f"  {key}: {value:.4f}\n")
        f.write("\nVerification Results:\n")
        for line in verification_report:
            f.write(f"  {line}\n")
        f.write(f"\nOverall Status: {'PASSED' if all_passed else 'WARNINGS/FAILURES'}\n")
    
    print(f"\n  Verification report saved to: {report_path}")
    
    if all_passed:
        print("\n  [OK] All verification checks passed!")
    else:
        print("\n  [WARN] Some verification checks failed or had warnings")
    
    return all_passed


def print_gpu_memory():
    """Print current GPU memory usage."""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3  # GB
        reserved = torch.cuda.memory_reserved() / 1024**3    # GB
        print(f"  GPU Memory - Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB")


def main():
    """Main training function."""
    # Parse and validate arguments
    args = parse_args()
    cli_overrides = collect_cli_overrides(sys.argv)

    # Detect resume context and load saved run settings
    run_base = Path(args.checkpoint_dir) / args.run_name
    step_checkpoint_exists = (run_base / "checkpoints" / "step_checkpoint.pth").exists()
    resume_active = args.resume or args.resume_latest or step_checkpoint_exists
    saved_args = load_saved_args(run_base / "args.txt") if resume_active else {}
    saved_config = load_saved_config(run_base) if resume_active else None
    using_saved_config = False

    if resume_active and saved_args:
        apply_saved_args(args, saved_args, cli_overrides)

    if resume_active and saved_config is not None and "config" not in cli_overrides:
        args.config = str(run_base / "config.json")
        using_saved_config = True
    
    # Apply smoke test convenience flag
    if args.smoke_test:
        args.epochs = 2
        args.max_steps_per_epoch = 20
        args.warmup_steps_per_epoch = 10
        args.max_val_steps = 5
        # For smoke test with 2 epochs, use 1 warmup epoch so we get 1 multi-task epoch
        if args.warmup_epochs >= args.epochs:
            args.warmup_epochs = 1
        print("\n[SMOKE TEST MODE ENABLED]")
        print("  Epochs: 2")
        print(f"  Warmup epochs: {args.warmup_epochs} (Stage A: DG-only)")
        print(f"  Multi-task epochs: {args.epochs - args.warmup_epochs} (Stage B)")
        print("  Max steps per epoch: 20")
        print("  Warmup steps per epoch: 10")
        print("  Max validation steps: 5")

    validate_args(args)
    
    print("=" * 80)
    print("PRODUCTION TRAINING - MULTI-TASK SATELLITE SEGMENTATION")
    print("=" * 80)
    
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    # Auto-detect GPU and configure batch size
    gpu_config = get_gpu_config(device)
    print_gpu_summary(device)
    
    # Load configuration
    config = load_config(args.config)
    
    # Apply GPU auto-configuration
    batch_size = gpu_config['batch_size']
    config["batch_size_lc"] = batch_size
    config["batch_size_dmg"] = batch_size
    
    # Get encoder/decoder from args or config
    encoder_type = args.encoder if args.encoder else config.get("encoder_type", "resnet50")
    decoder_type = args.decoder if args.decoder else config.get("decoder_type", "unet")
    fpn_channels = config.get("fpn_channels", 256)
    
    # Adjust batch size for memory-intensive architectures
    if encoder_type == "efficientnet_b4" and decoder_type == "fpn":
        if gpu_config['memory_tier'] in ['low', 'minimal']:
            batch_size = 2
            config["batch_size_lc"] = batch_size
            config["batch_size_dmg"] = batch_size
            print(f"  [Memory optimization] Batch size reduced to {batch_size} for EfficientNet-B4 + FPN")
        elif batch_size >= 8:
            batch_size = max(4, batch_size // 2)
            config["batch_size_lc"] = batch_size
            config["batch_size_dmg"] = batch_size
            print(f"  [Memory optimization] Batch size reduced to {batch_size} for EfficientNet-B4 + FPN")
    
    # Apply loss type override with config validation warnings
    original_loss_lc = config.get("loss_type_lc", "ce_dice")
    original_loss_dmg = config.get("loss_type_dmg", "ce_dice_focal")
    
    if args.loss:
        config["loss_type_lc"] = args.loss
        config["loss_type_dmg"] = args.loss
        print(f"\n[Config Override] --loss={args.loss} overrides loss_type_lc and loss_type_dmg")
    elif config.get("use_advanced_losses", False):
        config["loss_type_lc"] = "advanced"
        config["loss_type_dmg"] = "advanced"
        
        # Print warning about config contradiction
        print(f"\n{'='*70}")
        print(f"CONFIG VALIDATION WARNING: use_advanced_losses=True")
        print(f"{'='*70}")
        print(f"  The config has use_advanced_losses=True, which OVERRIDES:")
        print(f"    - loss_type_lc: '{original_loss_lc}' -> 'advanced'")
        print(f"    - loss_type_dmg: '{original_loss_dmg}' -> 'advanced'")
        print(f"")
        print(f"  IMPORTANT: AdvancedLoss (UnifiedFocal + TopKDice + Lovasz) does NOT use")
        print(f"  CE class weights! If dg_use_class_weights=True or xbd_use_class_weights=True,")
        print(f"  those weights will be IGNORED.")
        print(f"")
        print(f"  To use CE+Dice with class weights, set:")
        print(f"    use_advanced_losses: false")
        print(f"    loss_type_lc: 'ce_dice'")
        print(f"    loss_type_dmg: 'ce_dice_focal'")
        print(f"")
        print(f"  Or override via CLI: --loss ce_dice")
        print(f"{'='*70}\n")
    
    # Apply feature flag overrides
    if args.no_uncertainty_mtl:
        config["uncertainty_mtl"]["enabled"] = False
    if args.no_ohem:
        config["ohem"]["enabled"] = False
    if args.no_early_stopping:
        config["early_stopping"]["enabled"] = False
    
    # Curriculum learning configuration
    use_curriculum = not args.no_curriculum
    warmup_epochs = args.warmup_epochs

    # Resume audit logging (after config/flag overrides)
    if resume_active:
        log_resume_settings_audit(
            run_dir=run_base,
            saved_args=saved_args,
            cli_overrides=cli_overrides,
            args=args,
            config=config,
            saved_config=saved_config,
            using_saved_config=using_saved_config,
        )
    
    # Resolve run directory and optionally reset it
    checkpoints_base = Path(args.checkpoint_dir)
    run_base = checkpoints_base / args.run_name
    reset_run_dir = not (resume_active or args.show_last_results)
    checkpoint_dir = setup_checkpoint_dir(args.run_name, args.checkpoint_dir, reset=reset_run_dir)

    # Show last results and exit if requested (no model/data setup needed)
    if args.show_last_results:
        latest_path = resolve_latest_checkpoint(
            checkpoints_base,
            run_name=args.run_name,
            prefer_step=False
        )
        if latest_path is None:
            print("No checkpoint found to summarize.")
            return
        summary = load_checkpoint_summary(latest_path)
        print("\nLatest checkpoint summary:")
        print(f"  Path: {latest_path}")
        print(f"  Epoch: {summary.get('epoch')}")
        print(f"  Global step: {summary.get('global_step')}")
        print(f"  Is step checkpoint: {summary.get('is_step_checkpoint')}")
        best_scores = summary.get("best_scores", {})
        if best_scores:
            print(f"  Best DeepGlobe mIoU: {best_scores.get('dg_mIoU', -1.0):.4f}")
            print(f"  Best xBD IoU (destroyed): {best_scores.get('xbd_iou_destroyed', -1.0):.4f}")
            print(f"  Best Combined score: {best_scores.get('combined', -1.0):.4f}")
        return
    
    # Create model
    print(f"\nCreating model with {encoder_type} encoder and {decoder_type} decoder...")
    model = MultiTaskSegmentationModel(
        encoder_pretrained=True,
        decoder_num_groups=32,
        encoder_type=encoder_type,
        decoder_type=decoder_type,
        fpn_channels=fpn_channels
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    
    # Move model to device
    model = model.to(device)
    
    # Create dataloaders
    print("\nCreating dataloaders...")
    ohem_config = config.get("ohem", {}) if config.get("ohem", {}).get("enabled", False) else None
    rare_sampling_config = config.get("rare_sampling", {}) if config.get("rare_sampling", {}).get("enabled", False) else None
    dg_train, dg_val, xbd_train, xbd_val = create_dataloaders(
        batch_size=batch_size,
        num_workers=0,  # 0 for Windows to avoid multiprocessing issues
        deepglobe_metadata_path=config["deepglobe_metadata"],
        xbd_metadata_path=config["xbd_metadata"],
        seed=42,
        ohem_config=ohem_config,
        rare_sampling_config=rare_sampling_config
    )
    
    print(f"  DeepGlobe train: {len(dg_train)} batches")
    print(f"  DeepGlobe val: {len(dg_val)} batches")
    print(f"  xBD train: {len(xbd_train)} batches")
    print(f"  xBD val: {len(xbd_val)} batches")
    
    # Compute DeepGlobe class weights
    print("\nComputing class weights...")
    dg_class_weights = None
    if config.get("dg_use_class_weights", False):
        dg_class_weights = compute_dg_class_weights(
            config["dg_class_percentages"],
            scheme=config.get("dg_weight_scheme", "log_inv"),
            k=config.get("dg_weight_k", 1.02)
        ).to(device)
    
    # Create uncertainty-weighted MTL if enabled
    uncertainty_mtl = None
    if config["uncertainty_mtl"]["enabled"]:
        print("\nCreating Uncertainty-Weighted MTL module...")
        uncertainty_mtl = UncertaintyWeightedMTL(
            num_tasks=config["uncertainty_mtl"]["num_tasks"],
            init_log_var=config["uncertainty_mtl"]["init_log_var"]
        )
        uncertainty_mtl = uncertainty_mtl.to(device)
        print(f"  UncertaintyWeightedMTL initialized with {uncertainty_mtl.num_tasks} tasks")
    
    # Create optimizer
    print("\nCreating optimizer...")
    extra_params = list(uncertainty_mtl.parameters()) if uncertainty_mtl is not None else None
    optimizer = create_optimizer(model, config, extra_params=extra_params)
    
    # Create learning rate scheduler
    print(f"\nCreating LR scheduler for {args.epochs} epochs...")
    config["lr_scheduler"]["cosine_T_max"] = args.epochs
    scheduler = create_scheduler(optimizer, config, args.epochs)
    
    # Load checkpoint if resuming
    start_epoch = 1
    start_global_step = 0
    best_scores = {
        'dg_mIoU': -1.0,
        'xbd_iou_destroyed': -1.0,
        'combined': -1.0
    }
    resume_step_state = None  # For mid-epoch resumption

    # AUTO-DETECT step checkpoint for power outage recovery
    # This happens BEFORE any explicit resume logic
    step_checkpoint_path = checkpoint_dir / "checkpoints" / "step_checkpoint.pth"
    if step_checkpoint_path.exists():
        # Check if step checkpoint is newer than latest.pth
        latest_checkpoint_path = checkpoint_dir / "checkpoints" / "latest.pth"
        step_mtime = step_checkpoint_path.stat().st_mtime
        latest_mtime = latest_checkpoint_path.stat().st_mtime if latest_checkpoint_path.exists() else 0
        
        print(f"\n{'='*60}")
        print(f"STEP CHECKPOINT DETECTED")
        print(f"{'='*60}")
        print(f"  Path: {step_checkpoint_path}")
        print(f"  Step checkpoint mtime: {datetime.fromtimestamp(step_mtime)}")
        if latest_checkpoint_path.exists():
            print(f"  Latest.pth mtime: {datetime.fromtimestamp(latest_mtime)}")
            if step_mtime > latest_mtime:
                print(f"  [INFO] Step checkpoint is NEWER than latest.pth")
            else:
                print(f"  [INFO] Step checkpoint is OLDER than latest.pth (epoch completed successfully)")
        
        # Auto-load step checkpoint if:
        # 1. --step-checkpoint flag is set, OR
        # 2. Step checkpoint is newer than latest.pth (indicates interrupted epoch)
        should_auto_load = (
            args.step_checkpoint or
            (step_mtime > latest_mtime)
        )
        
        if should_auto_load:
            print(f"\n  [AUTO-LOADING] Resuming from step checkpoint...")
            resume_step_state = load_step_checkpoint(
                step_checkpoint_path,
                model,
                optimizer,
                scheduler
            )
            start_epoch = resume_step_state.get("epoch", start_epoch)
            start_global_step = resume_step_state.get("global_step", start_global_step)
            print(f"  Will resume from step checkpoint (ignoring --resume/--resume-latest if provided)")
        else:
            print(f"  [SKIPPING] Step checkpoint exists but explicit --resume/--resume-latest takes precedence")
        print(f"{'='*60}\n")

    # Load from latest checkpoint if requested (and no step checkpoint loaded)
    auto_resume_latest = resume_active and (not args.resume and not args.resume_latest)
    if (args.resume_latest or auto_resume_latest) and resume_step_state is None:
        latest_path = resolve_latest_checkpoint(
            checkpoints_base,
            run_name=args.run_name,
            prefer_step=True
        )
        if latest_path is None:
            print("No checkpoint found to resume.")
        else:
            latest_mtime = datetime.fromtimestamp(latest_path.stat().st_mtime)
            print(f"\n[Resume Latest] Using checkpoint: {latest_path} (mtime={latest_mtime})")
            if latest_path.name == "step_checkpoint.pth":
                resume_step_state = load_step_checkpoint(
                    latest_path,
                    model,
                    optimizer,
                    scheduler
                )
                start_epoch = resume_step_state.get("epoch", start_epoch)
                start_global_step = resume_step_state.get("global_step", start_global_step)
                print("  Will resume from step checkpoint")
            else:
                start_epoch, best_scores, start_global_step = load_checkpoint(
                    latest_path,
                    model,
                    optimizer,
                    scheduler
                )
                if start_epoch >= args.epochs:
                    print(f"  Warning: Starting epoch {start_epoch} >= total epochs {args.epochs}")

    # Load from regular checkpoint if resuming (and no step checkpoint found)
    if args.resume and resume_step_state is None:
        start_epoch, best_scores, start_global_step = load_checkpoint(
            Path(args.resume),
            model,
            optimizer,
            scheduler
        )
        # Adjust num_epochs if resuming
        if start_epoch >= args.epochs:
            print(f"  Warning: Starting epoch {start_epoch} >= total epochs {args.epochs}")

    # Final resume sanity warnings (warn and continue)
    if resume_active and start_epoch > args.epochs:
        print(f"  [WARN] start_epoch ({start_epoch}) > args.epochs ({args.epochs})")
    
    # Create early stopping
    print("\nConfiguring early stopping...")
    early_stopping = create_early_stopping(config)
    
    # Create logger
    print("\nCreating TensorBoard logger...")
    run_name = f"{args.run_name}_{encoder_type}_{decoder_type}_bs{batch_size}"
    logger = create_logger(config, run_name=run_name)
    
    # Save config and arguments
    print("\nSaving configuration...")
    save_config(config, args, checkpoint_dir, resume_active=resume_active)
    
    # Print training summary
    print_training_summary(
        config,
        args,
        gpu_config,
        checkpoint_dir,
        use_curriculum,
        warmup_epochs,
        start_epoch=start_epoch,
        start_global_step=start_global_step,
        resume_active=resume_active,
    )
    
    # Extract training parameters
    training_config = config.get("training", {})
    max_grad_norm = training_config.get("max_grad_norm", 1.0)
    
    # Clear GPU cache before training
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print("GPU cache cleared")
        print("Initial GPU state:")
        print_gpu_memory()
        print()
    
    try:
        # Train
        print("\n" + "=" * 80)
        print("STARTING TRAINING")
        print("=" * 80)
        
        best_scores = train_multi_task(
            model=model,
            dg_train=dg_train,
            dg_val=dg_val,
            xbd_train=xbd_train,
            xbd_val=xbd_val,
            optimizer=optimizer,
            num_epochs=args.epochs,
            device=device,
            checkpoint_dir=checkpoint_dir / "checkpoints",
            seed=42,
            lr=config["optimizer"]["lr"],
            weight_decay=config["optimizer"]["weight_decay"],
            max_steps_per_epoch=args.max_steps_per_epoch,
            use_curriculum=use_curriculum,
            warmup_epochs=warmup_epochs,
            warmup_steps_per_epoch=args.warmup_steps_per_epoch,
            validate_xbd_during_warmup=False,
            save_combined_during_warmup=False,
            dg_class_weights=dg_class_weights,
            max_grad_norm=max_grad_norm,
            scheduler=scheduler,
            early_stopping=early_stopping,
            logger=logger,
            max_val_steps=args.max_val_steps,
            config=config,
            uncertainty_mtl=uncertainty_mtl,
            step_checkpoint_enabled=args.step_checkpoint,
            step_checkpoint_interval=args.step_checkpoint_interval,
            resume_step_state=resume_step_state,
            start_epoch=start_epoch,
            start_global_step=start_global_step,
            best_scores=best_scores,
        )
        
        # Final memory check
        if torch.cuda.is_available():
            print("\nFinal GPU state:")
            print_gpu_memory()
        
        print("\n" + "=" * 80)
        print("TRAINING COMPLETE - SUCCESS!")
        print("=" * 80)
        print(f"\nBest Scores:")
        print(f"  DeepGlobe mIoU: {best_scores['dg_mIoU']:.4f}")
        print(f"  xBD IoU (destroyed): {best_scores['xbd_iou_destroyed']:.4f}")
        print(f"  Combined score: {best_scores['combined']:.4f}")
        
        print(f"\nCheckpoints saved to: {checkpoint_dir / 'checkpoints'}")
        
        # Generate training plots
        if config["logging"]["use_tensorboard"] and logger is not None:
            print(f"\nView training logs:")
            print(f"  tensorboard --logdir={config['logging']['log_dir']}")
            print(f"  Then open: http://localhost:6006")
            
            # Generate plots from TensorBoard logs
            plots_dir = checkpoint_dir / "plots"
            if hasattr(logger, 'log_dir'):
                log_dir = Path(logger.log_dir)
            else:
                log_base = Path(config["logging"]["log_dir"])
                if log_base.exists():
                    event_files = list(log_base.glob("**/events.out.tfevents.*"))
                    if event_files:
                        log_dir = max(event_files, key=lambda p: p.stat().st_mtime).parent
                    else:
                        log_dir = log_base
                else:
                    log_dir = log_base
            
            # Generate plots
            plot_success = generate_training_plots(
                log_dir=log_dir,
                best_scores=best_scores,
                output_dir=plots_dir,
                run_name=run_name
            )

            # Export per-epoch results to JSON (for robust plotting later)
            export_training_results_json(
                log_dir=log_dir,
                best_scores=best_scores,
                output_dir=plots_dir,
                run_name=run_name
            )
            
            # Verify plots
            if plot_success:
                verify_plots(plots_dir, best_scores, log_dir)
        
        print(f"\nConfiguration Used:")
        print(f"  Encoder: {encoder_type}")
        print(f"  Decoder: {decoder_type}")
        print(f"  GPU: {gpu_config['gpu_name']}")
        print(f"  VRAM: {gpu_config['gpu_memory_gb']:.1f} GB")
        print(f"  Batch Size: {batch_size}")
        print(f"  Loss Type: {config.get('loss_type_lc', 'advanced')}")
        print(f"  Uncertainty MTL: {'Enabled' if uncertainty_mtl else 'Disabled'}")
        print(f"  OHEM: {'Enabled' if config['ohem']['enabled'] else 'Disabled'}")
        print(f"  Early Stopping: {'Enabled' if config['early_stopping']['enabled'] else 'Disabled'}")
        print(f"  Curriculum Learning: {'Enabled' if use_curriculum else 'Disabled'}")
        
        print("\n[OK] Training completed successfully!")
        
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print("\n" + "=" * 80)
            print("OUT OF MEMORY ERROR")
            print("=" * 80)
            print(f"\nError: {e}")
            print(f"\nCurrent batch size: {batch_size}")
            print("\nRecommendations:")
            if batch_size > 4:
                print(f"  1. Reduce batch size to {batch_size // 2}")
            print("  2. Close other GPU applications")
            print("  3. Try: set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True")
            print("  4. Restart Python to clear GPU memory")
            print("  5. Check if AMP is working (should see FP16 tensors)")
            
            if torch.cuda.is_available():
                print("\nGPU state at crash:")
                print_gpu_memory()
        else:
            raise
    finally:
        # Close logger
        if logger is not None:
            logger.close()


if __name__ == "__main__":
    main()
