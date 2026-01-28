"""
Test/Evaluation Script - Multi-Task Satellite Segmentation

Evaluates a trained model on test sets for both DeepGlobe and xBD tasks.
Generates comprehensive metrics, predictions, and visualizations.

Usage:
    python test.py --checkpoint checkpoints/production_run_20260119_173011/checkpoints/best_combined.pth
    python test.py --checkpoint best_combined.pth --batch-size 16 --save-predictions
    python test.py --checkpoint best_combined.pth --max-samples 100  # Quick test
"""

import argparse
import json
import torch
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, Tuple
import sys

from configs.base_config import BASE_CONFIG
from src.models.model import MultiTaskSegmentationModel
from src.data.dataset import DeepGlobeDataset, XBDDataset
from src.data.indexing.splits import get_deepglobe_split, get_xbd_split
from src.data.transforms import get_deepglobe_val_transforms, get_xbd_val_transforms
from src.utils.metrics import MetricAccumulator
from src.utils.gpu_utils import get_gpu_config, print_gpu_summary
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Test/Evaluate trained model on test sets",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Checkpoint selection (either --checkpoint or --latest required)
    checkpoint_group = parser.add_mutually_exclusive_group(required=True)
    checkpoint_group.add_argument(
        "--checkpoint",
        type=str,
        help="Path to checkpoint file (.pth) to load"
    )
    checkpoint_group.add_argument(
        "--latest",
        action="store_true",
        help="Automatically use the most recent checkpoint from checkpoints/ directory"
    )
    
    # Test configuration
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size for testing (default: auto-detect from GPU)"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of samples to test (None = full test set)"
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Convenience flag for smoke test: max-samples=10, batch-size=4, no visualizations"
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Number of data loader workers (0 for Windows compatibility)"
    )
    
    # Output options
    parser.add_argument(
        "--output-dir",
        type=str,
        default="test_results",
        help="Directory to save test results"
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Save prediction visualizations for sample images"
    )
    parser.add_argument(
        "--num-visualizations",
        type=int,
        default=10,
        help="Number of sample predictions to visualize (if --save-predictions)"
    )
    
    # Model architecture (must match training)
    parser.add_argument(
        "--encoder",
        type=str,
        default=None,
        choices=["resnet50", "efficientnet_b4"],
        help="Encoder type (default: try to infer from checkpoint)"
    )
    parser.add_argument(
        "--decoder",
        type=str,
        default=None,
        choices=["unet", "fpn"],
        help="Decoder type (default: try to infer from checkpoint)"
    )
    
    # Config override
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to custom config file (JSON or YAML)"
    )
    
    return parser.parse_args()


def find_latest_checkpoint(checkpoints_dir: Path = Path("checkpoints"), checkpoint_type: str = "best_combined") -> Optional[Path]:
    """
    Find the most recent checkpoint by scanning timestamped directories.
    
    Args:
        checkpoints_dir: Base directory containing checkpoint runs
        checkpoint_type: Type of checkpoint to find ('best_combined', 'best_dg_miou', 'best_xbd_destroyed')
        
    Returns:
        Path to the latest checkpoint file, or None if not found
    """
    if not checkpoints_dir.exists():
        return None
    
    # Find all timestamped checkpoint directories
    checkpoint_dirs = []
    for item in checkpoints_dir.iterdir():
        if item.is_dir() and (item / "checkpoints").exists():
            checkpoint_file = item / "checkpoints" / f"{checkpoint_type}.pth"
            if checkpoint_file.exists():
                checkpoint_dirs.append((item, checkpoint_file))
    
    if not checkpoint_dirs:
        return None
    
    # Sort by modification time (newest first)
    checkpoint_dirs.sort(key=lambda x: x[0].stat().st_mtime, reverse=True)
    
    return checkpoint_dirs[0][1]


def validate_args(args):
    """Validate command line arguments."""
    errors = []
    
    # Note: --latest is handled in main() before calling validate_args
    # At this point, args.checkpoint should already be set if --latest was used
    if args.checkpoint:
        checkpoint_path = Path(args.checkpoint)
        if not checkpoint_path.exists():
            errors.append(f"Checkpoint file not found: {args.checkpoint}")
        elif not checkpoint_path.is_file():
            errors.append(f"Checkpoint path is not a file: {args.checkpoint}")
    
    if args.batch_size is not None and args.batch_size <= 0:
        errors.append("--batch-size must be > 0")
    
    if args.max_samples is not None and args.max_samples <= 0:
        errors.append("--max-samples must be > 0")
    
    if args.num_visualizations < 0:
        errors.append("--num-visualizations must be >= 0")
    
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


def infer_architecture_from_checkpoint(checkpoint_path: Path, config: Dict[str, Any]) -> Tuple[str, str]:
    """
    Try to infer encoder and decoder types from checkpoint or config.
    
    Args:
        checkpoint_path: Path to checkpoint file
        config: Configuration dictionary
        
    Returns:
        Tuple of (encoder_type, decoder_type)
    """
    encoder_type = config.get("encoder_type", "resnet50")
    decoder_type = config.get("decoder_type", "unet")
    
    # Try to load checkpoint metadata
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        if 'config' in checkpoint:
            checkpoint_config = checkpoint['config']
            if 'encoder_type' in checkpoint_config:
                encoder_type = checkpoint_config['encoder_type']
            if 'decoder_type' in checkpoint_config:
                decoder_type = checkpoint_config['decoder_type']
    except Exception as e:
        print(f"  Warning: Could not infer architecture from checkpoint: {e}")
        print(f"  Using defaults: encoder={encoder_type}, decoder={decoder_type}")
    
    return encoder_type, decoder_type


def load_checkpoint(
    checkpoint_path: Path,
    model: MultiTaskSegmentationModel,
    device: torch.device
) -> Dict[str, Any]:
    """
    Load checkpoint and return metadata.
    
    Args:
        checkpoint_path: Path to checkpoint file
        model: Model to load state into
        device: Device to load checkpoint on
        
    Returns:
        Dictionary with checkpoint metadata (epoch, best_scores, etc.)
    """
    print(f"\nLoading checkpoint: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Load model state
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print("  Model state loaded successfully")
    else:
        raise ValueError("Checkpoint missing 'model_state_dict'")
    
    # Extract metadata
    metadata = {
        'epoch': checkpoint.get('epoch', -1),
        'best_scores': checkpoint.get('best_scores', {}),
        'config': checkpoint.get('config', {})
    }
    
    print(f"  Checkpoint epoch: {metadata['epoch']}")
    if metadata['best_scores']:
        print(f"  Best scores from training:")
        for key, value in metadata['best_scores'].items():
            print(f"    {key}: {value:.4f}")
    
    return metadata


def create_test_dataloaders(
    config: Dict[str, Any],
    batch_size: int,
    num_workers: int = 0,
    max_samples: Optional[int] = None
) -> Tuple[DataLoader, DataLoader]:
    """
    Create test dataloaders for DeepGlobe and xBD.
    
    Args:
        config: Configuration dictionary
        batch_size: Batch size for test loaders
        num_workers: Number of worker processes
        max_samples: Maximum number of samples (None = full test set)
        
    Returns:
        Tuple of (dg_test, xbd_test) DataLoaders
    """
    print("\n[Creating Test DataLoaders]")
    
    # Load DeepGlobe test split
    print("\n[DeepGlobe Test Split]")
    dg_test_df = get_deepglobe_split('test', config.get('deepglobe_metadata'))
    print(f"  Test split: {len(dg_test_df)} samples")
    
    # Limit samples if requested
    if max_samples is not None and len(dg_test_df) > max_samples:
        dg_test_df = dg_test_df.head(max_samples)
        print(f"  Limited to {max_samples} samples for testing")
    
    # Create DeepGlobe test dataset
    dg_test_dataset = DeepGlobeDataset(
        dg_test_df,
        transform=get_deepglobe_val_transforms(),
        split='valid'  # Use validation transforms (no augmentation)
    )
    
    dg_test = DataLoader(
        dg_test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    print(f"  DeepGlobe test batches: {len(dg_test)}")
    
    # Load xBD test split
    print("\n[xBD Test Split]")
    xbd_test_df = get_xbd_split('test', config.get('xbd_metadata'))
    print(f"  Test split: {len(xbd_test_df)} samples")
    
    # Limit samples if requested
    if max_samples is not None and len(xbd_test_df) > max_samples:
        xbd_test_df = xbd_test_df.head(max_samples)
        print(f"  Limited to {max_samples} samples for testing")
    
    # Create xBD test dataset
    xbd_test_dataset = XBDDataset(
        xbd_test_df,
        transform=get_xbd_val_transforms(),
        split='val'  # Use validation transforms (no augmentation)
    )
    
    xbd_test = DataLoader(
        xbd_test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    print(f"  xBD test batches: {len(xbd_test)}")
    
    return dg_test, xbd_test


def evaluate_test_set(
    model: MultiTaskSegmentationModel,
    test_loader: DataLoader,
    device: torch.device,
    task: str,
    num_classes: int,
    ignore_index: Optional[int] = None
) -> Tuple[Dict[str, float], torch.Tensor]:
    """
    Evaluate model on a test set.
    
    Args:
        model: Trained model
        test_loader: Test DataLoader
        device: Device to run evaluation on
        task: Task name ('deepglobe' or 'xbd')
        num_classes: Number of classes
        ignore_index: Class index to ignore (for DeepGlobe)
        
    Returns:
        Tuple of (metrics_dict, confusion_matrix)
    """
    model.eval()
    
    # Initialize metric accumulator
    metrics = MetricAccumulator(task, num_classes, ignore_index)
    
    print(f"\n[Evaluating {task.upper()} Test Set]")
    print(f"  Total batches: {len(test_loader)}")
    
    with torch.no_grad():
        pbar = tqdm(test_loader, desc=f"Testing {task}", unit="batch", ncols=80)
        for batch_idx, batch_data in enumerate(pbar):
            # Handle both (images, masks) and (images, masks, indices) formats
            if len(batch_data) == 3:
                images, masks, _ = batch_data  # Ignore indices
            else:
                images, masks = batch_data
            
            images = images.to(device)
            masks = masks.to(device)
            
            # Forward pass
            logits = model.forward(task, images)
            
            # Update metrics
            metrics.update(logits, masks)
            
            # Update progress bar
            current_metrics = metrics.compute()
            if task == 'deepglobe':
                pbar.set_postfix({'mIoU': f"{current_metrics['mIoU']:.4f}"})
            else:
                pbar.set_postfix({'IoU (Destroyed)': f"{current_metrics['iou_destroyed']:.4f}"})
    
    pbar.close()
    
    # Compute final metrics and get confusion matrix
    final_metrics = metrics.compute()
    confusion_matrix = metrics.confusion_matrix.get_confusion_matrix()
    
    return final_metrics, confusion_matrix


def save_test_results(
    results: Dict[str, Dict[str, float]],
    output_dir: Path,
    checkpoint_path: Path,
    metadata: Dict[str, Any]
):
    """
    Save test results to JSON and text files.
    
    Args:
        results: Dictionary with test results for each task
        output_dir: Directory to save results
        checkpoint_path: Path to checkpoint used
        metadata: Checkpoint metadata
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save JSON results
    json_path = output_dir / "test_results.json"
    with open(json_path, 'w') as f:
        json.dump({
            'checkpoint': str(checkpoint_path),
            'test_date': datetime.now().isoformat(),
            'checkpoint_epoch': metadata.get('epoch', -1),
            'checkpoint_best_scores': metadata.get('best_scores', {}),
            'test_results': results
        }, f, indent=2)
    print(f"\n  Saved JSON results to: {json_path}")
    
    # Save human-readable text report
    report_path = output_dir / "test_report.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("TEST RESULTS REPORT\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Checkpoint: {checkpoint_path}\n")
        f.write(f"Test Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Checkpoint Epoch: {metadata.get('epoch', -1)}\n\n")
        
        if metadata.get('best_scores'):
            f.write("Best Scores from Training:\n")
            for key, value in metadata['best_scores'].items():
                f.write(f"  {key}: {value:.4f}\n")
            f.write("\n")
        
        f.write("=" * 80 + "\n")
        f.write("TEST SET RESULTS\n")
        f.write("=" * 80 + "\n\n")
        
        # DeepGlobe results
        if 'deepglobe' in results:
            dg_results = results['deepglobe']
            f.write("[DeepGlobe Test Set]\n")
            f.write(f"  mIoU: {dg_results.get('mIoU', 0.0):.4f}\n")
            f.write(f"  Dice (Macro): {dg_results.get('dice_macro', 0.0):.4f}\n")
            f.write(f"  Pixel Accuracy: {dg_results.get('pixel_accuracy', 0.0):.4f}\n")
            f.write(f"\n  Per-Class IoU:\n")
            iou_per_class = dg_results.get('iou_per_class', [])
            class_names = ['Urban', 'Agriculture', 'Range', 'Forest', 'Water', 'Barren', 'Unknown']
            for i, iou in enumerate(iou_per_class):
                if i < len(class_names):
                    f.write(f"    {class_names[i]}: {iou:.4f}\n")
            f.write("\n")
        
        # xBD results
        if 'xbd' in results:
            xbd_results = results['xbd']
            f.write("[xBD Test Set]\n")
            f.write(f"  IoU (Macro): {xbd_results.get('iou_macro', 0.0):.4f}\n")
            f.write(f"  Dice (Macro): {xbd_results.get('dice_macro', 0.0):.4f}\n")
            f.write(f"  IoU (Major): {xbd_results.get('iou_major', 0.0):.4f}\n")
            f.write(f"  IoU (Destroyed): {xbd_results.get('iou_destroyed', 0.0):.4f}\n")
            f.write(f"  Dice (Major): {xbd_results.get('dice_major', 0.0):.4f}\n")
            f.write(f"  Dice (Destroyed): {xbd_results.get('dice_destroyed', 0.0):.4f}\n")
            f.write(f"\n  Per-Class IoU:\n")
            iou_per_class = xbd_results.get('iou_per_class', [])
            class_names = ['Background', 'No Damage', 'Minor', 'Major', 'Destroyed']
            for i, iou in enumerate(iou_per_class):
                if i < len(class_names):
                    f.write(f"    {class_names[i]}: {iou:.4f}\n")
            f.write("\n")
    
    print(f"  Saved text report to: {report_path}")


def visualize_predictions(
    model: MultiTaskSegmentationModel,
    test_loader: DataLoader,
    device: torch.device,
    task: str,
    output_dir: Path,
    num_samples: int = 10,
    class_names: Optional[list] = None
):
    """
    Generate and save prediction visualizations.
    
    Args:
        model: Trained model
        test_loader: Test DataLoader
        device: Device to run inference on
        task: Task name ('deepglobe' or 'xbd')
        output_dir: Directory to save visualizations
        num_samples: Number of samples to visualize
        class_names: Optional list of class names for visualization
    """
    model.eval()
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n[Generating {num_samples} prediction visualizations for {task}]")
    
    # Color maps for visualization
    if task == 'deepglobe':
        # DeepGlobe: 7 classes
        colors = np.array([
            [0, 0, 0],        # Urban (black)
            [255, 255, 0],    # Agriculture (yellow)
            [255, 0, 0],      # Range (red)
            [0, 255, 0],      # Forest (green)
            [0, 0, 255],      # Water (blue)
            [255, 128, 0],    # Barren (orange)
            [128, 128, 128]   # Unknown (gray)
        ])
        if class_names is None:
            class_names = ['Urban', 'Agriculture', 'Range', 'Forest', 'Water', 'Barren', 'Unknown']
    else:
        # xBD: 5 classes
        colors = np.array([
            [0, 0, 0],        # Background (black)
            [0, 255, 0],      # No Damage (green)
            [255, 255, 0],    # Minor (yellow)
            [255, 128, 0],    # Major (orange)
            [255, 0, 0]       # Destroyed (red)
        ])
        if class_names is None:
            class_names = ['Background', 'No Damage', 'Minor', 'Major', 'Destroyed']
    
    sample_count = 0
    
    with torch.no_grad():
        for batch_idx, batch_data in enumerate(test_loader):
            if sample_count >= num_samples:
                break
            
            # Handle both (images, masks) and (images, masks, indices) formats
            if len(batch_data) == 3:
                images, masks, _ = batch_data
            else:
                images, masks = batch_data
            
            images = images.to(device)
            masks = masks.to(device)
            
            # Forward pass
            logits = model.forward(task, images)
            preds = torch.argmax(logits, dim=1)
            
            # Process each sample in batch
            batch_size = images.shape[0]
            for i in range(batch_size):
                if sample_count >= num_samples:
                    break
                
                # Get sample
                image = images[i].cpu().numpy()
                mask = masks[i].cpu().numpy()
                pred = preds[i].cpu().numpy()
                
                # Denormalize image (assuming ImageNet normalization)
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                if task == 'xbd':
                    # xBD has 6 channels, show first 3 (pre-disaster)
                    image = image[:3]
                
                image = image.transpose(1, 2, 0)
                image = image * std + mean
                image = np.clip(image, 0, 1)
                
                # Create visualization
                fig, axes = plt.subplots(1, 3, figsize=(15, 5))
                
                # Original image
                axes[0].imshow(image)
                axes[0].set_title('Input Image')
                axes[0].axis('off')
                
                # Ground truth
                gt_colored = colors[mask]
                axes[1].imshow(gt_colored)
                axes[1].set_title('Ground Truth')
                axes[1].axis('off')
                
                # Prediction
                pred_colored = colors[pred]
                axes[2].imshow(pred_colored)
                axes[2].set_title('Prediction')
                axes[2].axis('off')
                
                plt.tight_layout()
                
                # Save visualization
                save_path = output_dir / f"{task}_sample_{sample_count:03d}.png"
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                plt.close()
                
                sample_count += 1
    
    print(f"  Saved {sample_count} visualizations to: {output_dir}")


def set_plot_style():
    """Set consistent plot style for all visualizations."""
    sns.set_style("whitegrid", {'grid.linestyle': '--', 'grid.alpha': 0.3})
    sns.set_palette("husl")
    plt.rcParams['figure.figsize'] = (12, 8)
    plt.rcParams['font.size'] = 11
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 10
    plt.rcParams['figure.dpi'] = 150
    plt.rcParams['savefig.dpi'] = 150
    plt.rcParams['savefig.bbox'] = 'tight'


def plot_confusion_matrix(
    confusion_matrix: torch.Tensor,
    class_names: list,
    task_name: str,
    output_path: Path,
    ignore_index: Optional[int] = None
):
    """
    Plot confusion matrix as a heatmap.
    
    Args:
        confusion_matrix: Confusion matrix tensor [num_classes, num_classes]
        class_names: List of class names
        task_name: Task name for title
        output_path: Path to save the plot
        ignore_index: Class index to ignore (if any)
    """
    set_plot_style()
    
    # Convert to numpy and normalize
    cm = confusion_matrix.cpu().numpy().astype(np.float32)
    
    # Normalize by row (percentage of true class)
    cm_normalized = cm / (cm.sum(axis=1, keepdims=True) + 1e-8) * 100
    
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    
    # Plot raw counts
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axes[0],
        cbar_kws={'label': 'Count'}
    )
    axes[0].set_title(f'{task_name} - Confusion Matrix (Counts)', fontsize=16, fontweight='bold')
    axes[0].set_xlabel('Predicted', fontsize=12)
    axes[0].set_ylabel('True', fontsize=12)
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].tick_params(axis='y', rotation=0)
    
    # Plot normalized percentages
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt='.1f',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axes[1],
        cbar_kws={'label': 'Percentage (%)'}
    )
    axes[1].set_title(f'{task_name} - Confusion Matrix (Normalized %)', fontsize=16, fontweight='bold')
    axes[1].set_xlabel('Predicted', fontsize=12)
    axes[1].set_ylabel('True', fontsize=12)
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].tick_params(axis='y', rotation=0)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  Saved confusion matrix to: {output_path}")


def plot_per_class_metrics(
    iou_per_class: list,
    dice_per_class: Optional[list],
    class_names: list,
    task_name: str,
    output_path: Path
):
    """
    Plot per-class IoU and Dice metrics as bar charts.
    
    Args:
        iou_per_class: List of IoU values per class
        dice_per_class: Optional list of Dice values per class
        class_names: List of class names
        task_name: Task name for title
        output_path: Path to save the plot
    """
    set_plot_style()
    
    num_classes = len(class_names)
    x = np.arange(num_classes)
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Plot IoU
    bars1 = ax.bar(x - width/2, iou_per_class[:num_classes], width, label='IoU', alpha=0.8)
    
    # Plot Dice if available
    if dice_per_class is not None:
        bars2 = ax.bar(x + width/2, dice_per_class[:num_classes], width, label='Dice', alpha=0.8)
    
    ax.set_xlabel('Class', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title(f'{task_name} - Per-Class Metrics', fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.set_ylim([0, 1.0])
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for i, (bar, iou_val) in enumerate(zip(bars1, iou_per_class[:num_classes])):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{iou_val:.3f}', ha='center', va='bottom', fontsize=9)
    
    if dice_per_class is not None:
        for i, (bar, dice_val) in enumerate(zip(bars2, dice_per_class[:num_classes])):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{dice_val:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  Saved per-class metrics to: {output_path}")


def plot_test_metrics_summary(
    dg_results: Dict[str, float],
    xbd_results: Dict[str, float],
    output_path: Path
):
    """
    Plot test metrics summary as bar charts for each task.
    
    Args:
        dg_results: DeepGlobe test results
        xbd_results: xBD test results
        output_path: Path to save the plot
    """
    set_plot_style()
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # DeepGlobe metrics
    dg_metrics = {
        'mIoU': dg_results.get('mIoU', 0.0),
        'Dice (Macro)': dg_results.get('dice_macro', 0.0),
        'Pixel Accuracy': dg_results.get('pixel_accuracy', 0.0)
    }
    
    bars1 = axes[0].bar(dg_metrics.keys(), dg_metrics.values(), alpha=0.8, color='steelblue')
    axes[0].set_title('DeepGlobe Test Metrics', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Score', fontsize=12)
    axes[0].set_ylim([0, 1.0])
    axes[0].grid(axis='y', alpha=0.3)
    axes[0].tick_params(axis='x', rotation=45)
    
    # Add value labels
    for bar, val in zip(bars1, dg_metrics.values()):
        height = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{val:.4f}', ha='center', va='bottom', fontsize=10)
    
    # xBD metrics
    xbd_metrics = {
        'IoU (Macro)': xbd_results.get('iou_macro', 0.0),
        'Dice (Macro)': xbd_results.get('dice_macro', 0.0),
        'IoU (Destroyed)': xbd_results.get('iou_destroyed', 0.0),
        'Dice (Destroyed)': xbd_results.get('dice_destroyed', 0.0)
    }
    
    bars2 = axes[1].bar(xbd_metrics.keys(), xbd_metrics.values(), alpha=0.8, color='coral')
    axes[1].set_title('xBD Test Metrics', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Score', fontsize=12)
    axes[1].set_ylim([0, 1.0])
    axes[1].grid(axis='y', alpha=0.3)
    axes[1].tick_params(axis='x', rotation=45)
    
    # Add value labels
    for bar, val in zip(bars2, xbd_metrics.values()):
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{val:.4f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  Saved test metrics summary to: {output_path}")


def plot_training_vs_test(
    train_metrics: Dict[str, float],
    test_metrics: Dict[str, Dict[str, float]],
    output_path: Path
):
    """
    Plot comparison between training validation metrics and test metrics.
    
    Args:
        train_metrics: Dictionary with training best scores (from checkpoint metadata)
        test_metrics: Dictionary with test results for each task
        output_path: Path to save the plot
    """
    set_plot_style()
    
    if not train_metrics:
        print("  Skipping training vs test plot: No training metrics available")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # DeepGlobe comparison
    if 'deepglobe' in test_metrics and 'dg_mIoU' in train_metrics:
        dg_train_val = train_metrics.get('dg_mIoU', 0.0)
        dg_test = test_metrics['deepglobe'].get('mIoU', 0.0)
        
        metrics = ['Validation (Train)', 'Test']
        values = [dg_train_val, dg_test]
        colors = ['steelblue', 'coral']
        
        bars = axes[0].bar(metrics, values, alpha=0.8, color=colors)
        axes[0].set_title('DeepGlobe: Training Validation vs Test', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('mIoU', fontsize=12)
        axes[0].set_ylim([0, max(values) * 1.2 if max(values) > 0 else 1.0])
        axes[0].grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar, val in zip(bars, values):
            height = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{val:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # xBD comparison
    if 'xbd' in test_metrics and 'xbd_iou_destroyed' in train_metrics:
        xbd_train_val = train_metrics.get('xbd_iou_destroyed', 0.0)
        xbd_test = test_metrics['xbd'].get('iou_destroyed', 0.0)
        
        metrics = ['Validation (Train)', 'Test']
        values = [xbd_train_val, xbd_test]
        colors = ['steelblue', 'coral']
        
        bars = axes[1].bar(metrics, values, alpha=0.8, color=colors)
        axes[1].set_title('xBD: Training Validation vs Test (IoU Destroyed)', fontsize=14, fontweight='bold')
        axes[1].set_ylabel('IoU (Destroyed)', fontsize=12)
        axes[1].set_ylim([0, max(values) * 1.2 if max(values) > 0 else 1.0])
        axes[1].grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar, val in zip(bars, values):
            height = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{val:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  Saved training vs test comparison to: {output_path}")


def plot_combined_metrics_overview(
    dg_results: Dict[str, float],
    xbd_results: Dict[str, float],
    output_path: Path
):
    """
    Plot combined metrics overview showing all key metrics side-by-side.
    
    Args:
        dg_results: DeepGlobe test results
        xbd_results: xBD test results
        output_path: Path to save the plot
    """
    set_plot_style()
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Prepare data
    categories = []
    values = []
    colors_list = []
    
    # DeepGlobe metrics
    categories.extend(['DG mIoU', 'DG Dice', 'DG Pixel Acc'])
    values.extend([
        dg_results.get('mIoU', 0.0),
        dg_results.get('dice_macro', 0.0),
        dg_results.get('pixel_accuracy', 0.0)
    ])
    colors_list.extend(['steelblue', 'steelblue', 'steelblue'])
    
    # xBD metrics
    categories.extend(['xBD IoU (Macro)', 'xBD Dice (Macro)', 'xBD IoU (Destroyed)', 'xBD Dice (Destroyed)'])
    values.extend([
        xbd_results.get('iou_macro', 0.0),
        xbd_results.get('dice_macro', 0.0),
        xbd_results.get('iou_destroyed', 0.0),
        xbd_results.get('dice_destroyed', 0.0)
    ])
    colors_list.extend(['coral', 'coral', 'coral', 'coral'])
    
    # Create bar chart
    bars = ax.bar(categories, values, alpha=0.8, color=colors_list)
    ax.set_title('Combined Test Metrics Overview', fontsize=16, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12)
    ax.set_ylim([0, 1.0])
    ax.set_xticklabels(categories, rotation=45, ha='right')
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{val:.4f}', ha='center', va='bottom', fontsize=10)
    
    # Add vertical separator between tasks
    ax.axvline(x=2.5, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  Saved combined metrics overview to: {output_path}")


def generate_test_plots(
    results: Dict[str, Dict[str, float]],
    confusion_matrices: Dict[str, torch.Tensor],
    train_metrics: Dict[str, float],
    output_dir: Path
):
    """
    Generate all test evaluation plots.
    
    Args:
        results: Dictionary with test results for each task
        confusion_matrices: Dictionary with confusion matrices for each task
        train_metrics: Dictionary with training best scores
        output_dir: Directory to save plots
    """
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n[Generating Test Evaluation Plots]")
    
    # Class names
    dg_class_names = ['Urban', 'Agriculture', 'Range', 'Forest', 'Water', 'Barren', 'Unknown']
    xbd_class_names = ['Background', 'No Damage', 'Minor', 'Major', 'Destroyed']
    
    # 1. Confusion matrices
    if 'deepglobe' in confusion_matrices:
        plot_confusion_matrix(
            confusion_matrices['deepglobe'],
            dg_class_names,
            'DeepGlobe',
            plots_dir / 'confusion_matrix_deepglobe.png',
            ignore_index=6
        )
    
    if 'xbd' in confusion_matrices:
        plot_confusion_matrix(
            confusion_matrices['xbd'],
            xbd_class_names,
            'xBD',
            plots_dir / 'confusion_matrix_xbd.png'
        )
    
    # 2. Per-class metrics
    if 'deepglobe' in results:
        plot_per_class_metrics(
            results['deepglobe'].get('iou_per_class', []),
            None,  # Dice not separately stored for DG
            dg_class_names,
            'DeepGlobe',
            plots_dir / 'per_class_metrics_deepglobe.png'
        )
    
    if 'xbd' in results:
        plot_per_class_metrics(
            results['xbd'].get('iou_per_class', []),
            results['xbd'].get('dice_per_class', []),
            xbd_class_names,
            'xBD',
            plots_dir / 'per_class_metrics_xbd.png'
        )
    
    # 3. Test metrics summary
    if 'deepglobe' in results and 'xbd' in results:
        plot_test_metrics_summary(
            results['deepglobe'],
            results['xbd'],
            plots_dir / 'test_metrics_summary.png'
        )
    
    # 4. Training vs test comparison
    if train_metrics:
        plot_training_vs_test(
            train_metrics,
            results,
            plots_dir / 'training_vs_test.png'
        )
    
    # 5. Combined metrics overview
    if 'deepglobe' in results and 'xbd' in results:
        plot_combined_metrics_overview(
            results['deepglobe'],
            results['xbd'],
            plots_dir / 'combined_metrics_overview.png'
        )
    
    print(f"\n  All plots saved to: {plots_dir}")


def main():
    """Main test/evaluation function."""
    # Parse and validate arguments
    args = parse_args()
    
    # Apply smoke test convenience flag
    if args.smoke_test:
        args.max_samples = 10
        args.batch_size = 4
        args.save_predictions = False  # Skip visualizations for speed
        print("\n[SMOKE TEST MODE ENABLED]")
        print("  Max samples: 10 per dataset")
        print("  Batch size: 4")
        print("  Visualizations: Disabled")
    
    # Handle --latest flag before validation
    if args.latest:
        print("\n[Finding latest checkpoint]")
        latest_checkpoint = find_latest_checkpoint()
        if latest_checkpoint is None:
            print("  ERROR: No checkpoint found in checkpoints/ directory")
            sys.exit(1)
        args.checkpoint = str(latest_checkpoint)
        print(f"  Using latest checkpoint: {latest_checkpoint}")
    
    validate_args(args)
    
    print("=" * 80)
    print("TEST/EVALUATION - MULTI-TASK SATELLITE SEGMENTATION")
    print("=" * 80)
    
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    # Auto-detect GPU and configure batch size
    gpu_config = get_gpu_config(device)
    print_gpu_summary(device)
    
    # Resolve checkpoint path (handle --latest flag)
    checkpoint_path = Path(args.checkpoint)
    
    # Auto-load config.json from checkpoint directory if available
    checkpoint_dir = checkpoint_path.parent.parent  # Go from checkpoints/run/checkpoints/file.pth to checkpoints/run/
    config_json_path = checkpoint_dir / "config.json"
    
    if config_json_path.exists() and args.config is None:
        print(f"\n[Auto-loading config from checkpoint directory]")
        print(f"  Found config.json: {config_json_path}")
        args.config = str(config_json_path)
    elif args.config is None:
        print(f"\n[Using default BASE_CONFIG]")
        print(f"  No config.json found in checkpoint directory: {checkpoint_dir}")
        print(f"  Using BASE_CONFIG defaults")
    
    # Load configuration (will use checkpoint's config.json if found)
    config = load_config(args.config)
    
    # Determine batch size
    if args.batch_size is not None:
        batch_size = args.batch_size
    else:
        batch_size = gpu_config['batch_size']
        print(f"\nUsing auto-detected batch size: {batch_size}")
    
    # Infer architecture from checkpoint or config
    encoder_type, decoder_type = infer_architecture_from_checkpoint(checkpoint_path, config)
    
    # Override with CLI args if provided
    if args.encoder:
        encoder_type = args.encoder
    if args.decoder:
        decoder_type = args.decoder
    
    print(f"\nModel Architecture:")
    print(f"  Encoder: {encoder_type}")
    print(f"  Decoder: {decoder_type}")
    
    # Create model
    print(f"\nCreating model...")
    model = MultiTaskSegmentationModel(
        encoder_pretrained=False,  # Loading from checkpoint
        decoder_num_groups=32,
        encoder_type=encoder_type,
        decoder_type=decoder_type,
        fpn_channels=config.get("fpn_channels", 256)
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")
    
    # Move model to device
    model = model.to(device)
    
    # Load checkpoint
    metadata = load_checkpoint(checkpoint_path, model, device)
    
    # Create test dataloaders
    dg_test, xbd_test = create_test_dataloaders(
        config,
        batch_size,
        num_workers=args.num_workers,
        max_samples=args.max_samples
    )
    
    # Setup output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {output_dir}")
    
    # Evaluate on test sets
    results = {}
    confusion_matrices = {}
    
    # DeepGlobe test
    dg_results, dg_cm = evaluate_test_set(
        model,
        dg_test,
        device,
        task='deepglobe',
        num_classes=config['num_classes_lc'],
        ignore_index=6
    )
    results['deepglobe'] = dg_results
    confusion_matrices['deepglobe'] = dg_cm
    
    print(f"\n[DeepGlobe Test Results]")
    print(f"  mIoU: {dg_results['mIoU']:.4f}")
    print(f"  Dice (Macro): {dg_results['dice_macro']:.4f}")
    print(f"  Pixel Accuracy: {dg_results['pixel_accuracy']:.4f}")
    
    # xBD test
    xbd_results, xbd_cm = evaluate_test_set(
        model,
        xbd_test,
        device,
        task='xbd',
        num_classes=config['num_classes_dmg'],
        ignore_index=None
    )
    results['xbd'] = xbd_results
    confusion_matrices['xbd'] = xbd_cm
    
    print(f"\n[xBD Test Results]")
    print(f"  IoU (Macro): {xbd_results['iou_macro']:.4f}")
    print(f"  IoU (Destroyed): {xbd_results['iou_destroyed']:.4f}")
    print(f"  Dice (Macro): {xbd_results['dice_macro']:.4f}")
    
    # Save results
    save_test_results(results, output_dir, checkpoint_path, metadata)
    
    # Generate test evaluation plots
    train_metrics = metadata.get('best_scores', {})
    generate_test_plots(results, confusion_matrices, train_metrics, output_dir)
    
    # Generate visualizations if requested
    if args.save_predictions:
        viz_dir = output_dir / "visualizations"
        viz_dir.mkdir(exist_ok=True)
        
        # DeepGlobe visualizations
        dg_viz_dir = viz_dir / "deepglobe"
        visualize_predictions(
            model,
            dg_test,
            device,
            task='deepglobe',
            output_dir=dg_viz_dir,
            num_samples=args.num_visualizations
        )
        
        # xBD visualizations
        xbd_viz_dir = viz_dir / "xbd"
        visualize_predictions(
            model,
            xbd_test,
            device,
            task='xbd',
            output_dir=xbd_viz_dir,
            num_samples=args.num_visualizations
        )
    
    print("\n" + "=" * 80)
    print("TEST EVALUATION COMPLETE")
    print("=" * 80)
    print(f"\nResults saved to: {output_dir}")
    print("\nTest Summary:")
    print(f"  DeepGlobe mIoU: {dg_results['mIoU']:.4f}")
    print(f"  xBD IoU (Destroyed): {xbd_results['iou_destroyed']:.4f}")
    print(f"  xBD IoU (Macro): {xbd_results['iou_macro']:.4f}")


if __name__ == "__main__":
    main()
