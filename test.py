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
import matplotlib.pyplot as plt
import seaborn as sns


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Test/Evaluate trained model on test sets",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Required arguments
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to checkpoint file (.pth) to load"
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


def validate_args(args):
    """Validate command line arguments."""
    errors = []
    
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
) -> Dict[str, float]:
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
        Dictionary with test metrics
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
    
    # Compute final metrics
    final_metrics = metrics.compute()
    
    return final_metrics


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
    
    # Load configuration
    config = load_config(args.config)
    
    # Determine batch size
    if args.batch_size is not None:
        batch_size = args.batch_size
    else:
        batch_size = gpu_config['batch_size']
        print(f"\nUsing auto-detected batch size: {batch_size}")
    
    # Infer architecture from checkpoint or config
    checkpoint_path = Path(args.checkpoint)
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
    
    # DeepGlobe test
    dg_results = evaluate_test_set(
        model,
        dg_test,
        device,
        task='deepglobe',
        num_classes=config['num_classes_lc'],
        ignore_index=6
    )
    results['deepglobe'] = dg_results
    
    print(f"\n[DeepGlobe Test Results]")
    print(f"  mIoU: {dg_results['mIoU']:.4f}")
    print(f"  Dice (Macro): {dg_results['dice_macro']:.4f}")
    print(f"  Pixel Accuracy: {dg_results['pixel_accuracy']:.4f}")
    
    # xBD test
    xbd_results = evaluate_test_set(
        model,
        xbd_test,
        device,
        task='xbd',
        num_classes=config['num_classes_dmg'],
        ignore_index=None
    )
    results['xbd'] = xbd_results
    
    print(f"\n[xBD Test Results]")
    print(f"  IoU (Macro): {xbd_results['iou_macro']:.4f}")
    print(f"  IoU (Destroyed): {xbd_results['iou_destroyed']:.4f}")
    print(f"  Dice (Macro): {xbd_results['dice_macro']:.4f}")
    
    # Save results
    save_test_results(results, output_dir, checkpoint_path, metadata)
    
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
