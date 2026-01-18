"""
Training results plotting utilities.

Generates comprehensive plots from TensorBoard logs for visualization
of training progress, metrics, and final results.
"""

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server environments
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import warnings

# Optional seaborn import - fallback to matplotlib if not available
try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except ImportError:
    SEABORN_AVAILABLE = False
    warnings.warn("Seaborn not available. Using matplotlib-only plotting. Install with: pip install seaborn")

try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    warnings.warn("TensorBoard not available. Plotting will be limited to final scores.")


def set_plot_style():
    """Set consistent plot style for all visualizations using seaborn if available."""
    if SEABORN_AVAILABLE:
        # Use seaborn's modern style
        sns.set_style("whitegrid", {'grid.linestyle': '--', 'grid.alpha': 0.3})
        sns.set_palette("husl")
    else:
        # Fallback to matplotlib style (compatible with all matplotlib versions)
        try:
            # Try newer matplotlib style names first
            plt.style.use('seaborn-v0_8-whitegrid')
        except OSError:
            try:
                # Fallback to older seaborn style
                plt.style.use('seaborn-whitegrid')
            except OSError:
                # Final fallback: use default matplotlib style with manual grid
                plt.style.use('default')
                plt.rcParams['axes.grid'] = True
                plt.rcParams['grid.linestyle'] = '--'
                plt.rcParams['grid.alpha'] = 0.3
    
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
    plt.rcParams['axes.linewidth'] = 1.2


def extract_tensorboard_scalars(log_dir: Path) -> Dict[str, List[Tuple[int, float]]]:
    """
    Extract scalar metrics from TensorBoard event files.
    
    Args:
        log_dir: Directory containing TensorBoard event files
        
    Returns:
        Dictionary mapping tag names to list of (step, value) tuples
    """
    if not TENSORBOARD_AVAILABLE:
        return {}
    
    scalars = {}
    
    try:
        # Find event files
        event_files = list(log_dir.glob('**/events.out.tfevents.*'))
        if not event_files:
            return {}
        
        # Use the most recent event file
        event_file = max(event_files, key=lambda p: p.stat().st_mtime)
        event_dir = event_file.parent
        
        # Create EventAccumulator
        ea = EventAccumulator(str(event_dir))
        ea.Reload()
        
        # Extract all scalar tags
        scalar_tags = ea.Tags().get('scalars', [])
        
        for tag in scalar_tags:
            scalar_events = ea.Scalars(tag)
            scalars[tag] = [(s.step, s.value) for s in scalar_events]
        
    except Exception as e:
        warnings.warn(f"Failed to extract TensorBoard scalars: {e}")
        return {}
    
    return scalars


def plot_loss_curves(
    scalars: Dict[str, List[Tuple[int, float]]],
    output_path: Path,
    figsize: Tuple[int, int] = (14, 6)
):
    """
    Plot training and validation loss curves for both tasks.
    
    Args:
        scalars: Dictionary of scalar metrics from TensorBoard
        output_path: Path to save the plot
        figsize: Figure size
    """
    set_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # DeepGlobe losses
    dg_train_loss = scalars.get('train/deepglobe/loss', [])
    dg_val_loss = scalars.get('val/deepglobe/loss', [])
    
    if dg_train_loss:
        steps, values = zip(*dg_train_loss)
        if SEABORN_AVAILABLE:
            sns.lineplot(x=steps, y=values, ax=axes[0], label='Train Loss', 
                        linewidth=2.5, alpha=0.85, marker='o', markersize=4)
        else:
            axes[0].plot(steps, values, label='Train Loss', linewidth=2.5, alpha=0.85, marker='o', markersize=4)
    
    if dg_val_loss:
        steps, values = zip(*dg_val_loss)
        if SEABORN_AVAILABLE:
            sns.lineplot(x=steps, y=values, ax=axes[0], label='Val Loss', 
                        linewidth=2.5, alpha=0.85, linestyle='--', marker='s', markersize=4)
        else:
            axes[0].plot(steps, values, label='Val Loss', linewidth=2.5, alpha=0.85, linestyle='--', marker='s', markersize=4)
    
    axes[0].set_xlabel('Epoch', fontweight='bold')
    axes[0].set_ylabel('Loss', fontweight='bold')
    axes[0].set_title('DeepGlobe Loss Curves', fontweight='bold', fontsize=13)
    axes[0].legend(loc='best', framealpha=0.9)
    
    # xBD losses
    xbd_train_loss = scalars.get('train/xbd/loss', [])
    xbd_val_loss = scalars.get('val/xbd/loss', [])
    
    if xbd_train_loss:
        steps, values = zip(*xbd_train_loss)
        if SEABORN_AVAILABLE:
            sns.lineplot(x=steps, y=values, ax=axes[1], label='Train Loss', 
                        linewidth=2.5, alpha=0.85, color='#ff7f0e', marker='o', markersize=4)
        else:
            axes[1].plot(steps, values, label='Train Loss', linewidth=2.5, alpha=0.85, color='#ff7f0e', marker='o', markersize=4)
    
    if xbd_val_loss:
        steps, values = zip(*xbd_val_loss)
        if SEABORN_AVAILABLE:
            sns.lineplot(x=steps, y=values, ax=axes[1], label='Val Loss', 
                        linewidth=2.5, alpha=0.85, linestyle='--', color='#d62728', 
                        marker='s', markersize=4)
        else:
            axes[1].plot(steps, values, label='Val Loss', linewidth=2.5, alpha=0.85, linestyle='--', color='#d62728', marker='s', markersize=4)
    
    axes[1].set_xlabel('Epoch', fontweight='bold')
    axes[1].set_ylabel('Loss', fontweight='bold')
    axes[1].set_title('xBD Loss Curves', fontweight='bold', fontsize=13)
    axes[1].legend(loc='best', framealpha=0.9)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path.name}")


def plot_metrics_curves(
    scalars: Dict[str, List[Tuple[int, float]]],
    output_path: Path,
    figsize: Tuple[int, int] = (14, 6)
):
    """
    Plot validation metrics (mIoU, IoU_destroyed, etc.).
    
    Args:
        scalars: Dictionary of scalar metrics from TensorBoard
        output_path: Path to save the plot
        figsize: Figure size
    """
    set_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # DeepGlobe metrics
    dg_miou = scalars.get('val/deepglobe/mIoU', [])
    
    if dg_miou:
        steps, values = zip(*dg_miou)
        if SEABORN_AVAILABLE:
            sns.lineplot(x=steps, y=values, ax=axes[0], label='mIoU', 
                        linewidth=2.5, alpha=0.85, color='#2ca02c', marker='o', markersize=5)
        else:
            axes[0].plot(steps, values, label='mIoU', linewidth=2.5, alpha=0.85, color='#2ca02c', marker='o', markersize=5)
        best_val = max(values)
        axes[0].axhline(y=best_val, color='#2ca02c', linestyle=':', alpha=0.6, linewidth=2,
                       label=f'Best: {best_val:.4f}')
    
    axes[0].set_xlabel('Epoch', fontweight='bold')
    axes[0].set_ylabel('mIoU', fontweight='bold')
    axes[0].set_title('DeepGlobe Validation mIoU', fontweight='bold', fontsize=13)
    axes[0].legend(loc='best', framealpha=0.9)
    axes[0].set_ylim(bottom=0)
    
    # xBD metrics
    xbd_destroyed = scalars.get('val/xbd/iou_destroyed', [])
    xbd_macro = scalars.get('val/xbd/iou_macro', [])
    
    if xbd_destroyed:
        steps, values = zip(*xbd_destroyed)
        if SEABORN_AVAILABLE:
            sns.lineplot(x=steps, y=values, ax=axes[1], label='IoU Destroyed', 
                        linewidth=2.5, alpha=0.85, color='#d62728', marker='o', markersize=5)
        else:
            axes[1].plot(steps, values, label='IoU Destroyed', linewidth=2.5, alpha=0.85, color='#d62728', marker='o', markersize=5)
        best_val = max(values)
        axes[1].axhline(y=best_val, color='#d62728', linestyle=':', alpha=0.6, linewidth=2,
                       label=f'Best: {best_val:.4f}')
    
    if xbd_macro:
        steps, values = zip(*xbd_macro)
        if SEABORN_AVAILABLE:
            sns.lineplot(x=steps, y=values, ax=axes[1], label='IoU Macro', 
                        linewidth=2.5, alpha=0.85, color='#1f77b4', marker='s', markersize=5)
        else:
            axes[1].plot(steps, values, label='IoU Macro', linewidth=2.5, alpha=0.85, color='#1f77b4', marker='s', markersize=5)
        best_val = max(values)
        axes[1].axhline(y=best_val, color='#1f77b4', linestyle=':', alpha=0.6, linewidth=2,
                       label=f'Best: {best_val:.4f}')
    
    axes[1].set_xlabel('Epoch', fontweight='bold')
    axes[1].set_ylabel('IoU', fontweight='bold')
    axes[1].set_title('xBD Validation IoU', fontweight='bold', fontsize=13)
    axes[1].legend(loc='best', framealpha=0.9)
    axes[1].set_ylim(bottom=0)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path.name}")


def plot_learning_rate_schedule(
    scalars: Dict[str, List[Tuple[int, float]]],
    output_path: Path,
    figsize: Tuple[int, int] = (10, 6)
):
    """
    Plot learning rate schedule over training.
    
    Args:
        scalars: Dictionary of scalar metrics from TensorBoard
        output_path: Path to save the plot
        figsize: Figure size
    """
    set_plot_style()
    fig, ax = plt.subplots(figsize=figsize)
    
    lr_data = scalars.get('training/learning_rate', [])
    
    if lr_data:
        steps, values = zip(*lr_data)
        if SEABORN_AVAILABLE:
            sns.lineplot(x=steps, y=values, ax=ax, linewidth=2.5, alpha=0.85, 
                        color='#9467bd', marker='o', markersize=4)
        else:
            ax.plot(steps, values, linewidth=2.5, alpha=0.85, color='#9467bd', marker='o', markersize=4)
        ax.set_xlabel('Epoch', fontweight='bold')
        ax.set_ylabel('Learning Rate', fontweight='bold')
        ax.set_title('Learning Rate Schedule', fontweight='bold', fontsize=13)
        ax.set_yscale('log')
    else:
        ax.text(0.5, 0.5, 'No learning rate data available', 
               ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Learning Rate Schedule')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path.name}")


def plot_uncertainty_mtl_weights(
    scalars: Dict[str, List[Tuple[int, float]]],
    output_path: Path,
    figsize: Tuple[int, int] = (10, 6)
):
    """
    Plot uncertainty-weighted MTL task weights over training.
    
    Args:
        scalars: Dictionary of scalar metrics from TensorBoard
        output_path: Path to save the plot
        figsize: Figure size
    """
    set_plot_style()
    fig, ax = plt.subplots(figsize=figsize)
    
    dg_weight = scalars.get('train/mtl/dg_weight', [])
    xbd_weight = scalars.get('train/mtl/xbd_weight', [])
    
    if dg_weight or xbd_weight:
        if dg_weight:
            steps, values = zip(*dg_weight)
            if SEABORN_AVAILABLE:
                sns.lineplot(x=steps, y=values, ax=ax, label='DeepGlobe Weight', 
                            linewidth=2.5, alpha=0.85, color='#1f77b4', marker='o', markersize=4)
            else:
                ax.plot(steps, values, label='DeepGlobe Weight', linewidth=2.5, alpha=0.85, color='#1f77b4', marker='o', markersize=4)
        
        if xbd_weight:
            steps, values = zip(*xbd_weight)
            if SEABORN_AVAILABLE:
                sns.lineplot(x=steps, y=values, ax=ax, label='xBD Weight', 
                            linewidth=2.5, alpha=0.85, color='#ff7f0e', marker='s', markersize=4)
            else:
                ax.plot(steps, values, label='xBD Weight', linewidth=2.5, alpha=0.85, color='#ff7f0e', marker='s', markersize=4)
        
        ax.set_xlabel('Epoch', fontweight='bold')
        ax.set_ylabel('Task Weight', fontweight='bold')
        ax.set_title('Uncertainty-Weighted MTL Task Weights', fontweight='bold', fontsize=13)
        ax.legend(loc='best', framealpha=0.9)
    else:
        ax.text(0.5, 0.5, 'No MTL weight data available\n(Uncertainty MTL not enabled)', 
               ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Uncertainty-Weighted MTL Task Weights')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path.name}")


def plot_final_scores(
    best_scores: Dict[str, float],
    output_path: Path,
    figsize: Tuple[int, int] = (10, 6)
):
    """
    Plot final best scores as a bar chart.
    
    Args:
        best_scores: Dictionary of final best scores
        output_path: Path to save the plot
        figsize: Figure size
    """
    set_plot_style()
    fig, ax = plt.subplots(figsize=figsize)
    
    # Extract relevant scores
    scores_to_plot = {}
    labels = []
    
    if 'dg_mIoU' in best_scores:
        scores_to_plot['DeepGlobe mIoU'] = best_scores['dg_mIoU']
        labels.append('DeepGlobe mIoU')
    
    if 'xbd_iou_destroyed' in best_scores:
        scores_to_plot['xBD IoU (Destroyed)'] = best_scores['xbd_iou_destroyed']
        labels.append('xBD IoU (Destroyed)')
    
    if 'xbd_iou_macro' in best_scores:
        scores_to_plot['xBD IoU (Macro)'] = best_scores['xbd_iou_macro']
        labels.append('xBD IoU (Macro)')
    
    if 'combined' in best_scores:
        scores_to_plot['Combined Score'] = best_scores['combined']
        labels.append('Combined Score')
    
    if scores_to_plot:
        if SEABORN_AVAILABLE:
            colors = sns.color_palette("husl", len(labels))
        else:
            colors = ['#2ecc71', '#e74c3c', '#3498db', '#f39c12'][:len(labels)]
        bars = ax.bar(labels, [scores_to_plot[l] for l in labels], 
                     color=colors, edgecolor='black', linewidth=1.5, alpha=0.85)
        
        # Add value labels on bars
        for bar, label in zip(bars, labels):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{scores_to_plot[label]:.4f}',
                   ha='center', va='bottom', fontweight='bold', fontsize=11)
        
        ax.set_ylabel('Score', fontweight='bold')
        ax.set_title('Final Best Scores', fontweight='bold', fontsize=13)
        ax.set_ylim(bottom=0, top=1.0)
        plt.xticks(rotation=15, ha='right')
    else:
        ax.text(0.5, 0.5, 'No scores available', 
               ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Final Best Scores')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path.name}")


def plot_combined_score(
    scalars: Dict[str, List[Tuple[int, float]]],
    output_path: Path,
    figsize: Tuple[int, int] = (10, 6)
):
    """
    Plot combined score over training.
    
    Args:
        scalars: Dictionary of scalar metrics from TensorBoard
        output_path: Path to save the plot
        figsize: Figure size
    """
    set_plot_style()
    fig, ax = plt.subplots(figsize=figsize)
    
    combined_score = scalars.get('val/combined_score', [])
    
    if combined_score:
        steps, values = zip(*combined_score)
        if SEABORN_AVAILABLE:
            sns.lineplot(x=steps, y=values, ax=ax, label='Combined Score', 
                        linewidth=2.5, alpha=0.85, color='#9467bd', marker='o', markersize=5)
        else:
            ax.plot(steps, values, label='Combined Score', linewidth=2.5, alpha=0.85, color='#9467bd', marker='o', markersize=5)
        best_val = max(values)
        ax.axhline(y=best_val, color='#9467bd', linestyle=':', alpha=0.6, linewidth=2,
                  label=f'Best: {best_val:.4f}')
        ax.set_xlabel('Epoch', fontweight='bold')
        ax.set_ylabel('Combined Score', fontweight='bold')
        ax.set_title('Combined Score (0.5 * DG mIoU + 0.5 * xBD Macro IoU)', 
                    fontweight='bold', fontsize=13)
        ax.legend(loc='best', framealpha=0.9)
        ax.set_ylim(bottom=0)
    else:
        ax.text(0.5, 0.5, 'No combined score data available', 
               ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Combined Score')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path.name}")


def generate_training_plots(
    log_dir: Path,
    best_scores: Dict[str, float],
    output_dir: Path,
    run_name: Optional[str] = None
) -> bool:
    """
    Generate comprehensive training plots from TensorBoard logs.
    
    Args:
        log_dir: Directory containing TensorBoard event files
        best_scores: Dictionary of final best scores
        output_dir: Directory to save plots
        run_name: Optional run name for plot titles
        
    Returns:
        True if plots were generated successfully, False otherwise
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*80}")
    print("GENERATING TRAINING PLOTS")
    print(f"{'='*80}")
    print(f"  Log directory: {log_dir}")
    print(f"  Output directory: {output_dir}")
    
    # Extract scalars from TensorBoard
    scalars = extract_tensorboard_scalars(log_dir)
    
    if not scalars:
        print("  [WARNING] No TensorBoard data found. Generating final scores plot only.")
        plot_final_scores(best_scores, output_dir / "final_scores.png")
        return False
    
    print(f"  Extracted {len(scalars)} scalar metrics from TensorBoard")
    
    # Generate all plots
    try:
        plot_loss_curves(scalars, output_dir / "loss_curves.png")
        plot_metrics_curves(scalars, output_dir / "metrics_curves.png")
        plot_learning_rate_schedule(scalars, output_dir / "learning_rate.png")
        plot_uncertainty_mtl_weights(scalars, output_dir / "mtl_weights.png")
        plot_combined_score(scalars, output_dir / "combined_score.png")
        plot_final_scores(best_scores, output_dir / "final_scores.png")
        
        print(f"\n  ✓ All plots generated successfully!")
        print(f"  Plots saved to: {output_dir}")
        return True
        
    except Exception as e:
        print(f"  [ERROR] Failed to generate plots: {e}")
        import traceback
        traceback.print_exc()
        return False
