# src/utils/__init__.py
"""Utility functions for metrics, visualization, helpers, and GPU utilities."""

from .metrics import (
    ConfusionMatrix,
    MetricAccumulator,
    compute_damage_metrics,
    compute_land_cover_metrics,
    compute_metrics_batch,
    compute_metrics_from_confusion,
    get_predicted_classes,
)

from .gpu_utils import (
    get_gpu_config,
    get_gpu_info,
    apply_gpu_config,
    print_gpu_summary,
    estimate_memory_usage,
    GPU_MEMORY_THRESHOLDS,
)

from .training_utils import (
    WarmupScheduler,
    create_optimizer,
    create_scheduler,
    EarlyStopping,
    create_early_stopping,
    setup_training_config,
)

from .plotting import (
    generate_training_plots,
    plot_loss_curves,
    plot_metrics_curves,
    plot_final_scores,
)

__all__ = [
    # Metrics
    'ConfusionMatrix',
    'MetricAccumulator',
    'compute_damage_metrics',
    'compute_land_cover_metrics',
    'compute_metrics_batch',
    'compute_metrics_from_confusion',
    'get_predicted_classes',
    # GPU utilities
    'get_gpu_config',
    'get_gpu_info',
    'apply_gpu_config',
    'print_gpu_summary',
    'estimate_memory_usage',
    'GPU_MEMORY_THRESHOLDS',
    # Training utilities
    'WarmupScheduler',
    'create_optimizer',
    'create_scheduler',
    'EarlyStopping',
    'create_early_stopping',
    'setup_training_config',
    # Plotting utilities
    'generate_training_plots',
    'plot_loss_curves',
    'plot_metrics_curves',
    'plot_final_scores',
]



