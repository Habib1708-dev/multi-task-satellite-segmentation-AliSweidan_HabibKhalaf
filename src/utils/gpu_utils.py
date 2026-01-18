"""
GPU Utilities for automatic hardware detection and configuration.

This module provides functions to:
- Detect available GPU memory
- Auto-configure batch size and AMP settings based on hardware
- Apply GPU-optimized settings to training configuration
"""

import torch
from typing import Dict, Any, Optional


# Memory thresholds for batch size configuration (in GB)
GPU_MEMORY_THRESHOLDS = {
    'high': {'memory_gb': 20, 'batch_size': 24},     # RTX 3090, A100, etc.
    'medium': {'memory_gb': 10, 'batch_size': 16},   # RTX 3080, RTX 4070, etc.
    'low': {'memory_gb': 6, 'batch_size': 8},        # RTX 5060, RTX 3060, etc.
    'minimal': {'memory_gb': 0, 'batch_size': 4},    # Fallback for small GPUs
}


def get_gpu_info(device: Optional[torch.device] = None) -> Dict[str, Any]:
    """
    Get detailed GPU information.

    Args:
        device: Specific CUDA device to query. If None, uses default CUDA device.

    Returns:
        Dictionary containing:
        - name: GPU name string
        - total_memory_gb: Total VRAM in GB
        - available_memory_gb: Currently available VRAM in GB
        - cuda_version: CUDA version string
        - device_index: CUDA device index
        - is_available: Whether CUDA is available
    """
    info = {
        'name': 'CPU',
        'total_memory_gb': 0.0,
        'available_memory_gb': 0.0,
        'cuda_version': None,
        'device_index': -1,
        'is_available': False
    }

    if not torch.cuda.is_available():
        return info

    # Determine device index
    if device is None:
        device = torch.device('cuda')

    if device.type != 'cuda':
        return info

    device_index = device.index if device.index is not None else 0

    try:
        props = torch.cuda.get_device_properties(device_index)

        # Get memory info
        total_memory = props.total_memory / (1024 ** 3)  # Convert to GB

        # Try to get available memory (may fail on some systems)
        try:
            torch.cuda.set_device(device_index)
            available_memory = torch.cuda.mem_get_info(device_index)[0] / (1024 ** 3)
        except Exception:
            available_memory = total_memory  # Assume all available if can't query

        info = {
            'name': props.name,
            'total_memory_gb': round(total_memory, 2),
            'available_memory_gb': round(available_memory, 2),
            'cuda_version': torch.version.cuda,
            'device_index': device_index,
            'is_available': True
        }

    except Exception as e:
        print(f"Warning: Could not get GPU properties: {e}")

    return info


def get_gpu_config(device: Optional[torch.device] = None) -> Dict[str, Any]:
    """
    Detect GPU memory and return optimal training settings.

    Automatically determines the best batch_size and AMP settings based on
    available GPU memory to maximize training efficiency while avoiding OOM.

    Args:
        device: Specific CUDA device to configure for. If None, uses default.

    Returns:
        Dictionary containing:
        - batch_size: Recommended batch size for this GPU
        - amp_enabled: Whether to enable Automatic Mixed Precision
        - gpu_memory_gb: Total GPU memory in GB
        - gpu_name: Name of the GPU
        - memory_tier: Classification tier (high/medium/low/minimal/cpu)
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # CPU fallback
    if device.type != 'cuda' or not torch.cuda.is_available():
        return {
            'batch_size': 4,
            'amp_enabled': False,
            'gpu_memory_gb': 0,
            'gpu_name': 'CPU',
            'memory_tier': 'cpu'
        }

    # Get GPU info
    gpu_info = get_gpu_info(device)
    gpu_memory_gb = gpu_info['total_memory_gb']

    # Determine memory tier and batch size
    if gpu_memory_gb >= GPU_MEMORY_THRESHOLDS['high']['memory_gb']:
        batch_size = GPU_MEMORY_THRESHOLDS['high']['batch_size']
        memory_tier = 'high'
    elif gpu_memory_gb >= GPU_MEMORY_THRESHOLDS['medium']['memory_gb']:
        batch_size = GPU_MEMORY_THRESHOLDS['medium']['batch_size']
        memory_tier = 'medium'
    elif gpu_memory_gb >= GPU_MEMORY_THRESHOLDS['low']['memory_gb']:
        batch_size = GPU_MEMORY_THRESHOLDS['low']['batch_size']
        memory_tier = 'low'
    else:
        batch_size = GPU_MEMORY_THRESHOLDS['minimal']['batch_size']
        memory_tier = 'minimal'

    # AMP is always beneficial on CUDA for memory savings
    amp_enabled = True

    return {
        'batch_size': batch_size,
        'amp_enabled': amp_enabled,
        'gpu_memory_gb': gpu_memory_gb,
        'gpu_name': gpu_info['name'],
        'memory_tier': memory_tier
    }


def apply_gpu_config(
    config: Dict[str, Any],
    device: Optional[torch.device] = None,
    override: bool = False,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Apply GPU-detected settings to a configuration dictionary.

    This function modifies the config in-place and returns it. It sets
    batch_size and AMP settings based on detected GPU capabilities.

    Args:
        config: Training configuration dictionary to modify
        device: Specific CUDA device. If None, auto-detects.
        override: If True, override existing config values. If False, only
                  set values if not already specified or if auto_detect is True.
        verbose: Whether to print configuration info

    Returns:
        Modified configuration dictionary
    """
    # Check if auto-detection is enabled (default: True)
    gpu_config_section = config.get('gpu', {})
    auto_detect = gpu_config_section.get('auto_detect', True)

    if not auto_detect and not override:
        if verbose:
            print("GPU auto-detection disabled. Using config values.")
        return config

    # Get optimal GPU settings
    gpu_settings = get_gpu_config(device)

    if verbose:
        print(f"\n{'='*60}")
        print("GPU Auto-Configuration")
        print(f"{'='*60}")
        print(f"  GPU: {gpu_settings['gpu_name']}")
        print(f"  VRAM: {gpu_settings['gpu_memory_gb']:.1f} GB")
        print(f"  Memory Tier: {gpu_settings['memory_tier']}")
        print(f"  Recommended Batch Size: {gpu_settings['batch_size']}")
        print(f"  AMP Enabled: {gpu_settings['amp_enabled']}")
        print(f"{'='*60}\n")

    # Apply batch size settings
    # Check both old-style (batch_size_lc, batch_size_dmg) and new-style (batch_size)
    if override or 'batch_size' not in config:
        config['batch_size'] = gpu_settings['batch_size']
    if override or 'batch_size_lc' not in config:
        config['batch_size_lc'] = gpu_settings['batch_size']
    if override or 'batch_size_dmg' not in config:
        config['batch_size_dmg'] = gpu_settings['batch_size']

    # Apply AMP settings
    if 'amp' not in config:
        config['amp'] = {}
    if override or 'enabled' not in config['amp']:
        config['amp']['enabled'] = gpu_settings['amp_enabled']

    # Store detected GPU info in config for reference
    config['_gpu_detected'] = gpu_settings

    return config


def print_gpu_summary(device: Optional[torch.device] = None) -> None:
    """
    Print a formatted summary of GPU information and recommended settings.

    Args:
        device: Specific CUDA device to summarize. If None, uses default.
    """
    gpu_info = get_gpu_info(device)
    gpu_config = get_gpu_config(device)

    print("\n" + "=" * 60)
    print("GPU SUMMARY")
    print("=" * 60)

    if not gpu_info['is_available']:
        print("  No CUDA GPU available. Running on CPU.")
        print("  Recommended batch size: 4")
        print("  AMP: Disabled (CPU)")
    else:
        print(f"  Device: {gpu_info['name']}")
        print(f"  Device Index: {gpu_info['device_index']}")
        print(f"  CUDA Version: {gpu_info['cuda_version']}")
        print(f"  Total Memory: {gpu_info['total_memory_gb']:.2f} GB")
        print(f"  Available Memory: {gpu_info['available_memory_gb']:.2f} GB")
        print("-" * 60)
        print("RECOMMENDED SETTINGS")
        print("-" * 60)
        print(f"  Batch Size: {gpu_config['batch_size']}")
        print(f"  AMP (Mixed Precision): {gpu_config['amp_enabled']}")
        print(f"  Memory Tier: {gpu_config['memory_tier']}")

    print("=" * 60 + "\n")


def estimate_memory_usage(
    batch_size: int,
    image_size: int = 512,
    num_classes: int = 7,
    encoder: str = 'resnet50',
    amp_enabled: bool = True
) -> Dict[str, float]:
    """
    Estimate GPU memory usage for given training parameters.

    This is a rough estimation based on typical model sizes and activation memory.
    Actual usage may vary based on specific implementation details.

    Args:
        batch_size: Training batch size
        image_size: Input image size (assumes square images)
        num_classes: Number of output classes
        encoder: Encoder type ('resnet50' or 'efficientnet_b4')
        amp_enabled: Whether AMP is enabled

    Returns:
        Dictionary with estimated memory usage in GB for:
        - model_params: Model parameters
        - activations: Forward pass activations
        - gradients: Backward pass gradients
        - optimizer: Optimizer states (AdamW)
        - total: Total estimated usage
    """
    # Approximate model parameter counts (in millions)
    encoder_params = {
        'resnet50': 25.6,
        'efficientnet_b4': 19.3
    }
    decoder_params = 10.0  # Approximate for U-Net decoder

    total_params = encoder_params.get(encoder, 25.6) + decoder_params

    # Memory per parameter (bytes)
    # FP32: 4 bytes, FP16 (AMP): 2 bytes for activations
    param_bytes = 4  # Parameters always FP32
    activation_bytes = 2 if amp_enabled else 4

    # Model parameters memory (GB)
    model_memory = (total_params * 1e6 * param_bytes) / (1024 ** 3)

    # Activation memory estimation (rough)
    # Activations scale with batch_size * image_size^2 * channels
    activation_scale = batch_size * (image_size ** 2) * 64  # Base channels
    activation_memory = (activation_scale * activation_bytes * 4) / (1024 ** 3)  # Factor for multi-level features

    # Gradient memory (similar to model params)
    gradient_memory = model_memory

    # Optimizer states (AdamW: 2 states per parameter)
    optimizer_memory = model_memory * 2

    total = model_memory + activation_memory + gradient_memory + optimizer_memory

    return {
        'model_params': round(model_memory, 2),
        'activations': round(activation_memory, 2),
        'gradients': round(gradient_memory, 2),
        'optimizer': round(optimizer_memory, 2),
        'total': round(total, 2)
    }


if __name__ == "__main__":
    # Test GPU detection
    print_gpu_summary()

    # Test memory estimation
    print("\nMemory Estimation Examples:")
    print("-" * 40)

    for batch_size in [4, 8, 16, 24]:
        mem = estimate_memory_usage(batch_size=batch_size, amp_enabled=True)
        print(f"Batch size {batch_size}: ~{mem['total']:.1f} GB estimated")
