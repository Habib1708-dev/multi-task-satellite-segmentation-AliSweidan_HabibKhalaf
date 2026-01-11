# example_training.py
"""Example usage of multi-task training components."""

import torch
from pathlib import Path

from src.data.dataloaders import create_dataloaders, create_alternating_iterators
from src.models.model import MultiTaskSegmentationModel
from src.engine.trainer import train_multi_task


def example_dataloaders():
    """Example: Create DataLoaders."""
    dg_train, dg_val, xbd_train, xbd_val = create_dataloaders(
        batch_size=8,
        num_workers=4,
        seed=42
    )
    
    print(f"DeepGlobe train: {len(dg_train)} batches")
    print(f"DeepGlobe val: {len(dg_val)} batches")
    print(f"xBD train: {len(xbd_train)} batches")
    print(f"xBD val: {len(xbd_val)} batches")
    
    return dg_train, dg_val, xbd_train, xbd_val


def example_alternating_iteration(dg_train, xbd_train):
    """Example: Iterate alternating batches safely."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultiTaskSegmentationModel(encoder_pretrained=False).to(device)
    model.eval()
    
    # Create alternating iterator
    alternating_iter = create_alternating_iterators(dg_train, xbd_train)
    
    # Iterate for a few steps
    for step, (task, (images, masks)) in enumerate(alternating_iter):
        if step >= 10:  # Just show first 10 steps
            break
        
        images = images.to(device)
        masks = masks.to(device)
        
        with torch.no_grad():
            logits = model.forward(task, images)
            print(f"Step {step}: {task} - logits shape: {logits.shape}, mask shape: {masks.shape}")


def example_training():
    """Example: Full training loop."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create DataLoaders
    dg_train, dg_val, xbd_train, xbd_val = create_dataloaders(
        batch_size=4,
        num_workers=2,
        seed=42
    )
    
    # Create model
    model = MultiTaskSegmentationModel(encoder_pretrained=False)
    
    # Train
    checkpoint_dir = Path("experiments/checkpoints")
    best_scores = train_multi_task(
        model=model,
        dg_train=dg_train,
        dg_val=dg_val,
        xbd_train=xbd_train,
        xbd_val=xbd_val,
        num_epochs=10,
        device=device,
        checkpoint_dir=checkpoint_dir,
        seed=42,
        lr=3e-4,
        weight_decay=1e-4
    )
    
    print(f"\nTraining completed!")
    print(f"Best scores: {best_scores}")


if __name__ == "__main__":
    # Example 1: Create DataLoaders
    print("=== Example 1: Creating DataLoaders ===")
    dg_train, dg_val, xbd_train, xbd_val = example_dataloaders()
    
    # Example 2: Alternating iteration
    print("\n=== Example 2: Alternating Iteration ===")
    example_alternating_iteration(dg_train, xbd_train)
    
    # Example 3: Full training (commented out - uncomment to run)
    # print("\n=== Example 3: Full Training ===")
    # example_training()

