#!/usr/bin/env python3
"""Command-line interface for satellite segmentation inference.

This module provides a simple CLI for running inference on satellite images.

Interactive Mode (recommended):
    # Run without arguments to enter interactive mode
    python -m src.inference.cli
    
    The CLI will prompt you for:
    - Task type (DeepGlobe or xBD)
    - Image path(s)
    - Optional: Custom output filename
    - Optional: Checkpoint path

Command-Line Mode:
    # Task A (DeepGlobe) - Single image
    python -m src.inference.cli --task a --image path/to/image.png
    
    # Task B (xBD) - Pre/post pair
    python -m src.inference.cli --task b --pre path/to/pre.png --post path/to/post.png
    
    # With custom output filename
    python -m src.inference.cli --task a --image image.png --output custom_mask.png
"""

import argparse
import sys
from pathlib import Path

from .inference import SegmentationInference


def interactive_mode():
    """Interactive mode that prompts user for inputs."""
    print("=" * 60)
    print("Satellite Segmentation Inference - Interactive Mode")
    print("=" * 60)
    print()
    
    # Ask for task type
    while True:
        print("Select task type:")
        print("  1. DeepGlobe (Task A) - Land cover segmentation")
        print("  2. xBD (Task B) - Damage assessment")
        task_choice = input("\nEnter choice (1 or 2): ").strip()
        
        if task_choice == "1":
            task = "a"
            task_name = "DeepGlobe"
            break
        elif task_choice == "2":
            task = "b"
            task_name = "xBD"
            break
        else:
            print("Invalid choice. Please enter 1 or 2.")
    
    print(f"\nSelected: {task_name}")
    print()
    
    # Ask for checkpoint (optional, with default)
    default_checkpoint = "checkpoints/run_25e_w4_lr1e-4_no_ohem/checkpoints/latest.pth"
    checkpoint_input = input(f"Checkpoint path [default: {default_checkpoint}]: ").strip()
    checkpoint_path = checkpoint_input if checkpoint_input else default_checkpoint
    checkpoint_path = Path(checkpoint_path)
    
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found at: {checkpoint_path}")
        sys.exit(1)
    
    # Ask for device (optional, with auto-detect default)
    print("\nDevice selection:")
    print("  1. Auto-detect (CUDA if available, else CPU)")
    print("  2. Force CPU (uses less memory)")
    device_choice = input("Enter choice (1 or 2) [default: 1]: ").strip()
    device = None if device_choice != "2" else "cpu"
    
    def clean_path(path_str):
        """Clean path string by removing PowerShell prefixes and quotes."""
        # Remove leading/trailing whitespace
        path_str = path_str.strip()
        # Remove PowerShell command prefix (&) - only at the very start
        if path_str.startswith('&'):
            path_str = path_str[1:].strip()
        # Remove quotes (both single and double) - handle them together
        # This handles cases like: & 'path' or "path" or 'path'
        while (path_str.startswith('"') and path_str.endswith('"')) or \
              (path_str.startswith("'") and path_str.endswith("'")):
            path_str = path_str[1:-1].strip()
        return path_str
    
    # Ask for images based on task
    if task == "a":
        # Task A: Single image
        while True:
            image_input = input("\nEnter image path: ")
            image_path_str = clean_path(image_input)
            image_path = Path(image_path_str)
            if image_path.exists():
                break
            else:
                print(f"Error: Image not found at: {image_path}")
                print(f"Tried path: {image_path.resolve()}")
                retry = input("Try again? (y/n): ").strip().lower()
                if retry != 'y':
                    sys.exit(1)
        
        image_path = image_path
        post_image_path = None
        
    else:
        # Task B: Pre and post images OR .npz file
        while True:
            pre_input = input("\nEnter pre-disaster image path or .npz file: ")
            pre_path_str = clean_path(pre_input)
            pre_path = Path(pre_path_str)
            if pre_path.exists():
                # Check if it's an .npz file
                if pre_path.suffix.lower() == '.npz':
                    print("Detected .npz file - this should contain concatenated pre+post image")
                    image_path = pre_path
                    post_image_path = None
                    break
                else:
                    # Regular image, need post image too
                    image_path = pre_path
                    while True:
                        post_input = input("Enter post-disaster image path: ")
                        post_path_str = clean_path(post_input)
                        post_path = Path(post_path_str)
                        if post_path.exists():
                            post_image_path = post_path
                            break
                        else:
                            print(f"Error: Image not found at: {post_path}")
                            print(f"Tried path: {post_path.resolve()}")
                            retry = input("Try again? (y/n): ").strip().lower()
                            if retry != 'y':
                                sys.exit(1)
                    break
            else:
                print(f"Error: Image not found at: {pre_path}")
                print(f"Tried path: {pre_path.resolve()}")
                retry = input("Try again? (y/n): ").strip().lower()
                if retry != 'y':
                    sys.exit(1)
    
    # Ask for custom output filename (optional)
    output_filename = input("\nCustom output filename (press Enter for auto-generated): ").strip()
    if not output_filename:
        output_filename = None
    
    print("\n" + "=" * 60)
    print("Starting inference...")
    print("=" * 60)
    
    # Run inference
    run_inference(
        task=task,
        image_path=image_path,
        post_image_path=post_image_path,
        checkpoint_path=checkpoint_path,
        output_filename=output_filename,
        device=device
    )


def run_inference(
    task: str,
    image_path: Path,
    post_image_path: Path = None,
    checkpoint_path: Path = None,
    output_filename: str = None,
    device: str = None,
    no_save: bool = False
):
    """Run inference with given parameters."""
    task_lower = task.lower()
    
    # Check checkpoint exists
    if checkpoint_path is None:
        checkpoint_path = Path("checkpoints/run_25e_w4_lr1e-4_no_ohem/checkpoints/latest.pth")
    
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found at: {checkpoint_path}")
        sys.exit(1)
    
    # Initialize inference engine
    try:
        print(f"Loading checkpoint from: {checkpoint_path}")
        print("This may take a moment and use significant memory...")
        if device == "cpu":
            print("Using CPU mode (slower but uses less memory)")
        engine = SegmentationInference(
            checkpoint_path=str(checkpoint_path),
            device=device
        )
        print("Model loaded successfully!")
    except RuntimeError as e:
        if "out of memory" in str(e).lower() or "oom" in str(e).lower():
            print("\n" + "=" * 60)
            print("ERROR: Out of Memory (OOM)")
            print("=" * 60)
            print("\nThe model is too large for available memory.")
            print("\nTry these solutions:")
            print("  1. Close other applications to free up memory")
            print("  2. Use CPU mode: --device cpu")
            print("  3. Restart Cursor/VS Code to free memory")
            print("  4. Use a smaller model checkpoint if available")
            print("\nFor interactive mode, select option 2 (Force CPU) when prompted.")
        else:
            print(f"Error initializing inference engine: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error initializing inference engine: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Generate output filename from input image name if not provided
    if output_filename is None:
        if task_lower in ["a", "deepglobe"]:
            # Task A: Use input image name
            input_name = image_path.stem
            output_filename = f"{input_name}_landcover_mask.png"
        else:
            # Task B: Use pre and post image names, or npz file name
            pre_name = image_path.stem
            if post_image_path is not None:
                post_name = post_image_path.stem
                output_filename = f"{pre_name}_{post_name}_damage_mask.png"
            else:
                # Using .npz file (contains both pre and post)
                output_filename = f"{pre_name}_damage_mask.png"
    
    # Run inference
    try:
        print(f"\nRunning inference for Task {task.upper()}...")
        print(f"Input image: {image_path.name}")
        if task_lower in ["b", "xbd"]:
            if post_image_path is not None:
                print(f"Post image: {post_image_path.name}")
            else:
                print("Using .npz file (contains concatenated pre+post image)")
        print(f"Output will be saved as: {output_filename}")
        
        if task_lower in ["a", "deepglobe"]:
            mask, colored_mask = engine.predict(
                task=task,
                image_path=str(image_path),
                output_filename=output_filename,
                save_output=not no_save
            )
        else:  # Task B
            mask, colored_mask = engine.predict(
                task=task,
                image_path=str(image_path),
                post_image_path=str(post_image_path),
                output_filename=output_filename,
                save_output=not no_save
            )
        
        print("\n[OK] Inference complete!")
        
        if not no_save:
            if task_lower in ["a", "deepglobe"]:
                output_dir = engine.output_dir_deepglobe
            else:
                output_dir = engine.output_dir_xbd
            
            saved_path = output_dir / output_filename
            print(f"[OK] Mask saved to: {saved_path}")
        
        # Print class statistics
        print("\nClass distribution:")
        # Convert task identifier to full task name
        if task_lower in ["a", "deepglobe"]:
            task_name_for_stats = "deepglobe"
        else:  # task_lower in ["b", "xbd"]
            task_name_for_stats = "xbd"
        stats = engine.compute_class_statistics(mask, task_name_for_stats)
        for class_name, class_info in stats.items():
            if class_info["pixel_count"] > 0:
                print(f"  {class_name}: {class_info['percentage']:.2f}% ({class_info['pixel_count']} pixels)")
        
    except Exception as e:
        print(f"Error during inference: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Run inference for multi-task satellite segmentation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Task A (DeepGlobe) - Land cover segmentation
  python -m src.inference.cli --task a --image data/images/satellite.png
  
  # Task B (xBD) - Damage assessment
  python -m src.inference.cli --task b --pre pre_disaster.png --post post_disaster.png
  
  # Custom checkpoint and output
  python -m src.inference.cli --task a --image image.png \\
      --checkpoint checkpoints/model.pth --output my_mask.png
        """
    )
    
    # Task selection
    parser.add_argument(
        "--task",
        type=str,
        required=False,
        choices=["a", "A", "b", "B", "deepglobe", "xbd"],
        help="Task type: 'a'/'A'/'deepglobe' for Task A (DeepGlobe), 'b'/'B'/'xbd' for Task B (xBD). Omit to run in interactive mode."
    )
    
    # Image inputs
    parser.add_argument(
        "--image",
        type=str,
        help="Input image path (for Task A) or pre-disaster image path (for Task B)"
    )
    
    parser.add_argument(
        "--pre",
        type=str,
        dest="pre_image",
        help="Pre-disaster image path (for Task B, alternative to --image)"
    )
    
    parser.add_argument(
        "--post",
        type=str,
        dest="post_image",
        help="Post-disaster image path (required for Task B)"
    )
    
    # Optional arguments
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/run_25e_w4_lr1e-4_no_ohem/checkpoints/latest.pth",
        help="Path to model checkpoint (default: checkpoints/run_25e_w4_lr1e-4_no_ohem/checkpoints/latest.pth)"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        dest="output_filename",
        help="Custom output filename (default: auto-generated from input image name)"
    )
    
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save the output mask (only return in memory)"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        choices=["cuda", "cpu"],
        help="Device to use for inference (default: auto-detect)"
    )
    
    args = parser.parse_args()
    
    # If no arguments provided, run in interactive mode
    if len(sys.argv) == 1:
        interactive_mode()
        return
    
    # If --task is provided, require other arguments
    if not args.task:
        parser.error("--task is required when using command-line arguments. Omit all arguments to run in interactive mode.")
    
    # Validate task and image arguments
    task_lower = args.task.lower()
    
    if task_lower in ["a", "deepglobe"]:
        # Task A: Need single image
        if not args.image:
            parser.error("Task A requires --image argument")
        if args.post_image:
            parser.error("Task A does not use --post argument. Use --image for single image input.")
        
        image_path = Path(args.image)
        if not image_path.exists():
            parser.error(f"Image not found: {image_path}")
        
        post_image_path = None
        
    elif task_lower in ["b", "xbd"]:
        # Task B: Need pre and post images
        pre_path = args.pre_image or args.image
        if not pre_path:
            parser.error("Task B requires --pre (or --image) and --post arguments")
        if not args.post_image:
            parser.error("Task B requires --post argument for post-disaster image")
        
        pre_path = Path(pre_path)
        post_path = Path(args.post_image)
        
        if not pre_path.exists():
            parser.error(f"Pre-disaster image not found: {pre_path}")
        if not post_path.exists():
            parser.error(f"Post-disaster image not found: {post_path}")
        
        image_path = pre_path
        post_image_path = post_path
    else:
        parser.error(f"Invalid task: {args.task}")
    
    # Use the run_inference function for command-line mode
    run_inference(
        task=args.task,
        image_path=image_path,
        post_image_path=post_image_path,
        checkpoint_path=Path(args.checkpoint),
        output_filename=args.output_filename,
        device=args.device,
        no_save=args.no_save
    )


if __name__ == "__main__":
    main()
