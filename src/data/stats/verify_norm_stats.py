# src/data/stats/verify_norm_stats.py
"""
Verification script for normalization statistics.

This script loads and prints the normalization statistics, verifying:
- DeepGlobe has 3 channels
- xBD has 6 channels
- All statistics are properly formatted
"""

import json
import sys
from pathlib import Path
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))


def verify_stats(stats_path: str):
    """
    Load and verify normalization statistics.
    
    Args:
        stats_path: Path to normalization_stats.json
    """
    # Load statistics
    with open(stats_path, 'r') as f:
        stats = json.load(f)
    
    print("=" * 70)
    print("Normalization Statistics Verification")
    print("=" * 70)
    
    # Verify DeepGlobe stats
    print("\n[DeepGlobe]")
    print(f"  Description: {stats['deepglobe']['description']}")
    print(f"  Expected channels: 3")
    print(f"  Actual channels: {stats['deepglobe']['num_channels']}")
    
    mean_lc = np.array(stats['deepglobe']['mean'])
    std_lc = np.array(stats['deepglobe']['std'])
    
    print(f"  Mean shape: {mean_lc.shape}")
    print(f"  Std shape:  {std_lc.shape}")
    print(f"  Mean (RGB): {mean_lc}")
    print(f"  Std (RGB):  {std_lc}")
    print(f"  Number of images: {stats['deepglobe']['num_images']}")
    
    # Verify
    assert mean_lc.shape == (3,), f"Expected mean shape (3,), got {mean_lc.shape}"
    assert std_lc.shape == (3,), f"Expected std shape (3,), got {std_lc.shape}"
    assert stats['deepglobe']['num_channels'] == 3, "Expected 3 channels for DeepGlobe"
    print("  ✓ DeepGlobe stats verified!")
    
    # Verify xBD stats
    print("\n[xBD]")
    print(f"  Description: {stats['xbd']['description']}")
    print(f"  Expected channels: 6")
    print(f"  Actual channels: {stats['xbd']['num_channels']}")
    
    mean_dmg = np.array(stats['xbd']['mean'])
    std_dmg = np.array(stats['xbd']['std'])
    mean_pre = np.array(stats['xbd']['mean_pre'])
    std_pre = np.array(stats['xbd']['std_pre'])
    mean_post = np.array(stats['xbd']['mean_post'])
    std_post = np.array(stats['xbd']['std_post'])
    
    print(f"  Mean shape (6 channels): {mean_dmg.shape}")
    print(f"  Std shape (6 channels):  {std_dmg.shape}")
    print(f"  Mean (6 channels): {mean_dmg}")
    print(f"  Std (6 channels):  {std_dmg}")
    print(f"\n  Pre channels (0-2):")
    print(f"    Mean shape: {mean_pre.shape}")
    print(f"    Std shape:  {std_pre.shape}")
    print(f"    Mean (RGB): {mean_pre}")
    print(f"    Std (RGB):  {std_pre}")
    print(f"\n  Post channels (3-5):")
    print(f"    Mean shape: {mean_post.shape}")
    print(f"    Std shape:  {std_post.shape}")
    print(f"    Mean (RGB): {mean_post}")
    print(f"    Std (RGB):  {std_post}")
    print(f"  Number of images: {stats['xbd']['num_images']}")
    
    # Verify
    assert mean_dmg.shape == (6,), f"Expected mean shape (6,), got {mean_dmg.shape}"
    assert std_dmg.shape == (6,), f"Expected std shape (6,), got {std_dmg.shape}"
    assert mean_pre.shape == (3,), f"Expected pre mean shape (3,), got {mean_pre.shape}"
    assert std_pre.shape == (3,), f"Expected pre std shape (3,), got {std_pre.shape}"
    assert mean_post.shape == (3,), f"Expected post mean shape (3,), got {mean_post.shape}"
    assert std_post.shape == (3,), f"Expected post std shape (3,), got {std_post.shape}"
    assert stats['xbd']['num_channels'] == 6, "Expected 6 channels for xBD"
    print("  ✓ xBD stats verified!")
    
    print("\n" + "=" * 70)
    print("✓ All verification checks passed!")
    print("=" * 70)


def main():
    """Main function."""
    stats_path = project_root / "data" / "metadata" / "normalization_stats.json"
    
    if not stats_path.exists():
        print(f"Error: Normalization statistics file not found: {stats_path}")
        print("Please run src/data/stats/compute_norm_stats.py first.")
        sys.exit(1)
    
    verify_stats(str(stats_path))


if __name__ == "__main__":
    main()

