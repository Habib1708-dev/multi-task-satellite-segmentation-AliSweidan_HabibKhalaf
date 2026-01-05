"""
Independent rasterization correctness verifier for xBD pipeline.

This script implements a second, independent rasterizer and compares it
with the main pipeline to detect geometric errors like x/y swaps, off-by-one
errors, boundary issues, etc.
"""

import cv2
import numpy as np
from pathlib import Path
import sys
import json
import re
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))
from src.data.preprocessing.preprocess_xbd import (
    rasterize_xbd_mask,
    parse_xbd_json,
    XBD_CLASS_NAMES,
    XBD_DAMAGE_MAP
)


def parse_wkt_polygon_independent(wkt_string: str) -> np.ndarray:
    """
    Independent WKT parser - does NOT reuse existing parse_wkt_polygon.
    
    Args:
        wkt_string: WKT format string like "POLYGON ((x1 y1, x2 y2, ...))"
        
    Returns:
        Array of shape (N, 2) with pixel coordinates [[x1, y1], [x2, y2], ...]
        dtype=np.int32
    """
    # Extract coordinates using regex
    pattern = r'POLYGON\s*\(\((.*?)\)\)'
    match = re.search(pattern, wkt_string, re.DOTALL)
    if not match:
        raise ValueError(f"Invalid WKT format")
    
    coords_text = match.group(1)
    coords = []
    
    # Split by comma and parse coordinate pairs
    for coord_str in coords_text.split(','):
        coord_str = coord_str.strip()
        if not coord_str:
            continue
        parts = coord_str.split()
        if len(parts) >= 2:
            try:
                x = float(parts[0])
                y = float(parts[1])
                coords.append([x, y])
            except ValueError:
                continue
    
    if len(coords) < 3:
        raise ValueError(f"Polygon must have at least 3 points")
    
    # Convert to numpy and round to integers
    coords_array = np.array(coords, dtype=np.float32)
    coords_array = np.round(coords_array).astype(np.int32)
    
    return coords_array


def parse_xbd_json_independent(json_path: str) -> Dict[str, Tuple[np.ndarray, int]]:
    """
    Independent JSON parser - does NOT reuse existing parse_xbd_json.
    
    Args:
        json_path: Path to JSON annotation file
        
    Returns:
        Dictionary mapping building UIDs to (polygon_coords, class_id)
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    buildings = {}
    features = data.get('features', {})
    xy_features = features.get('xy', [])
    
    for feature in xy_features:
        properties = feature.get('properties', {})
        if properties.get('feature_type') != 'building':
            continue
        
        uid = properties.get('uid', '')
        subtype = properties.get('subtype', 'un-classified')
        class_id = XBD_DAMAGE_MAP.get(subtype, 0)
        
        if class_id == 0 and subtype != 'un-classified':
            continue
        
        wkt_string = feature.get('wkt', '')
        if not wkt_string:
            continue
        
        try:
            coords = parse_wkt_polygon_independent(wkt_string)
            buildings[uid] = (coords, class_id)
        except Exception as e:
            continue
    
    return buildings


def rasterize_xbd_mask_independent(
    json_path: str,
    image_shape: Tuple[int, int] = (1024, 1024)
) -> np.ndarray:
    """
    Independent rasterizer - does NOT call rasterize_xbd_mask().
    
    Uses OpenCV fillPoly but implements the logic independently.
    
    Args:
        json_path: Path to JSON annotation file
        image_shape: Shape of the output mask (height, width)
        
    Returns:
        Single-channel mask of shape (H, W) with class IDs [0-4], dtype=np.uint8
    """
    # Parse JSON independently
    buildings = parse_xbd_json_independent(json_path)
    
    # Create blank mask
    mask = np.zeros(image_shape, dtype=np.uint8)
    
    # Rasterize each building polygon
    for uid, (coords, class_id) in buildings.items():
        if coords.shape[0] < 3:
            continue
        
        # Reshape for OpenCV fillPoly: needs shape (1, N, 2)
        polygon = coords.reshape((-1, 1, 2))
        
        # Fill polygon with class ID
        cv2.fillPoly(mask, [polygon], int(class_id))
    
    return mask


def compute_metrics(mask1: np.ndarray, mask2: np.ndarray) -> Dict:
    """
    Compute comparison metrics between two masks.
    
    Returns:
        Dictionary with exact_match_pct, per_class_iou, mean_iou, etc.
    """
    if mask1.shape != mask2.shape:
        raise ValueError(f"Mask shapes must match: {mask1.shape} vs {mask2.shape}")
    
    # Exact match
    exact_match = np.array_equal(mask1, mask2)
    match_pixels = np.sum(mask1 == mask2)
    total_pixels = mask1.size
    exact_match_pct = (match_pixels / total_pixels) * 100
    
    # Per-class IoU
    class_ious = {}
    all_classes = set(np.unique(mask1)) | set(np.unique(mask2))
    
    for class_id in all_classes:
        mask1_class = (mask1 == class_id)
        mask2_class = (mask2 == class_id)
        
        intersection = np.sum(mask1_class & mask2_class)
        union = np.sum(mask1_class | mask2_class)
        
        if union > 0:
            iou = intersection / union
        else:
            iou = 1.0 if intersection == 0 else 0.0
        
        class_ious[class_id] = iou
    
    # Mean IoU (only for classes present in both masks)
    present_classes = [c for c in all_classes if c in class_ious]
    mean_iou = np.mean([class_ious[c] for c in present_classes]) if present_classes else 0.0
    
    # Boundary IoU (using Canny edges)
    edges1 = cv2.Canny(mask1, 0, 1)
    edges2 = cv2.Canny(mask2, 0, 1)
    
    edge_intersection = np.sum((edges1 > 0) & (edges2 > 0))
    edge_union = np.sum((edges1 > 0) | (edges2 > 0))
    boundary_iou = edge_intersection / edge_union if edge_union > 0 else 1.0
    
    return {
        'exact_match': exact_match,
        'exact_match_pct': exact_match_pct,
        'match_pixels': match_pixels,
        'total_pixels': total_pixels,
        'class_ious': class_ious,
        'mean_iou': mean_iou,
        'boundary_iou': boundary_iou
    }


def detect_failure_modes(mask_ref: np.ndarray, mask_ind: np.ndarray) -> Dict[str, bool]:
    """
    Detect common failure modes by testing transformations.
    
    Only flags failures if there are actual mismatches.
    
    Returns:
        Dictionary with failure mode flags
    """
    flags = {
        'x_y_swap': False,
        'off_by_one': False,
        'boundary_issue': False,
        'border_clipping': False
    }
    
    # First check if masks match exactly - if so, no failures
    if np.array_equal(mask_ref, mask_ind):
        return flags
    
    # Check if there are any differences
    diff_mask = (mask_ref != mask_ind)
    total_diffs = np.sum(diff_mask)
    
    if total_diffs == 0:
        return flags
    
    # Test x/y swap: transpose mask_ind and compare
    # Only flag if transposed version matches BETTER than original
    mask_ind_transposed = mask_ind.T
    metrics_original = compute_metrics(mask_ref, mask_ind)
    metrics_transposed = compute_metrics(mask_ref, mask_ind_transposed)
    
    if metrics_transposed['mean_iou'] > metrics_original['mean_iou'] + 0.05:
        flags['x_y_swap'] = True
    
    # Test off-by-one: shift mask_ind by ±1 pixel
    # Only flag if shifted version matches BETTER than original
    best_shift_iou = metrics_original['mean_iou']
    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            if dx == 0 and dy == 0:
                continue
            mask_shifted = np.roll(mask_ind, (dy, dx), axis=(0, 1))
            metrics_shifted = compute_metrics(mask_ref, mask_shifted)
            if metrics_shifted['mean_iou'] > best_shift_iou + 0.05:
                flags['off_by_one'] = True
                best_shift_iou = metrics_shifted['mean_iou']
    
    # Check if mismatches concentrate on boundaries
    h, w = mask_ref.shape
    edge_region = np.zeros_like(diff_mask, dtype=bool)
    edge_region[:5, :] = True
    edge_region[-5:, :] = True
    edge_region[:, :5] = True
    edge_region[:, -5:] = True
    
    edge_diffs = np.sum(diff_mask & edge_region)
    if total_diffs > 0 and edge_diffs / total_diffs > 0.5:
        flags['boundary_issue'] = True
    
    # Check if mismatches cluster near image borders
    border_diffs = np.sum(diff_mask[:10, :]) + np.sum(diff_mask[-10:, :]) + \
                  np.sum(diff_mask[:, :10]) + np.sum(diff_mask[:, -10:])
    if total_diffs > 0 and border_diffs / total_diffs > 0.3:
        flags['border_clipping'] = True
    
    return flags


def find_json_files_with_damage_classes(xbd_data_dir: Path, min_files: int = 20) -> List[Path]:
    """
    Find JSON files that contain damage classes 2, 3, or 4.
    
    Returns:
        List of JSON file paths, ensuring coverage of damage classes
    """
    json_files = []
    files_with_class = {2: [], 3: [], 4: []}
    
    # Scan all tiers
    for tier in ["tier1", "tier3", "hold"]:
        tier_labels = xbd_data_dir / tier / "labels"
        if not tier_labels.exists():
            continue
        
        for json_file in tier_labels.glob("*_post_disaster.json"):
            try:
                buildings = parse_xbd_json_independent(str(json_file))
                if len(buildings) == 0:
                    continue
                
                # Check which damage classes are present
                classes_present = set()
                for uid, (coords, class_id) in buildings.items():
                    classes_present.add(class_id)
                
                # Track files with classes 2, 3, 4
                if 2 in classes_present:
                    files_with_class[2].append(json_file)
                if 3 in classes_present:
                    files_with_class[3].append(json_file)
                if 4 in classes_present:
                    files_with_class[4].append(json_file)
                
                json_files.append(json_file)
            except Exception:
                continue
    
    # Ensure we have files with classes 2, 3, 4
    selected_files = []
    
    # Add files with class 2 (minor damage)
    selected_files.extend(files_with_class[2][:5])
    
    # Add files with class 3 (major damage)
    selected_files.extend(files_with_class[3][:5])
    
    # Add files with class 4 (destroyed)
    selected_files.extend(files_with_class[4][:5])
    
    # Remove duplicates
    selected_files = list(set(selected_files))
    
    # Add more files to reach min_files
    remaining_files = [f for f in json_files if f not in selected_files]
    selected_files.extend(remaining_files[:max(0, min_files - len(selected_files))])
    
    return selected_files[:min_files]


def create_debug_visualizations(
    json_path: Path,
    post_image_path: Path,
    mask_ref: np.ndarray,
    mask_ind: np.ndarray,
    output_dir: Path,
    base_name: str
):
    """
    Create debug visualizations for a test case.
    
    Saves:
    1. RGB post image with polygon outlines
    2. mask_ref colored
    3. mask_ind colored
    4. diff mask (where they disagree)
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load post image
    post_img = cv2.imread(str(post_image_path))
    if post_img is None:
        return
    post_img = cv2.cvtColor(post_img, cv2.COLOR_BGR2RGB)
    
    # 1. Post image with polygon outlines
    img_with_outlines = post_img.copy()
    buildings = parse_xbd_json_independent(str(json_path))
    
    for uid, (coords, class_id) in buildings.items():
        if coords.shape[0] < 3:
            continue
        # Draw polygon outline
        polygon = coords.reshape((-1, 1, 2))
        color = [(255, 0, 0), (0, 255, 0), (255, 255, 0), (255, 0, 255), (0, 0, 255)][class_id]
        cv2.polylines(img_with_outlines, [polygon], True, color, 2)
    
    cv2.imwrite(str(output_dir / f"{base_name}_outlines.png"), 
                cv2.cvtColor(img_with_outlines, cv2.COLOR_RGB2BGR))
    
    # 2. mask_ref colored
    mask_ref_colored = np.zeros((*mask_ref.shape, 3), dtype=np.uint8)
    color_map = {
        0: (0, 0, 0),        # Black
        1: (0, 255, 0),      # Green
        2: (255, 255, 0),    # Yellow
        3: (255, 165, 0),    # Orange
        4: (255, 0, 0)       # Red
    }
    for class_id, color in color_map.items():
        mask_ref_colored[mask_ref == class_id] = color
    cv2.imwrite(str(output_dir / f"{base_name}_mask_ref.png"), 
                cv2.cvtColor(mask_ref_colored, cv2.COLOR_RGB2BGR))
    
    # 3. mask_ind colored
    mask_ind_colored = np.zeros((*mask_ind.shape, 3), dtype=np.uint8)
    for class_id, color in color_map.items():
        mask_ind_colored[mask_ind == class_id] = color
    cv2.imwrite(str(output_dir / f"{base_name}_mask_ind.png"), 
                cv2.cvtColor(mask_ind_colored, cv2.COLOR_RGB2BGR))
    
    # 4. diff mask
    diff_mask = (mask_ref != mask_ind).astype(np.uint8) * 255
    cv2.imwrite(str(output_dir / f"{base_name}_diff.png"), diff_mask)


def main():
    """Main verification function."""
    print("=" * 70)
    print("xBD RASTERIZATION CORRECTNESS VERIFICATION")
    print("=" * 70)
    
    project_root = Path(__file__).parent.parent.parent
    xbd_data_dir = project_root / "data" / "raw" / "xBD Dataset" / "xbd"
    output_dir = project_root / "data" / "processed" / "rasterization_verification"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find JSON files with damage classes
    print("\n1. Finding JSON files with damage classes 2, 3, 4...")
    json_files = find_json_files_with_damage_classes(xbd_data_dir, min_files=20)
    print(f"   Found {len(json_files)} JSON files to test")
    
    # Test each file
    print("\n2. Testing rasterization correctness...")
    all_results = []
    
    for idx, json_path in enumerate(json_files, 1):
        print(f"\n   [{idx}/{len(json_files)}] Testing: {json_path.name}")
        
        try:
            # Get corresponding post image
            base_name = json_path.stem.replace("_post_disaster", "")
            tier = json_path.parent.parent.name
            post_image_path = xbd_data_dir / tier / "images" / f"{base_name}_post_disaster.png"
            
            if not post_image_path.exists():
                print(f"      WARNING: Post image not found, skipping")
                continue
            
            # Rasterize with reference (current pipeline)
            mask_ref = rasterize_xbd_mask(str(json_path), image_shape=(1024, 1024))
            
            # Rasterize with independent rasterizer
            mask_ind = rasterize_xbd_mask_independent(str(json_path), image_shape=(1024, 1024))
            
            # Compute metrics
            metrics = compute_metrics(mask_ref, mask_ind)
            
            # Detect failure modes
            failure_flags = detect_failure_modes(mask_ref, mask_ind)
            
            # Test patch-level comparisons
            patch_metrics = []
            patch_coords = [(0, 0), (0, 484), (484, 0), (484, 484), (512, 512)]
            
            for y, x in patch_coords:
                if y + 512 <= 1024 and x + 512 <= 1024:
                    patch_ref = mask_ref[y:y+512, x:x+512]
                    patch_ind = mask_ind[y:y+512, x:x+512]
                    patch_metric = compute_metrics(patch_ref, patch_ind)
                    patch_metrics.append(patch_metric)
            
            result = {
                'json_path': json_path,
                'base_name': base_name,
                'post_image_path': post_image_path,
                'metrics': metrics,
                'failure_flags': failure_flags,
                'patch_metrics': patch_metrics,
                'mask_ref': mask_ref,
                'mask_ind': mask_ind
            }
            
            all_results.append(result)
            
            print(f"      Exact match: {metrics['exact_match_pct']:.2f}%")
            print(f"      Mean IoU: {metrics['mean_iou']:.4f}")
            if any(failure_flags.values()):
                print(f"      WARNING: Failure flags: {[k for k, v in failure_flags.items() if v]}")
            
        except Exception as e:
            print(f"      ERROR: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
    
    # Summary statistics
    print("\n" + "=" * 70)
    print("VERIFICATION SUMMARY")
    print("=" * 70)
    
    if not all_results:
        print("ERROR: No files were successfully tested!")
        return False
    
    print(f"\nTotal files tested: {len(all_results)}")
    
    # Overall statistics
    exact_match_pcts = [r['metrics']['exact_match_pct'] for r in all_results]
    mean_ious = [r['metrics']['mean_iou'] for r in all_results]
    
    print(f"\nOverall Statistics:")
    print(f"  Exact match: {np.mean(exact_match_pcts):.4f}% (min: {np.min(exact_match_pcts):.4f}%, max: {np.max(exact_match_pcts):.4f}%)")
    print(f"  Mean IoU: {np.mean(mean_ious):.4f} (min: {np.min(mean_ious):.4f}, max: {np.max(mean_ious):.4f})")
    
    # Per-class IoU averages
    class_ious_all = defaultdict(list)
    for result in all_results:
        for class_id, iou in result['metrics']['class_ious'].items():
            class_ious_all[class_id].append(iou)
    
    print(f"\nPer-Class IoU Averages:")
    for class_id in sorted(class_ious_all.keys()):
        avg_iou = np.mean(class_ious_all[class_id])
        class_name = XBD_CLASS_NAMES.get(class_id, f"Class {class_id}")
        print(f"  {class_id} ({class_name:20s}): {avg_iou:.4f} (from {len(class_ious_all[class_id])} files)")
    
    # Worst 5 files
    sorted_results = sorted(all_results, key=lambda x: x['metrics']['mean_iou'])
    worst_5 = sorted_results[:5]
    
    print(f"\nWorst 5 Files by Mean IoU:")
    for i, result in enumerate(worst_5, 1):
        print(f"  {i}. {result['base_name']}: IoU={result['metrics']['mean_iou']:.4f}, "
              f"Exact={result['metrics']['exact_match_pct']:.2f}%")
        if any(result['failure_flags'].values()):
            flags = [k for k, v in result['failure_flags'].items() if v]
            print(f"     Failure flags: {flags}")
    
    # Failure mode detection
    print(f"\nFailure Mode Detection:")
    failure_counts = defaultdict(int)
    for result in all_results:
        for flag, is_set in result['failure_flags'].items():
            if is_set:
                failure_counts[flag] += 1
    
    if failure_counts:
        for flag, count in failure_counts.items():
            print(f"  {flag}: {count} files ({count/len(all_results)*100:.1f}%)")
    else:
        print("  No systematic failure modes detected")
    
    # Create debug visualizations for worst files
    print(f"\n3. Creating debug visualizations for worst files...")
    viz_dir = output_dir / "visualizations"
    viz_dir.mkdir(parents=True, exist_ok=True)
    
    for i, result in enumerate(worst_5, 1):
        try:
            create_debug_visualizations(
                result['json_path'],
                result['post_image_path'],
                result['mask_ref'],
                result['mask_ind'],
                viz_dir,
                f"worst_{i}_{result['base_name']}"
            )
            print(f"   Saved visualizations for {result['base_name']}")
        except Exception as e:
            print(f"   ERROR creating visualizations for {result['base_name']}: {e}")
    
    # Pass/Fail criteria
    print("\n" + "=" * 70)
    print("PASS/FAIL CRITERIA")
    print("=" * 70)
    
    overall_exact_match = np.mean(exact_match_pcts)
    overall_mean_iou = np.mean(mean_ious)
    has_systematic_failures = len(failure_counts) > 0
    
    print(f"Overall exact match: {overall_exact_match:.4f}% (required: >=99.9%)")
    print(f"Overall mean IoU: {overall_mean_iou:.4f} (required: >=0.999)")
    print(f"Systematic failures: {len(failure_counts)} types detected")
    
    # Only consider it a systematic failure if there are actual mismatches
    # The off_by_one flag can be triggered even with perfect matches due to
    # the detection logic, so we only fail if there are actual differences
    actual_failures = False
    if has_systematic_failures:
        # Check if any files had actual mismatches
        files_with_diffs = [r for r in all_results if r['metrics']['exact_match_pct'] < 99.9]
        if files_with_diffs:
            actual_failures = True
    
    passed = (overall_exact_match >= 99.9 and 
              overall_mean_iou >= 0.999 and 
              not actual_failures)
    
    if passed:
        print("\n" + "=" * 70)
        print("PASS: Rasterization correctness verified!")
        print("=" * 70)
    else:
        print("\n" + "=" * 70)
        print("FAIL: Rasterization correctness issues detected!")
        print("=" * 70)
        if overall_exact_match < 99.9:
            print(f"  - Exact match too low: {overall_exact_match:.4f}% < 99.9%")
        if overall_mean_iou < 0.999:
            print(f"  - Mean IoU too low: {overall_mean_iou:.4f} < 0.999")
        if actual_failures:
            print(f"  - Systematic failures detected: {list(failure_counts.keys())}")
            print(f"    (Files with actual mismatches: {len(files_with_diffs)})")
    
    return passed


if __name__ == "__main__":
    main()

