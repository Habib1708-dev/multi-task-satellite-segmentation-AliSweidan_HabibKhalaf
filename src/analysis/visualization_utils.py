"""
Shared visualization utilities for data exploration.
Works for both DeepGlobe and xBD scripts.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import cv2


def set_plot_style():
    """Set consistent plot style for all visualizations."""
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["figure.figsize"] = (12, 8)
    plt.rcParams["font.size"] = 12
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["axes.labelsize"] = 12
    plt.rcParams["xtick.labelsize"] = 10
    plt.rcParams["ytick.labelsize"] = 10
    plt.rcParams["legend.fontsize"] = 10
    plt.rcParams["figure.dpi"] = 150


def plot_class_distribution(
    class_counts: Dict[int, int],
    class_names: Dict[int, str],
    title: str,
    output_path: Path,
    colors: Optional[List[str]] = None,
    figsize: Tuple[int, int] = (12, 6),
    note: Optional[str] = None,
):
    """
    Plot bar chart of class distribution.

    Args:
        class_counts: class_id -> count
        class_names: class_id -> display name
        title: plot title
        output_path: save location
        colors: optional colors for bars
        figsize: size
        note: optional note box
    """
    set_plot_style()

    sorted_classes = sorted(class_counts.keys())
    counts = [class_counts.get(c, 0) for c in sorted_classes]
    labels = [f"{c}: {class_names.get(c, f'Class {c}')}" for c in sorted_classes]

    total = sum(counts)
    percentages = [(v / total * 100) if total > 0 else 0 for v in counts]

    if colors is None:
        colors = plt.cm.tab10(np.linspace(0, 1, len(sorted_classes)))

    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.bar(labels, counts, color=colors, edgecolor="black", linewidth=0.5)

    for bar, pct in zip(bars, percentages):
        h = bar.get_height()
        ax.annotate(
            f"{pct:.2f}%",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.set_yscale("log")

    if note:
        ax.text(
            0.02,
            0.98,
            note,
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )

    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output_path}")


def plot_grouped_bar_chart(
    data: Dict[str, Dict[int, int]],
    class_names: Dict[int, str],
    title: str,
    output_path: Path,
    xlabel: str = "Class",
    ylabel: str = "Count",
    figsize: Tuple[int, int] = (14, 7),
):
    """Grouped bars for comparing distributions across groups."""
    set_plot_style()

    groups = list(data.keys())
    all_classes = sorted(set().union(*[set(d.keys()) for d in data.values()]))

    x = np.arange(len(all_classes))
    width = 0.8 / max(1, len(groups))

    fig, ax = plt.subplots(figsize=figsize)
    colors = plt.cm.Set2(np.linspace(0, 1, max(1, len(groups))))

    for i, (group, group_data) in enumerate(data.items()):
        counts = [group_data.get(c, 0) for c in all_classes]
        offset = (i - len(groups) / 2 + 0.5) * width
        ax.bar(
            x + offset,
            counts,
            width,
            label=group,
            color=colors[i],
            edgecolor="black",
            linewidth=0.5,
        )

    class_labels = [f"{c}: {class_names.get(c, f'Class {c}')}" for c in all_classes]
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(class_labels, rotation=45, ha="right")
    ax.set_yscale("log")
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output_path}")


def plot_sample_patches(
    image_paths: List[Path],
    mask_paths: List[Path],
    class_names: Dict[int, str],
    title: str,
    output_path: Path,
    color_map: Optional[Dict[int, Tuple[int, int, int]]] = None,
    num_samples: int = 9,
    figsize: Tuple[int, int] = (15, 15),
):
    """Grid of images + colored masks, with legend."""
    set_plot_style()

    num_samples = min(num_samples, len(image_paths))
    if num_samples == 0:
        print("No samples to plot")
        return

    cols = 3
    rows = (num_samples + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols * 2, figsize=figsize)
    if rows == 1:
        axes = axes.reshape(1, -1)

    if color_map is None:
        # Generic fallback (works for both datasets; real scripts should pass correct cmap)
        color_map = {
            0: (0, 0, 0),
            1: (0, 255, 0),
            2: (255, 255, 0),
            3: (255, 165, 0),
            4: (255, 0, 0),
            5: (255, 255, 255),
            6: (128, 128, 128),
        }

    for idx in range(num_samples):
        r = idx // cols
        c = (idx % cols) * 2

        img_path = image_paths[idx]
        if str(img_path).endswith(".npz"):
            img_data = np.load(str(img_path))
            img = img_data["image"]
            if img.ndim == 3 and img.shape[2] == 6:
                img = img[:, :, 3:6]
            img_data.close()
        else:
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img is not None else None

        mask = cv2.imread(str(mask_paths[idx]), cv2.IMREAD_GRAYSCALE)

        if img is None or mask is None:
            continue

        mask_colored = np.zeros((*mask.shape, 3), dtype=np.uint8)
        for class_id, color in color_map.items():
            mask_colored[mask == class_id] = color

        axes[r, c].imshow(img)
        axes[r, c].set_title(f"Image {idx + 1}")
        axes[r, c].axis("off")

        axes[r, c + 1].imshow(mask_colored)
        axes[r, c + 1].set_title(f"Mask {idx + 1}")
        axes[r, c + 1].axis("off")

    for idx in range(num_samples, rows * cols):
        r = idx // cols
        c = (idx % cols) * 2
        axes[r, c].axis("off")
        axes[r, c + 1].axis("off")

    patches = [
        mpatches.Patch(
            color=np.array(color_map.get(cid, (0, 0, 0))) / 255,
            label=f"{cid}: {class_names.get(cid, f'Class {cid}')}",
        )
        for cid in sorted(class_names.keys())
        if cid in color_map
    ]
    if patches:
        fig.legend(
            handles=patches,
            loc="lower center",
            ncol=min(len(patches), 5),
            bbox_to_anchor=(0.5, 0.02),
        )

    fig.suptitle(title, fontsize=16, y=0.98)
    plt.tight_layout(rect=[0, 0.05, 1, 0.96])
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output_path}")


def plot_histogram(
    data: List[float],
    title: str,
    xlabel: str,
    output_path: Path,
    bins: int = 50,
    log_y: bool = False,
    xlim: Optional[Tuple[float, float]] = None,
    figsize: Tuple[int, int] = (10, 6),
):
    """Plot a single histogram."""
    if not data:
        print(f"No data to plot for {title}")
        return

    set_plot_style()
    fig, ax = plt.subplots(figsize=figsize)
    ax.hist(data, bins=bins, edgecolor="black", alpha=0.85)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Count")
    if log_y:
        ax.set_yscale("log")
    if xlim:
        ax.set_xlim(*xlim)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")
