"""CSST106 Lab Exercise 3 (Experiment 02): Edge Detection using Sobel and Canny.

Implements the complete OpenCV grayscale edge-detection pipeline:
  1. Load grayscale image via cv2.imread(..., cv2.IMREAD_GRAYSCALE)
  2. Apply 3x3 Gaussian blur via cv2.GaussianBlur(img, (3, 3), 0)
  3. Compute Sobel Gx, Gy (ksize=3, CV_64F) and combined magnitude cv2.magnitude
  4. Compute Canny edges via cv2.Canny(img_blur, 100, 200)
  5. Save raw PNGs, five 200-DPI annotated Matplotlib figures, structured metrics
     (results.json), and captured console output (console_output.txt).
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import matplotlib.patches as patches
import numpy as np

# Use non-interactive backend when saving figures headlessly
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


class TeeLogger:
    """Duplicate stdout writes to both the terminal and an in-memory buffer."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream
        self._buffer = io.StringIO()

    def write(self, data: str) -> int:
        self._stream.write(data)
        self._buffer.write(data)
        return len(data)

    def flush(self) -> None:
        self._stream.flush()

    def getvalue(self) -> str:
        return self._buffer.getvalue()


def configure_matplotlib() -> None:
    """Apply clean, publication-grade Matplotlib styling."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Calibri"],
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 200,
        }
    )


def normalize_to_uint8(arr: np.ndarray) -> np.ndarray:
    """Linearly scale a floating-point gradient array to [0, 255] uint8."""
    return cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)


def compute_array_stats(arr: np.ndarray, include_percentiles: bool = True) -> dict[str, float]:
    """Compute descriptive statistics for a numeric 2D array."""
    stats: dict[str, float] = {
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr)), 4),
    }
    if include_percentiles:
        stats["p95"] = round(float(np.percentile(arr, 95)), 4)
        stats["p99"] = round(float(np.percentile(arr, 99)), 4)
    return stats


def compute_binary_edge_metrics(binary_mask: np.ndarray) -> dict[str, Any]:
    """Compute edge pixel count, density %, 8-connected components, and contour count."""
    binary_u8 = (binary_mask > 0).astype(np.uint8) * 255
    total_pixels = int(binary_u8.size)
    edge_pixels = int(np.count_nonzero(binary_u8))
    density_pct = round((edge_pixels / total_pixels) * 100.0, 4)

    num_labels, _ = cv2.connectedComponents(binary_u8, connectivity=8)
    connected_components = max(int(num_labels) - 1, 0)  # Exclude background label 0

    contours, _ = cv2.findContours(binary_u8, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contour_count = int(len(contours))

    return {
        "edge_pixels": edge_pixels,
        "density_pct": density_pct,
        "connected_components": connected_components,
        "contour_count": contour_count,
    }


def benchmark_pipeline(img_gray: np.ndarray, runs: int = 20) -> dict[str, float]:
    """Measure average execution times (ms) over multiple runs after a warmup pass."""
    # Warmup
    warm_blur = cv2.GaussianBlur(img_gray, (3, 3), 0)
    _ = cv2.Sobel(warm_blur, cv2.CV_64F, 1, 0, ksize=3)
    _ = cv2.Canny(warm_blur, 100, 200)

    t_blur: list[float] = []
    t_sobel: list[float] = []
    t_canny: list[float] = []

    for _ in range(runs):
        t0 = time.perf_counter()
        blur = cv2.GaussianBlur(img_gray, (3, 3), 0)
        t1 = time.perf_counter()
        t_blur.append((t1 - t0) * 1000.0)

        t2 = time.perf_counter()
        sx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
        sy = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
        _ = cv2.magnitude(sx, sy)
        t3 = time.perf_counter()
        t_sobel.append((t3 - t2) * 1000.0)

        t4 = time.perf_counter()
        _ = cv2.Canny(blur, 100, 200)
        t5 = time.perf_counter()
        t_canny.append((t5 - t4) * 1000.0)

    mean_blur = float(np.mean(t_blur))
    mean_sobel = float(np.mean(t_sobel))
    mean_canny = float(np.mean(t_canny))

    return {
        "runs": runs,
        "gaussian_blur_3x3_ms": round(mean_blur, 4),
        "sobel_gx_gy_magnitude_ms": round(mean_sobel, 4),
        "sobel_pipeline_total_ms": round(mean_blur + mean_sobel, 4),
        "canny_100_200_ms": round(mean_canny, 4),
        "canny_pipeline_total_ms": round(mean_blur + mean_canny, 4),
    }


def save_fig1_required_side_by_side(
    img_gray: np.ndarray,
    sobel_mag: np.ndarray,
    canny_edges: np.ndarray,
    sobel_gt100_metrics: dict[str, Any],
    canny_metrics: dict[str, Any],
    out_path: Path,
) -> None:
    """Save 3-panel side-by-side comparison: Original, Sobel, and Canny Edge Detection."""
    h, w = img_gray.shape
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    fig.suptitle(
        "CSST106 Lab 02: Edge Detection Comparison — Original vs. Sobel vs. Canny",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    axes[0].imshow(img_gray, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title(
        f"Original Image (Grayscale)\nShape: ({h}, {w}) | dtype={img_gray.dtype}",
        pad=8,
    )
    axes[0].set_xlabel("X (Width, px)")
    axes[0].set_ylabel("Y (Height, px)")

    axes[1].imshow(sobel_mag, cmap="gray", vmin=0, vmax=float(np.max(sobel_mag)))
    axes[1].set_title(
        f"Sobel Edge Detection (ksize=3)\nContinuous |G| (max={np.max(sobel_mag):.1f}, "
        f"|G|>100: {sobel_gt100_metrics['density_pct']:.2f}%)",
        pad=8,
    )
    axes[1].set_xlabel("X (Width, px)")
    axes[1].set_ylabel("Y (Height, px)")

    axes[2].imshow(canny_edges, cmap="gray", vmin=0, vmax=255)
    axes[2].set_title(
        f"Canny Edge Detection (100, 200)\n1-px Binary ({canny_metrics['edge_pixels']:,} px, "
        f"{canny_metrics['density_pct']:.2f}%)",
        pad=8,
    )
    axes[2].set_xlabel("X (Width, px)")
    axes[2].set_ylabel("Y (Height, px)")

    fig.tight_layout(rect=[0, 0, 1, 0.91], w_pad=1.6)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_fig2_sobel_directional_gradients(
    img_blur: np.ndarray,
    sobel_x: np.ndarray,
    sobel_y: np.ndarray,
    sobel_mag: np.ndarray,
    out_path: Path,
) -> None:
    """Save 2x2 decomposition: Gaussian Blur, |Gx| (vertical), |Gy| (horizontal), and |G|."""
    abs_x = np.abs(sobel_x)
    abs_y = np.abs(sobel_y)

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.9))
    fig.suptitle(
        "Sobel Directional Gradient Decomposition (ksize=3 after 3x3 Gaussian Blur)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    panels = [
        (
            axes[0, 0],
            img_blur,
            (0.0, 255.0),
            "Gaussian Blurred Grayscale (3x3, sigma=0)\nSuppresses high-frequency sensor grain before differentiation",
            "Intensity (0-255)",
        ),
        (
            axes[0, 1],
            abs_x,
            (0.0, float(np.max(abs_x))),
            f"Sobel |Gx| (dx=1, dy=0) — Vertical Edges\nResponds to vertical mullions & fluted pier (max={np.max(abs_x):.1f})",
            "Gradient |Gx|",
        ),
        (
            axes[1, 0],
            abs_y,
            (0.0, float(np.max(abs_y))),
            f"Sobel |Gy| (dx=0, dy=1) — Horizontal Edges\nResponds to horizontal mullions & louvers (max={np.max(abs_y):.1f})",
            "Gradient |Gy|",
        ),
        (
            axes[1, 1],
            sobel_mag,
            (0.0, float(np.max(sobel_mag))),
            f"Combined Magnitude sqrt(Gx^2 + Gy^2)\nIsotropic response across vertical, horizontal, diagonal & curves (max={np.max(sobel_mag):.1f})",
            "Magnitude |G|",
        ),
    ]

    for ax, data, (vmin, vmax), title, cbar_label in panels:
        im = ax.imshow(data, cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_title(title, pad=8)
        ax.set_xlabel("X (Width, px)")
        ax.set_ylabel("Y (Height, px)")
        cbar = fig.colorbar(im, ax=ax, fraction=0.040, pad=0.03)
        cbar.set_label(cbar_label, fontsize=8.5)

    fig.tight_layout(rect=[0, 0, 1, 0.94], h_pad=2.2, w_pad=1.8)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_fig3_gaussian_blur_effect(
    sobel_no_blur: np.ndarray,
    sobel_blur: np.ndarray,
    canny_no_blur: np.ndarray,
    canny_blur: np.ndarray,
    blur_comparison: dict[str, Any],
    out_path: Path,
) -> None:
    """Save 2x2 comparison of Sobel & Canny WITHOUT vs. WITH 3x3 Gaussian blur."""
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.9))
    fig.suptitle(
        "Effect of 3x3 Gaussian Blur Preprocessing on Noise Sensitivity (Without vs. With Blur)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    s_vmax = float(max(np.max(sobel_no_blur), np.max(sobel_blur)))
    s_no = blur_comparison["sobel_gt_100_no_blur"]
    s_yes = blur_comparison["sobel_gt_100_with_blur"]
    c_no = blur_comparison["canny_no_blur"]
    c_yes = blur_comparison["canny_with_blur"]

    panels = [
        (
            axes[0, 0],
            sobel_no_blur,
            (0.0, s_vmax),
            f"Sobel |G| WITHOUT Gaussian Blur\nStrong Edges (|G|>100): {s_no['edge_pixels']:,} px ({s_no['density_pct']:.2f}%) | Noise floor elevated",
            f"|G|>100: {s_no['edge_pixels']:,} px\nmean |G|: {blur_comparison['sobel_mean_no_blur']:.2f}",
        ),
        (
            axes[0, 1],
            sobel_blur,
            (0.0, s_vmax),
            f"Sobel |G| WITH (3x3) Gaussian Blur\nStrong Edges (|G|>100): {s_yes['edge_pixels']:,} px ({blur_comparison['sobel_gt_100_delta_pct']:+.1f}% vs. no blur)",
            f"|G|>100: {s_yes['edge_pixels']:,} px\nmean |G|: {blur_comparison['sobel_mean_with_blur']:.2f}",
        ),
        (
            axes[1, 0],
            canny_no_blur,
            (0.0, 255.0),
            f"Canny (100, 200) WITHOUT Gaussian Blur\nEdge Pixels: {c_no['edge_pixels']:,} px ({c_no['density_pct']:.2f}%) | {c_no['connected_components']:,} components",
            f"Edges: {c_no['edge_pixels']:,} px\nComponents: {c_no['connected_components']:,}",
        ),
        (
            axes[1, 1],
            canny_blur,
            (0.0, 255.0),
            f"Canny (100, 200) WITH (3x3) Gaussian Blur\nEdge Pixels: {c_yes['edge_pixels']:,} px ({blur_comparison['canny_delta_pct']:+.1f}%) | {c_yes['connected_components']:,} components",
            f"Edges: {c_yes['edge_pixels']:,} px ({blur_comparison['canny_delta_pct']:+.1f}%)\nComponents: {c_yes['connected_components']:,}",
        ),
    ]

    for ax, data, (vmin, vmax), title, badge_text in panels:
        ax.imshow(data, cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_title(title, pad=8)
        ax.set_xlabel("X (Width, px)")
        ax.set_ylabel("Y (Height, px)")
        ax.text(
            0.98,
            0.96,
            badge_text,
            transform=ax.transAxes,
            va="top",
            ha="right",
            fontsize=8.2,
            fontweight="bold",
            color="#00e5ff",
            bbox=dict(boxstyle="round,pad=0.3", fc="#111111", ec="#00e5ff", alpha=0.86, lw=1.0),
        )

    fig.tight_layout(rect=[0, 0, 1, 0.94], h_pad=2.2, w_pad=1.6)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_fig4_canny_thresholds_and_zoom(
    img_blur: np.ndarray,
    sobel_mag: np.ndarray,
    canny_low: np.ndarray,
    canny_base: np.ndarray,
    canny_high: np.ndarray,
    ablation: dict[str, Any],
    zoom_roi: dict[str, int],
    out_path: Path,
) -> None:
    """Save 2x3 figure: Canny threshold ablation (top) and zoomed thickness comparison (bottom)."""
    x1, x2, y1, y2 = zoom_roi["x1"], zoom_roi["x2"], zoom_roi["y1"], zoom_roi["y2"]

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2))
    fig.suptitle(
        "Canny Hysteresis Threshold Ablation & Zoomed Contour Thickness Comparison (Sobel vs. Canny NMS)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    top_specs = [
        (
            axes[0, 0],
            canny_low,
            "Canny (50, 100) — Sensitive\n"
            f"{ablation['canny_50_100']['edge_pixels']:,} px ({ablation['canny_50_100']['density_pct']:.2f}%) | "
            f"{ablation['canny_50_100']['connected_components']:,} comp.",
        ),
        (
            axes[0, 1],
            canny_base,
            "Canny (100, 200) — Baseline\n"
            f"{ablation['canny_100_200']['edge_pixels']:,} px ({ablation['canny_100_200']['density_pct']:.2f}%) | "
            f"{ablation['canny_100_200']['connected_components']:,} comp.",
        ),
        (
            axes[0, 2],
            canny_high,
            "Canny (150, 300) — Strict\n"
            f"{ablation['canny_150_300']['edge_pixels']:,} px ({ablation['canny_150_300']['density_pct']:.2f}%) | "
            f"{ablation['canny_150_300']['connected_components']:,} comp.",
        ),
    ]

    for idx, (ax, arr, title) in enumerate(top_specs):
        ax.imshow(arr, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, pad=8)
        ax.set_xlabel("X (Width, px)")
        ax.set_ylabel("Y (Height, px)")
        if idx == 1:
            rect = patches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1, linewidth=2.0, edgecolor="#00e5ff", facecolor="none", linestyle="--"
            )
            ax.add_patch(rect)
            ax.text(
                x1,
                max(y1 - 16, 28),
                "Zoom ROI",
                color="#00e5ff",
                fontsize=8.2,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="#111111", ec="#00e5ff", alpha=0.88),
            )

    # Bottom row: Zoomed ROI comparing Blurred Grayscale, Sobel Magnitude, and Canny 1-px NMS
    roi_blur = img_blur[y1:y2, x1:x2]
    roi_sobel = sobel_mag[y1:y2, x1:x2]
    roi_canny = canny_base[y1:y2, x1:x2]

    bottom_specs = [
        (
            axes[1, 0],
            roi_blur,
            (0.0, 255.0),
            f"Zoom ROI: Gaussian Blurred Input\nArchway & Awning (x={x1}:{x2}, y={y1}:{y2})",
        ),
        (
            axes[1, 1],
            roi_sobel,
            (0.0, float(np.max(sobel_mag))),
            "Zoom ROI: Sobel Magnitude |G|\nThick multi-pixel continuous ridges",
        ),
        (
            axes[1, 2],
            roi_canny,
            (0.0, 255.0),
            "Zoom ROI: Canny (100, 200)\n1-px thinned binary contours (NMS)",
        ),
    ]

    for ax, arr, (vmin, vmax), title in bottom_specs:
        ax.imshow(arr, cmap="gray", vmin=vmin, vmax=vmax, extent=[x1, x2, y2, y1], interpolation="nearest")
        ax.set_title(title, pad=8)
        ax.set_xlabel("X Coordinate (px)")
        ax.set_ylabel("Y Coordinate (px)")

    fig.tight_layout(rect=[0, 0, 1, 0.94], h_pad=2.4, w_pad=2.2)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_fig5_scanline_and_metrics(
    img_blur: np.ndarray,
    sobel_mag: np.ndarray,
    canny_base: np.ndarray,
    scanline_y: int,
    metrics_summary: dict[str, Any],
    out_path: Path,
) -> None:
    """Save composite figure: horizontal scanline profile + edge count bar chart + magnitude histogram."""
    width = img_blur.shape[1]
    xs = np.arange(width)

    gray_profile = img_blur[scanline_y, :].astype(np.float64)
    sobel_profile = sobel_mag[scanline_y, :]
    canny_profile = (canny_base[scanline_y, :] > 0).astype(np.float64)
    canny_xs = xs[canny_profile > 0]

    fig = plt.figure(figsize=(15.0, 9.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.36, wspace=0.24)
    fig.suptitle(
        "Quantitative Edge Profile & Distribution Analysis — Sobel Continuous Magnitude vs. Canny Binary Impulses",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A (Top, spanning both columns): Horizontal scanline at y = scanline_y
    ax_scan = fig.add_subplot(gs[0, :])
    ax_scan.plot(xs, sobel_profile, color="#1f77b4", lw=1.45, label="Sobel Magnitude |G| (Continuous)", zorder=3)
    ax_scan.plot(
        xs,
        gray_profile,
        color="#6e7681",
        lw=1.0,
        ls="--",
        alpha=0.65,
        label="Blurred Grayscale Intensity (0-255)",
        zorder=2,
    )
    if len(canny_xs) > 0:
        impulse_height = float(np.max(sobel_profile)) * 0.92
        ax_scan.vlines(
            canny_xs,
            0.0,
            impulse_height,
            colors="#d62728",
            linewidth=1.25,
            alpha=0.85,
            label=f"Canny (100, 200) 1-px Binary Impulses (n={len(canny_xs)} along y={scanline_y})",
            zorder=4,
        )

    # Shaded anatomical regions along y = 350
    regions = [
        (70, 122, "Fluted Pier", "#e8eef5"),
        (136, 450, "Window Mullions", "#eef6ee"),
        (480, 696, "Archway", "#f7efe8"),
        (869, 1021, "Dark Sphere", "#edeef7"),
        (1024, 1118, "Pale Sphere", "#f5f5e8"),
    ]
    y_top = max(float(np.max(sobel_profile)) * 1.15, 300.0)
    for rx1, rx2, rlabel, rcol in regions:
        ax_scan.axvspan(rx1, rx2, color=rcol, alpha=0.55, zorder=1)
        ax_scan.text(
            0.5 * (rx1 + rx2),
            y_top * 0.95,
            rlabel,
            ha="center",
            va="top",
            fontsize=8.0,
            fontweight="bold",
            color="#333333",
        )

    ax_scan.set_xlim(0, width - 1)
    ax_scan.set_ylim(0, y_top)
    ax_scan.set_title(
        f"Horizontal Scanline Profile at y = {scanline_y}: Smooth Gradients vs. Sharp Binary Edge Impulses",
        pad=26,
    )
    ax_scan.set_xlabel("X Coordinate (px)")
    ax_scan.set_ylabel("Intensity / Gradient Magnitude")
    ax_scan.grid(True, linestyle=":", alpha=0.5)
    ax_scan.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        fontsize=8.3,
        framealpha=0.95,
    )

    # Panel B (Bottom-Left): Quantitative Edge Pixel Count & Density Comparison
    ax_bar = fig.add_subplot(gs[1, 0])
    ablation = metrics_summary["canny_threshold_ablation"]
    blur_cmp = metrics_summary["blur_vs_no_blur"]
    counts_data = metrics_summary["edge_counts_and_density"]

    labels = [
        "Sobel |G|>50\n(Blur)",
        "Sobel |G|>100\n(Blur)",
        "Canny (50,100)\n(Blur)",
        "Canny (100,200)\n(No Blur)",
        "Canny (100,200)\n(Blur)",
        "Canny (150,300)\n(Blur)",
    ]
    values = [
        counts_data["sobel_gt_50"]["edge_pixels"],
        counts_data["sobel_gt_100"]["edge_pixels"],
        ablation["canny_50_100"]["edge_pixels"],
        blur_cmp["canny_no_blur"]["edge_pixels"],
        ablation["canny_100_200"]["edge_pixels"],
        ablation["canny_150_300"]["edge_pixels"],
    ]
    densities = [
        counts_data["sobel_gt_50"]["density_pct"],
        counts_data["sobel_gt_100"]["density_pct"],
        ablation["canny_50_100"]["density_pct"],
        blur_cmp["canny_no_blur"]["density_pct"],
        ablation["canny_100_200"]["density_pct"],
        ablation["canny_150_300"]["density_pct"],
    ]
    colors = ["#4c78a8", "#2b5c8f", "#f58518", "#9ecae9", "#d62728", "#8c1d18"]

    x_pos = np.arange(len(labels))
    bars = ax_bar.bar(x_pos, values, color=colors, width=0.62, edgecolor="#222222", linewidth=0.7)
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(labels, fontsize=7.8)
    ax_bar.set_ylim(0, max(values) * 1.20)
    ax_bar.set_ylabel("Edge Pixel Count (out of 960,000)")
    ax_bar.set_title("Edge Pixel Counts & Density (%) Across Methods & Thresholds", pad=8)
    ax_bar.grid(axis="y", linestyle=":", alpha=0.5)

    for bar, val, dens in zip(bars, values, densities):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(values) * 0.02,
            f"{val:,}\n({dens:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=7.4,
            fontweight="bold",
        )

    # Panel C (Bottom-Right): Sobel Gradient Magnitude Distribution (log y-scale)
    ax_hist = fig.add_subplot(gs[1, 1])
    mag_flat = sobel_mag.ravel()
    bins = np.linspace(0.0, float(np.max(mag_flat)), 80)
    ax_hist.hist(mag_flat, bins=bins, color="#3b75af", edgecolor="white", linewidth=0.35, alpha=0.88, log=True)
    p95 = metrics_summary["sobel_stats"]["sobel_magnitude"]["p95"]
    p99 = metrics_summary["sobel_stats"]["sobel_magnitude"]["p99"]

    for thresh, col, ls, lbl in [
        (50.0, "#ff7f0e", "--", "T = 50"),
        (100.0, "#2ca02c", "--", "T = 100 (Canny Low)"),
        (200.0, "#d62728", "--", "T = 200 (Canny High)"),
        (p95, "#6a3d9a", ":", f"p95 = {p95:.1f}"),
        (p99, "#111111", ":", f"p99 = {p99:.1f}"),
    ]:
        ax_hist.axvline(thresh, color=col, linestyle=ls, linewidth=1.5, label=lbl)

    ax_hist.set_title("Sobel Magnitude Distribution (Log Pixel Count)", pad=8)
    ax_hist.set_xlabel("Sobel Magnitude |G| = sqrt(Gx^2 + Gy^2)")
    ax_hist.set_ylabel("Pixel Count (log10 scale)")
    ax_hist.grid(True, which="both", linestyle=":", alpha=0.45)
    ax_hist.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.09)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_lab(image_path: Path, outputs_dir: Path, show: bool = False) -> dict[str, Any]:
    """Execute the CSST106 Lab 02 edge detection pipeline and write all outputs."""
    outputs_dir.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    print("=" * 74)
    print("CSST106 LAB EXERCISE 3 (EXPERIMENT 02): EDGE DETECTION (SOBEL & CANNY)")
    print("=" * 74)

    # 1. Load image in grayscale
    img_gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        raise FileNotFoundError(f"Failed to load grayscale image at: {image_path}")

    height, width = img_gray.shape
    total_pixels = int(height * width)
    file_size_bytes = int(image_path.stat().st_size)

    print(f"\n1. Grayscale Input Loaded: {image_path}")
    print(f"   Shape : {img_gray.shape} ({width}W x {height}H) | Pixels: {total_pixels:,}")
    print(f"   Dtype : {img_gray.dtype} | File size: {file_size_bytes:,} bytes")

    # 2. Apply Gaussian blur (3x3)
    img_blur = cv2.GaussianBlur(img_gray, (3, 3), 0)
    print("\n2. Gaussian Blur Applied: cv2.GaussianBlur(img, (3, 3), 0)")
    print(
        f"   Input std={np.std(img_gray):.4f} -> Blurred std={np.std(img_blur):.4f} "
        "(high-frequency noise smoothed prior to differentiation)"
    )

    # 3. Sobel Edge Detection (blurred and unblurred baseline for ablation)
    sobelx = cv2.Sobel(img_blur, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(img_blur, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = cv2.magnitude(sobelx, sobely)

    sobelx_noblur = cv2.Sobel(img_gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely_noblur = cv2.Sobel(img_gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag_noblur = cv2.magnitude(sobelx_noblur, sobely_noblur)

    abs_x = np.abs(sobelx)
    abs_y = np.abs(sobely)

    sobel_stats = {
        "sobel_x_signed": compute_array_stats(sobelx, include_percentiles=False),
        "sobel_x_abs": compute_array_stats(abs_x, include_percentiles=True),
        "sobel_y_signed": compute_array_stats(sobely, include_percentiles=False),
        "sobel_y_abs": compute_array_stats(abs_y, include_percentiles=True),
        "sobel_magnitude": compute_array_stats(sobel_mag, include_percentiles=True),
        "sobel_no_blur_magnitude": compute_array_stats(sobel_mag_noblur, include_percentiles=True),
    }

    print("\n3. Sobel Edge Detection (ksize=3, CV_64F):")
    print(
        f"   |Gx| stats : min={sobel_stats['sobel_x_abs']['min']:.2f}, "
        f"max={sobel_stats['sobel_x_abs']['max']:.2f}, "
        f"mean={sobel_stats['sobel_x_abs']['mean']:.2f}, std={sobel_stats['sobel_x_abs']['std']:.2f}, "
        f"p95={sobel_stats['sobel_x_abs']['p95']:.2f}, p99={sobel_stats['sobel_x_abs']['p99']:.2f}"
    )
    print(
        f"   |Gy| stats : min={sobel_stats['sobel_y_abs']['min']:.2f}, "
        f"max={sobel_stats['sobel_y_abs']['max']:.2f}, "
        f"mean={sobel_stats['sobel_y_abs']['mean']:.2f}, std={sobel_stats['sobel_y_abs']['std']:.2f}, "
        f"p95={sobel_stats['sobel_y_abs']['p95']:.2f}, p99={sobel_stats['sobel_y_abs']['p99']:.2f}"
    )
    print(
        f"   |G|  stats : min={sobel_stats['sobel_magnitude']['min']:.2f}, "
        f"max={sobel_stats['sobel_magnitude']['max']:.2f}, "
        f"mean={sobel_stats['sobel_magnitude']['mean']:.2f}, std={sobel_stats['sobel_magnitude']['std']:.2f}, "
        f"p95={sobel_stats['sobel_magnitude']['p95']:.2f}, p99={sobel_stats['sobel_magnitude']['p99']:.2f}"
    )

    # 4. Canny Edge Detection (baseline 100,200 + ablations + no-blur comparison)
    canny_100_200 = cv2.Canny(img_blur, 100, 200)
    canny_50_100 = cv2.Canny(img_blur, 50, 100)
    canny_150_300 = cv2.Canny(img_blur, 150, 300)
    canny_noblur_100_200 = cv2.Canny(img_gray, 100, 200)

    sobel_nonzero_metrics = compute_binary_edge_metrics(sobel_mag > 0)
    sobel_gt50_metrics = compute_binary_edge_metrics(sobel_mag > 50.0)
    sobel_gt100_metrics = compute_binary_edge_metrics(sobel_mag > 100.0)
    sobel_gt150_metrics = compute_binary_edge_metrics(sobel_mag > 150.0)

    sobel_gt50_noblur = compute_binary_edge_metrics(sobel_mag_noblur > 50.0)
    sobel_gt100_noblur = compute_binary_edge_metrics(sobel_mag_noblur > 100.0)

    canny_base_metrics = compute_binary_edge_metrics(canny_100_200)
    canny_low_metrics = compute_binary_edge_metrics(canny_50_100)
    canny_high_metrics = compute_binary_edge_metrics(canny_150_300)
    canny_noblur_metrics = compute_binary_edge_metrics(canny_noblur_100_200)

    edge_counts_and_density = {
        "sobel_nonzero": sobel_nonzero_metrics,
        "sobel_gt_50": sobel_gt50_metrics,
        "sobel_gt_100": sobel_gt100_metrics,
        "sobel_gt_150": sobel_gt150_metrics,
        "canny_100_200": canny_base_metrics,
    }

    canny_delta_px = canny_base_metrics["edge_pixels"] - canny_noblur_metrics["edge_pixels"]
    canny_delta_pct = round((canny_delta_px / canny_noblur_metrics["edge_pixels"]) * 100.0, 2)

    s50_delta_px = sobel_gt50_metrics["edge_pixels"] - sobel_gt50_noblur["edge_pixels"]
    s50_delta_pct = round((s50_delta_px / sobel_gt50_noblur["edge_pixels"]) * 100.0, 2)

    s100_delta_px = sobel_gt100_metrics["edge_pixels"] - sobel_gt100_noblur["edge_pixels"]
    s100_delta_pct = round((s100_delta_px / sobel_gt100_noblur["edge_pixels"]) * 100.0, 2)

    blur_vs_no_blur = {
        "canny_no_blur": canny_noblur_metrics,
        "canny_with_blur": canny_base_metrics,
        "canny_delta_pixels": int(canny_delta_px),
        "canny_delta_pct": canny_delta_pct,
        "sobel_gt_50_no_blur": sobel_gt50_noblur,
        "sobel_gt_50_with_blur": sobel_gt50_metrics,
        "sobel_gt_50_delta_pixels": int(s50_delta_px),
        "sobel_gt_50_delta_pct": s50_delta_pct,
        "sobel_gt_100_no_blur": sobel_gt100_noblur,
        "sobel_gt_100_with_blur": sobel_gt100_metrics,
        "sobel_gt_100_delta_pixels": int(s100_delta_px),
        "sobel_gt_100_delta_pct": s100_delta_pct,
        "sobel_mean_no_blur": sobel_stats["sobel_no_blur_magnitude"]["mean"],
        "sobel_mean_with_blur": sobel_stats["sobel_magnitude"]["mean"],
    }

    canny_threshold_ablation = {
        "canny_50_100": canny_low_metrics,
        "canny_100_200": canny_base_metrics,
        "canny_150_300": canny_high_metrics,
    }

    print("\n4. Edge Pixel Counts, Density & Connected Components:")
    for key, label in [
        ("sobel_nonzero", "Sobel |G| > 0 (all non-zero)"),
        ("sobel_gt_50", "Sobel |G| > 50"),
        ("sobel_gt_100", "Sobel |G| > 100"),
        ("sobel_gt_150", "Sobel |G| > 150"),
        ("canny_100_200", "Canny (100, 200)"),
    ]:
        m = edge_counts_and_density[key]
        print(
            f"   {label:<28s}: {m['edge_pixels']:>7,d} px ({m['density_pct']:>6.2f}%) | "
            f"components={m['connected_components']:>5,d} | contours={m['contour_count']:>5,d}"
        )

    print("\n5. Blur vs. No-Blur Effect:")
    print(
        f"   Canny (100,200) : {canny_noblur_metrics['edge_pixels']:,} px (no blur) -> "
        f"{canny_base_metrics['edge_pixels']:,} px (3x3 blur) | delta={canny_delta_px:+,d} px ({canny_delta_pct:+.2f}%)"
    )
    print(
        f"   Sobel |G| > 100 : {sobel_gt100_noblur['edge_pixels']:,} px (no blur) -> "
        f"{sobel_gt100_metrics['edge_pixels']:,} px (3x3 blur) | delta={s100_delta_px:+,d} px ({s100_delta_pct:+.2f}%)"
    )
    print(
        f"   Sobel |G| > 50  : {sobel_gt50_noblur['edge_pixels']:,} px (no blur) -> "
        f"{sobel_gt50_metrics['edge_pixels']:,} px (3x3 blur) | delta={s50_delta_px:+,d} px ({s50_delta_pct:+.2f}%)"
    )
    print(
        f"   Sobel Mean |G|  : {blur_vs_no_blur['sobel_mean_no_blur']:.2f} (no blur) -> "
        f"{blur_vs_no_blur['sobel_mean_with_blur']:.2f} (3x3 blur)"
    )

    print("\n6. Canny Threshold Ablation:")
    for key, label in [
        ("canny_50_100", "Canny (50, 100)"),
        ("canny_100_200", "Canny (100, 200)"),
        ("canny_150_300", "Canny (150, 300)"),
    ]:
        m = canny_threshold_ablation[key]
        print(
            f"   {label:<18s}: {m['edge_pixels']:>7,d} px ({m['density_pct']:>5.2f}%) | "
            f"components={m['connected_components']:>5,d} | contours={m['contour_count']:>5,d}"
        )

    # 7. Benchmark execution timings over 20 runs
    timings = benchmark_pipeline(img_gray, runs=20)
    print(f"\n7. Average Execution Times ({timings['runs']} runs):")
    print(f"   GaussianBlur (3x3)       : {timings['gaussian_blur_3x3_ms']:.4f} ms")
    print(f"   Sobel (Gx, Gy, mag)      : {timings['sobel_gx_gy_magnitude_ms']:.4f} ms")
    print(f"   Full Sobel Pipeline      : {timings['sobel_pipeline_total_ms']:.4f} ms")
    print(f"   Canny (100, 200)         : {timings['canny_100_200_ms']:.4f} ms")
    print(f"   Full Canny Pipeline      : {timings['canny_pipeline_total_ms']:.4f} ms")

    # 8. Save Raw PNGs
    raw_files = {
        "01_original_gray.png": img_gray,
        "02_gaussian_blur.png": img_blur,
        "03_sobel_x.png": normalize_to_uint8(abs_x),
        "04_sobel_y.png": normalize_to_uint8(abs_y),
        "05_sobel_magnitude.png": normalize_to_uint8(sobel_mag),
        "06_canny_100_200.png": canny_100_200,
    }
    for fname, arr in raw_files.items():
        cv2.imwrite(str(outputs_dir / fname), arr)

    # 9. Save Five 200-DPI Annotated Matplotlib Figures
    zoom_roi = {"x1": 435, "y1": 185, "x2": 645, "y2": 345}
    scanline_y = 350

    fig_paths = {
        "fig1": outputs_dir / "fig1_required_side_by_side.png",
        "fig2": outputs_dir / "fig2_sobel_directional_gradients.png",
        "fig3": outputs_dir / "fig3_gaussian_blur_effect.png",
        "fig4": outputs_dir / "fig4_canny_thresholds_and_zoom.png",
        "fig5": outputs_dir / "fig5_scanline_and_metrics.png",
    }

    results: dict[str, Any] = {
        "input_image": {
            "path": str(image_path),
            "height": int(height),
            "width": int(width),
            "total_pixels": total_pixels,
            "dtype": str(img_gray.dtype),
            "file_size_bytes": file_size_bytes,
        },
        "environment": {
            "python": sys.version.split()[0],
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "sobel_stats": sobel_stats,
        "edge_counts_and_density": edge_counts_and_density,
        "blur_vs_no_blur": blur_vs_no_blur,
        "canny_threshold_ablation": canny_threshold_ablation,
        "timings_ms_20_runs": timings,
        "scanline_y": scanline_y,
        "zoom_roi": zoom_roi,
        "outputs": {
            "raw_images": [str(outputs_dir / name) for name in raw_files],
            "figures": {k: str(v) for k, v in fig_paths.items()},
        },
    }

    save_fig1_required_side_by_side(
        img_gray, sobel_mag, canny_100_200, sobel_gt100_metrics, canny_base_metrics, fig_paths["fig1"]
    )
    save_fig2_sobel_directional_gradients(img_blur, sobelx, sobely, sobel_mag, fig_paths["fig2"])
    save_fig3_gaussian_blur_effect(
        sobel_mag_noblur, sobel_mag, canny_noblur_100_200, canny_100_200, blur_vs_no_blur, fig_paths["fig3"]
    )
    save_fig4_canny_thresholds_and_zoom(
        img_blur,
        sobel_mag,
        canny_50_100,
        canny_100_200,
        canny_150_300,
        canny_threshold_ablation,
        zoom_roi,
        fig_paths["fig4"],
    )
    save_fig5_scanline_and_metrics(img_blur, sobel_mag, canny_100_200, scanline_y, results, fig_paths["fig5"])

    print(f"\nSaved 6 raw PNGs and 5 figures (200 DPI) to: {outputs_dir}")

    results_path = outputs_dir / "results.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved metrics JSON to: {results_path}")

    if show:
        cv2.imshow("Original Image", img_gray)
        cv2.imshow("Sobel Edge Detection", normalize_to_uint8(sobel_mag))
        cv2.imshow("Canny Edge Detection (100, 200)", canny_100_200)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return results


def parse_args() -> argparse.Namespace:
    lab_dir = Path(__file__).resolve().parent
    default_img = lab_dir / "input.jpg"
    default_out = lab_dir / "outputs"
    parser = argparse.ArgumentParser(description="CSST106 Lab 02 Edge Detection (Sobel & Canny)")
    parser.add_argument("--image", type=Path, default=default_img, help="Path to input image")
    parser.add_argument("--outputs", type=Path, default=default_out, help="Directory for output files")
    parser.add_argument(
        "--show",
        action="store_true",
        default=False,
        help="Display interactive cv2.imshow() windows (blocks until keypress)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.outputs.mkdir(parents=True, exist_ok=True)
    tee = TeeLogger(sys.stdout)
    old_stdout = sys.stdout
    sys.stdout = tee
    try:
        run_lab(args.image, args.outputs, show=args.show)
    finally:
        sys.stdout = old_stdout

    console_path = args.outputs / "console_output.txt"
    console_path.write_text(tee.getvalue(), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
