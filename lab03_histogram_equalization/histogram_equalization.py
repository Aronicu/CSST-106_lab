"""CSST106 Lab Exercise 3: Histogram Equalization and Contrast Adjustment.

Implements the complete OpenCV histogram equalization and contrast adjustment
pipeline across grayscale, color, and unevenly illuminated scenes:
  Part 1 — Histogram Equalization:
    - Load grayscale & color images; convert color to grayscale (COLOR_BGR2GRAY)
    - Compute 256-bin histograms (cv2.calcHist) and normalized CDFs
    - Apply global grayscale equalization via cv2.equalizeHist()
    - Apply luminance-preserving color equalization in YUV (Y channel) and
      HSV (V channel), alongside naive per-channel BGR equalization for
      color-shift artifact comparison
  Part 2 — Contrast Adjustment:
    - Linear contrast stretching: min-max scaling, 2nd-98th percentile
      stretching (float32-safe against NumPy 2.x uint8 underflow), and linear
      gain/bias via cv2.convertScaleAbs()
    - CLAHE via cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) on
      grayscale scenes and color YUV Y-channel
    - CLAHE parameter sweep across clipLimit in [1.0, 2.0, 4.0, 8.0] and
      tileGridSize in [(4, 4), (8, 8), (16, 16)]
  Outputs:
    - Raw processed PNGs (01_..14_) in outputs/
    - Five 200-DPI annotated Matplotlib figures in outputs/
    - Structured quantitative metrics in outputs/results.json
    - Full captured console log in outputs/console_output.txt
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

# Use non-interactive backend for headless figure export
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


# Flat background ROI in low_contrast_gray.png (x1, y1, x2, y2) for noise measurement
FLAT_NOISE_ROI = {"x1": 16, "y1": 16, "x2": 228, "y2": 172}
# Local shadow & highlight ROIs in uneven_lighting_gray.png
SHADOW_ROI = {"x1": 70, "y1": 105, "x2": 335, "y2": 435}
HIGHLIGHT_ROI = {"x1": 575, "y1": 110, "x2": 885, "y2": 420}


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
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.8,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 200,
        }
    )


def compute_hist_and_cdf(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute 256-bin histogram via cv2.calcHist and normalized CDF in [0, 1]."""
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel().astype(np.float64)
    total = float(gray.size)
    cdf = np.cumsum(hist) / max(total, 1.0)
    return hist, cdf


def compute_shannon_entropy(gray: np.ndarray) -> float:
    """Compute Shannon entropy (bits/pixel) from a uint8 2D grayscale array."""
    hist, _ = compute_hist_and_cdf(gray)
    probs = hist / max(float(gray.size), 1.0)
    nonzero = probs[probs > 0.0]
    return float(-np.sum(nonzero * np.log2(nonzero)))


def extract_luminance(img: np.ndarray) -> np.ndarray:
    """Return a 2D uint8 luminance array (direct for grayscale, Y-channel for BGR)."""
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2YUV)[:, :, 0]


def compute_image_metrics(
    img: np.ndarray,
    roi: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Compute dimensional, intensity, contrast, entropy, and flat-noise metrics."""
    lum = extract_luminance(img)
    i_min = float(np.min(lum))
    i_max = float(np.max(lum))
    denom = i_max + i_min
    michelson = (i_max - i_min) / denom if denom > 0.0 else 0.0
    p2, p98 = np.percentile(lum, [2.0, 98.0])

    h, w = img.shape[:2]
    channels = 1 if img.ndim == 2 else int(img.shape[2])

    metrics: dict[str, Any] = {
        "dimensions": {"height": int(h), "width": int(w), "channels": channels},
        "dtype": str(img.dtype),
        "min": int(i_min),
        "max": int(i_max),
        "mean": round(float(np.mean(lum)), 4),
        "std": round(float(np.std(lum)), 4),
        "median": round(float(np.median(lum)), 4),
        "p2": round(float(p2), 4),
        "p98": round(float(p98), 4),
        "dynamic_range": int(i_max - i_min),
        "michelson_contrast": round(float(michelson), 4),
        "shannon_entropy": round(compute_shannon_entropy(lum), 4),
    }

    if roi is not None:
        patch = lum[roi["y1"] : roi["y2"], roi["x1"] : roi["x2"]]
        metrics["flat_region_noise_std"] = round(float(np.std(patch)), 4)

    return metrics


def compute_roi_metrics(gray: np.ndarray, roi: dict[str, int]) -> dict[str, float]:
    """Compute local intensity, contrast, and entropy metrics within a crop ROI."""
    patch = gray[roi["y1"] : roi["y2"], roi["x1"] : roi["x2"]]
    i_min = float(np.min(patch))
    i_max = float(np.max(patch))
    denom = i_max + i_min
    michelson = (i_max - i_min) / denom if denom > 0.0 else 0.0
    return {
        "min": int(i_min),
        "max": int(i_max),
        "mean": round(float(np.mean(patch)), 4),
        "std": round(float(np.std(patch)), 4),
        "dynamic_range": int(i_max - i_min),
        "michelson_contrast": round(float(michelson), 4),
        "shannon_entropy": round(compute_shannon_entropy(patch), 4),
    }


def compute_color_preservation_metrics(orig_bgr: np.ndarray, proc_bgr: np.ndarray) -> dict[str, Any]:
    """Measure per-channel RGB shifts and circular hue error (degrees) vs. original."""
    orig_hsv = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    proc_hsv = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)

    # Evaluate hue difference only on chromatic pixels (S > 20) where hue is meaningful
    chroma_mask = orig_hsv[:, :, 1] > 20.0
    dh_raw = np.abs(proc_hsv[:, :, 0] - orig_hsv[:, :, 0])
    dh_circ = np.minimum(dh_raw, 180.0 - dh_raw) * 2.0  # Convert OpenCV [0,180) to [0,360) deg
    mean_hue_shift = float(np.mean(dh_circ[chroma_mask])) if np.any(chroma_mask) else 0.0

    # BGR channel mean deltas
    b_o, g_o, r_o = [float(np.mean(orig_bgr[:, :, i])) for i in range(3)]
    b_p, g_p, r_p = [float(np.mean(proc_bgr[:, :, i])) for i in range(3)]

    return {
        "mean_hue_shift_deg": round(mean_hue_shift, 4),
        "mean_saturation_orig": round(float(np.mean(orig_hsv[:, :, 1])), 4),
        "mean_saturation_proc": round(float(np.mean(proc_hsv[:, :, 1])), 4),
        "channel_means_bgr": {
            "B": round(b_p, 4),
            "G": round(g_p, 4),
            "R": round(r_p, 4),
        },
        "channel_mean_delta_bgr": {
            "B": round(b_p - b_o, 4),
            "G": round(g_p - g_o, 4),
            "R": round(r_p - r_o, 4),
        },
    }


def equalize_yuv_luminance(img_bgr: np.ndarray) -> np.ndarray:
    """Equalize only the Y luminance channel in YUV color space."""
    yuv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YUV)
    yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)


def equalize_hsv_value(img_bgr: np.ndarray) -> np.ndarray:
    """Equalize only the V value channel in HSV color space."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hsv[:, :, 2] = cv2.equalizeHist(hsv[:, :, 2])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def equalize_bgr_naive(img_bgr: np.ndarray) -> np.ndarray:
    """Equalize B, G, R channels independently (demonstrates color shift artifacts)."""
    channels = cv2.split(img_bgr)
    eq_channels = [cv2.equalizeHist(ch) for ch in channels]
    return cv2.merge(eq_channels)


def stretch_minmax(gray: np.ndarray) -> np.ndarray:
    """Linear min-max contrast stretching: ((I - I_min) / (I_max - I_min)) * 255."""
    # Cast uint8 to float32 before subtraction to prevent NumPy 2.x unsigned underflow
    arr = gray.astype(np.float32)
    i_min = float(np.min(arr))
    i_max = float(np.max(arr))
    if i_max <= i_min:
        return gray.copy()
    scaled = ((arr - i_min) / (i_max - i_min)) * 255.0
    return np.clip(np.round(scaled), 0.0, 255.0).astype(np.uint8)


def stretch_percentile(gray: np.ndarray, low_pct: float = 2.0, high_pct: float = 98.0) -> np.ndarray:
    """Linear percentile contrast stretching between [low_pct, high_pct]."""
    arr = gray.astype(np.float32)
    p_low, p_high = np.percentile(arr, [low_pct, high_pct])
    if p_high <= p_low:
        return gray.copy()
    scaled = ((arr - float(p_low)) / (float(p_high) - float(p_low))) * 255.0
    return np.clip(np.round(scaled), 0.0, 255.0).astype(np.uint8)


def apply_clahe_gray(
    gray: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE on a grayscale image."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def apply_clahe_yuv(
    img_bgr: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE on the Y luminance channel of a BGR image converted to YUV."""
    yuv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YUV)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    yuv[:, :, 0] = clahe.apply(yuv[:, :, 0])
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)


def time_callable(fn: Any, runs: int = 20) -> float:
    """Return average execution time (ms) over `runs` calls after 2 warmup calls."""
    fn()
    fn()
    t0 = time.perf_counter()
    for _ in range(runs):
        fn()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return round(elapsed_ms / float(runs), 4)


def plot_hist_and_cdf(
    ax: plt.Axes,
    gray: np.ndarray,
    title: str,
    bar_color: str = "#2b5c8f",
    cdf_color: str = "#d62728",
) -> None:
    """Plot a 256-bin histogram (left y-axis) and cumulative CDF (right y-axis)."""
    hist, cdf = compute_hist_and_cdf(gray)
    bins = np.arange(256)

    ax.bar(bins, hist, width=1.0, color=bar_color, alpha=0.78, edgecolor="none", label="Histogram")
    ax.set_xlim(0, 255)
    ax.set_ylim(0, max(float(np.max(hist)) * 1.15, 1.0))
    ax.set_xlabel("Pixel Intensity (0-255)")
    ax.set_ylabel("Pixel Count", color=bar_color)
    ax.tick_params(axis="y", labelcolor=bar_color)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_title(title, pad=6)

    ax_cdf = ax.twinx()
    ax_cdf.plot(bins, cdf, color=cdf_color, linewidth=1.8, label="Normalized CDF")
    ax_cdf.set_ylim(0.0, 1.05)
    ax_cdf.set_ylabel("Cumulative CDF", color=cdf_color)
    ax_cdf.tick_params(axis="y", labelcolor=cdf_color)

    # Place legend in upper-left where the cumulative CDF starts near 0
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_cdf.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.5, framealpha=0.88)


def save_fig1_grayscale_he_and_histograms(
    orig_gray: np.ndarray,
    he_gray: np.ndarray,
    m_orig: dict[str, Any],
    m_he: dict[str, Any],
    out_path: Path,
) -> None:
    """Figure 1: Grayscale Original vs. Global HE with Histograms and CDFs."""
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.2))
    fig.suptitle(
        "CSST106 Lab 03 — Part 1: Grayscale Histogram Equalization & Intensity Redistribution",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )

    axes[0, 0].imshow(orig_gray, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title(
        f"Original Low-Contrast Grayscale ({m_orig['dimensions']['height']}x{m_orig['dimensions']['width']})\n"
        f"Range=[{m_orig['min']}, {m_orig['max']}] | Mean={m_orig['mean']:.1f} | "
        f"Std={m_orig['std']:.2f} | Entropy={m_orig['shannon_entropy']:.2f} bits",
        pad=7,
    )
    axes[0, 0].set_xlabel("X (px)")
    axes[0, 0].set_ylabel("Y (px)")
    roi_rect = patches.Rectangle(
        (FLAT_NOISE_ROI["x1"], FLAT_NOISE_ROI["y1"]),
        FLAT_NOISE_ROI["x2"] - FLAT_NOISE_ROI["x1"],
        FLAT_NOISE_ROI["y2"] - FLAT_NOISE_ROI["y1"],
        linewidth=1.5,
        edgecolor="#00d4ff",
        facecolor="none",
        linestyle="--",
    )
    axes[0, 0].add_patch(roi_rect)
    axes[0, 0].text(
        FLAT_NOISE_ROI["x1"] + 6,
        FLAT_NOISE_ROI["y2"] - 10,
        f"Flat Noise ROI (std={m_orig['flat_region_noise_std']:.2f})",
        color="#00d4ff",
        fontsize=7.8,
        fontweight="bold",
        bbox={"facecolor": "#111111", "alpha": 0.65, "pad": 2, "edgecolor": "none"},
    )

    axes[0, 1].imshow(he_gray, cmap="gray", vmin=0, vmax=255)
    axes[0, 1].set_title(
        f"Global Histogram Equalization (cv2.equalizeHist)\n"
        f"Range=[{m_he['min']}, {m_he['max']}] | Mean={m_he['mean']:.1f} | "
        f"Std={m_he['std']:.2f} | Entropy={m_he['shannon_entropy']:.2f} bits | "
        f"ROI Noise Std={m_he['flat_region_noise_std']:.2f}",
        pad=7,
    )
    axes[0, 1].set_xlabel("X (px)")
    axes[0, 1].set_ylabel("Y (px)")

    plot_hist_and_cdf(
        axes[1, 0],
        orig_gray,
        f"Original Histogram & CDF (Michelson C={m_orig['michelson_contrast']:.3f}, DR={m_orig['dynamic_range']})",
        bar_color="#4c72b0",
    )
    plot_hist_and_cdf(
        axes[1, 1],
        he_gray,
        f"Equalized Histogram & CDF (Michelson C={m_he['michelson_contrast']:.3f}, DR={m_he['dynamic_range']})",
        bar_color="#2a8c6b",
    )

    fig.tight_layout(rect=[0, 0, 1, 0.94], h_pad=2.2, w_pad=2.0)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_fig2_color_he_yuv_hsv(
    orig_bgr: np.ndarray,
    naive_bgr: np.ndarray,
    yuv_bgr: np.ndarray,
    hsv_bgr: np.ndarray,
    color_metrics: dict[str, Any],
    color_preservation: dict[str, Any],
    out_path: Path,
) -> None:
    """Figure 2: Color Equalization — Original vs. Naive BGR vs. YUV-Y vs. HSV-V."""
    fig, axes = plt.subplots(2, 4, figsize=(16.8, 8.6))
    fig.suptitle(
        "CSST106 Lab 03 — Part 1: Color Histogram Equalization (Naive BGR vs. YUV Y-Channel vs. HSV V-Channel)",
        fontsize=13.0,
        fontweight="bold",
        y=0.98,
    )

    panels = [
        (
            "Original Hazy Color Scene",
            orig_bgr,
            color_metrics["original"],
            None,
        ),
        (
            "Naive Per-Channel BGR HE",
            naive_bgr,
            color_metrics["bgr_naive_he"],
            color_preservation["bgr_naive_he"],
        ),
        (
            "YUV Y-Channel Equalization",
            yuv_bgr,
            color_metrics["yuv_y_he"],
            color_preservation["yuv_y_he"],
        ),
        (
            "HSV V-Channel Equalization",
            hsv_bgr,
            color_metrics["hsv_v_he"],
            color_preservation["hsv_v_he"],
        ),
    ]

    for col, (title, bgr, met, pres) in enumerate(panels):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ax_img = axes[0, col]
        ax_img.imshow(rgb)
        if pres is None:
            subtitle = (
                f"Y Range=[{met['min']}, {met['max']}] | C={met['michelson_contrast']:.3f}\n"
                f"H={met['shannon_entropy']:.2f} bits | Reference Hue"
            )
        else:
            subtitle = (
                f"Y Range=[{met['min']}, {met['max']}] | C={met['michelson_contrast']:.3f}\n"
                f"H={met['shannon_entropy']:.2f} bits | Hue Shift={pres['mean_hue_shift_deg']:.2f} deg"
            )
        ax_img.set_title(f"{title}\n{subtitle}", fontsize=9.3, pad=6)
        ax_img.set_xticks([])
        ax_img.set_yticks([])

        # Bottom row: overlaid R, G, B channel histograms + Y luminance curve
        ax_h = axes[1, col]
        bins = np.arange(256)
        for ch_idx, (cname, ccol) in enumerate([("Blue", "#1f77b4"), ("Green", "#2ca02c"), ("Red", "#d62728")]):
            h_ch = cv2.calcHist([bgr], [ch_idx], None, [256], [0, 256]).ravel()
            ax_h.plot(bins, h_ch, color=ccol, linewidth=1.25, alpha=0.85, label=cname)
        y_lum = extract_luminance(bgr)
        h_y = cv2.calcHist([y_lum], [0], None, [256], [0, 256]).ravel()
        ax_h.fill_between(bins, h_y, color="#444444", alpha=0.18, label="Y Lum")
        ax_h.set_xlim(0, 255)
        ax_h.set_xlabel("Intensity (0-255)")
        if col == 0:
            ax_h.set_ylabel("Pixel Count")
        ax_h.set_title(f"RGB & Luminance Histograms\n(Std Y={met['std']:.1f})", fontsize=9.0, pad=5)
        ax_h.grid(axis="y", linestyle="--", alpha=0.3)
        ax_h.legend(loc="upper right", fontsize=7.2, framealpha=0.85)

    fig.tight_layout(rect=[0, 0, 1, 0.93], h_pad=2.0, w_pad=1.3)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_fig3_contrast_comparison_and_histograms(
    variants: list[tuple[str, np.ndarray, dict[str, Any], str]],
    out_path: Path,
) -> None:
    """Figure 3: Part 2 Contrast Methods & Histograms (6 variants in 3x4 grid)."""
    fig, axes = plt.subplots(3, 4, figsize=(16.6, 11.4), gridspec_kw={"width_ratios": [1.15, 1.0, 1.15, 1.0]})
    fig.suptitle(
        "CSST106 Lab 03 — Part 2: Linear Contrast Stretching vs. Global HE vs. CLAHE (2.0, 8x8)",
        fontsize=13.2,
        fontweight="bold",
        y=0.985,
    )

    for idx, (label, img, met, bar_col) in enumerate(variants):
        row = idx // 2
        col_pair = (idx % 2) * 2
        ax_img = axes[row, col_pair]
        ax_hist = axes[row, col_pair + 1]

        ax_img.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax_img.set_title(
            f"{label}\n[{met['min']}, {met['max']}] | Std={met['std']:.1f} | "
            f"Noise={met['flat_region_noise_std']:.2f}",
            fontsize=9.2,
            pad=5,
        )
        ax_img.set_xticks([])
        ax_img.set_yticks([])

        plot_hist_and_cdf(
            ax_hist,
            img,
            f"Histogram & CDF (H={met['shannon_entropy']:.2f} bits, C={met['michelson_contrast']:.3f})",
            bar_color=bar_col,
        )

    fig.tight_layout(rect=[0, 0, 1, 0.95], h_pad=2.0, w_pad=1.6)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_fig4_uneven_illumination_and_noise_zoom(
    uneven_orig: np.ndarray,
    uneven_he: np.ndarray,
    uneven_clahe: np.ndarray,
    uneven_metrics: dict[str, Any],
    low_gray_variants: dict[str, tuple[np.ndarray, dict[str, Any]]],
    out_path: Path,
) -> None:
    """Figure 4: Uneven Illumination Local Detail Recovery & Flat-Region Noise Zoom."""
    fig, axes = plt.subplots(3, 4, figsize=(16.8, 11.6))
    fig.suptitle(
        "CSST106 Lab 03 — Local Detail Recovery Under Uneven Lighting & Flat-Region Noise Amplification",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )

    # Row 0: Full uneven lighting images (Orig, HE, CLAHE) + Local ROI std/entropy comparison bar chart
    row0_imgs = [
        ("Uneven Lighting Original", uneven_orig, uneven_metrics["original"], True),
        ("Global HE (cv2.equalizeHist)", uneven_he, uneven_metrics["global_he"], False),
        ("CLAHE (clip=2.0, grid=8x8)", uneven_clahe, uneven_metrics["clahe_2_8x8"], False),
    ]
    for col, (title, img, met, draw_rois) in enumerate(row0_imgs):
        ax = axes[0, col]
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(
            f"{title}\nRange=[{met['min']}, {met['max']}] | H={met['shannon_entropy']:.2f} bits",
            fontsize=9.2,
            pad=5,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        if draw_rois:
            for roi, edge_col, lbl in [
                (SHADOW_ROI, "#00e5ff", "Shadow ROI"),
                (HIGHLIGHT_ROI, "#ff9100", "Highlight ROI"),
            ]:
                rect = patches.Rectangle(
                    (roi["x1"], roi["y1"]),
                    roi["x2"] - roi["x1"],
                    roi["y2"] - roi["y1"],
                    linewidth=1.6,
                    edgecolor=edge_col,
                    facecolor="none",
                    linestyle="--",
                )
                ax.add_patch(rect)
                ax.text(
                    roi["x1"] + 6,
                    roi["y1"] + 24,
                    lbl,
                    color=edge_col,
                    fontsize=7.6,
                    fontweight="bold",
                    bbox={"facecolor": "#111111", "alpha": 0.7, "pad": 1.5, "edgecolor": "none"},
                )

    # Row 0 Col 3: Grouped bar chart of Local ROI std & Shannon entropy
    ax_bar = axes[0, 3]
    categories = ["Shadow\nStd", "Highlight\nStd", "Shadow\nEntropy*4", "Highlight\nEntropy*4"]
    x_pos = np.arange(len(categories))
    bw = 0.25
    vals_orig = [
        uneven_metrics["shadow_roi"]["original"]["std"],
        uneven_metrics["highlight_roi"]["original"]["std"],
        uneven_metrics["shadow_roi"]["original"]["shannon_entropy"] * 4.0,
        uneven_metrics["highlight_roi"]["original"]["shannon_entropy"] * 4.0,
    ]
    vals_he = [
        uneven_metrics["shadow_roi"]["global_he"]["std"],
        uneven_metrics["highlight_roi"]["global_he"]["std"],
        uneven_metrics["shadow_roi"]["global_he"]["shannon_entropy"] * 4.0,
        uneven_metrics["highlight_roi"]["global_he"]["shannon_entropy"] * 4.0,
    ]
    vals_cl = [
        uneven_metrics["shadow_roi"]["clahe_2_8x8"]["std"],
        uneven_metrics["highlight_roi"]["clahe_2_8x8"]["std"],
        uneven_metrics["shadow_roi"]["clahe_2_8x8"]["shannon_entropy"] * 4.0,
        uneven_metrics["highlight_roi"]["clahe_2_8x8"]["shannon_entropy"] * 4.0,
    ]
    ax_bar.bar(x_pos - bw, vals_orig, bw, label="Original", color="#7f8c8d")
    ax_bar.bar(x_pos, vals_he, bw, label="Global HE", color="#e67e22")
    ax_bar.bar(x_pos + bw, vals_cl, bw, label="CLAHE", color="#16a085")
    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(categories, fontsize=7.8)
    ax_bar.set_ylabel("Local Metric Value")
    ax_bar.set_title("Local ROI Contrast & Entropy\n(CLAHE lifts both zones evenly)", fontsize=9.0, pad=5)
    ax_bar.grid(axis="y", linestyle="--", alpha=0.35)
    ax_bar.legend(fontsize=7.4, loc="upper right")

    # Row 1: Zoomed Shadow ROI (Global HE vs CLAHE) and Zoomed Highlight ROI (Global HE vs CLAHE)
    def crop(arr: np.ndarray, roi: dict[str, int]) -> np.ndarray:
        return arr[roi["y1"] : roi["y2"], roi["x1"] : roi["x2"]]

    row1_panels = [
        (
            "Shadow ROI — Global HE",
            crop(uneven_he, SHADOW_ROI),
            uneven_metrics["shadow_roi"]["global_he"],
        ),
        (
            "Shadow ROI — CLAHE (2.0, 8x8)",
            crop(uneven_clahe, SHADOW_ROI),
            uneven_metrics["shadow_roi"]["clahe_2_8x8"],
        ),
        (
            "Highlight ROI — Global HE",
            crop(uneven_he, HIGHLIGHT_ROI),
            uneven_metrics["highlight_roi"]["global_he"],
        ),
        (
            "Highlight ROI — CLAHE (2.0, 8x8)",
            crop(uneven_clahe, HIGHLIGHT_ROI),
            uneven_metrics["highlight_roi"]["clahe_2_8x8"],
        ),
    ]
    for col, (title, patch, rmet) in enumerate(row1_panels):
        ax = axes[1, col]
        ax.imshow(patch, cmap="gray", vmin=0, vmax=255)
        ax.set_title(
            f"{title}\nLocal Std={rmet['std']:.2f} | H={rmet['shannon_entropy']:.2f} bits | C={rmet['michelson_contrast']:.3f}",
            fontsize=8.8,
            pad=5,
        )
        ax.set_xticks([])
        ax.set_yticks([])

    # Row 2: Flat-Region Noise Zoom on low_contrast_gray.png (Orig, Min-Max, Global HE, CLAHE)
    noise_keys = [
        ("original", "Flat Noise ROI — Original"),
        ("minmax", "Flat Noise ROI — Min-Max Stretch"),
        ("global_he", "Flat Noise ROI — Global HE"),
        ("clahe", "Flat Noise ROI — CLAHE (2.0, 8x8)"),
    ]
    for col, (key, title) in enumerate(noise_keys):
        img_full, met_full = low_gray_variants[key]
        noise_patch = crop(img_full, FLAT_NOISE_ROI)
        ax = axes[2, col]
        ax.imshow(noise_patch, cmap="gray", vmin=0, vmax=255)
        ax.set_title(
            f"{title}\nNoise Std={met_full['flat_region_noise_std']:.2f} | Mean={float(np.mean(noise_patch)):.1f}",
            fontsize=8.9,
            pad=5,
        )
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout(rect=[0, 0, 1, 0.95], h_pad=2.0, w_pad=1.2)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_fig5_clahe_parameter_sweep(
    uneven_gray: np.ndarray,
    sweep_results: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Figure 5: 3x4 CLAHE Parameter Sweep (tileGridSize x clipLimit) on uneven_lighting_gray."""
    tile_sizes = [(4, 4), (8, 8), (16, 16)]
    clip_limits = [1.0, 2.0, 4.0, 8.0]

    lookup = {
        (item["clip_limit"], tuple(item["tile_grid_size"])): item
        for item in sweep_results
    }

    fig, axes = plt.subplots(len(tile_sizes), len(clip_limits), figsize=(16.5, 10.6))
    fig.suptitle(
        "CSST106 Lab 03 — Part 2: CLAHE Parameter Sweep (clipLimit x tileGridSize) on Uneven Lighting",
        fontsize=13.2,
        fontweight="bold",
        y=0.985,
    )

    for r_idx, tsize in enumerate(tile_sizes):
        for c_idx, clim in enumerate(clip_limits):
            ax = axes[r_idx, c_idx]
            out_img = apply_clahe_gray(uneven_gray, clip_limit=clim, tile_grid_size=tsize)
            item = lookup[(clim, tsize)]
            is_default = clim == 2.0 and tsize == (8, 8)
            tag = " [Default]" if is_default else ""
            ax.imshow(out_img, cmap="gray", vmin=0, vmax=255)
            ax.set_title(
                f"clipLimit={clim:.1f}, grid={tsize[0]}x{tsize[1]}{tag}\n"
                f"H={item['shannon_entropy']:.2f} bits | Std={item['std']:.1f} | {item['runtime_ms']:.2f} ms",
                fontsize=8.6,
                color="#0b6e4f" if is_default else "black",
                pad=5,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if is_default:
                for spine in ax.spines.values():
                    spine.set_edgecolor("#0b6e4f")
                    spine.set_linewidth(2.4)

    fig.tight_layout(rect=[0, 0, 1, 0.945], h_pad=1.8, w_pad=1.1)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_lab(assets_dir: Path, outputs_dir: Path, show: bool = False) -> dict[str, Any]:
    """Execute the full Lab 03 pipeline, generate PNGs/figures, and export metrics."""
    configure_matplotlib()
    outputs_dir.mkdir(parents=True, exist_ok=True)

    p_low_gray = assets_dir / "low_contrast_gray.png"
    p_low_color = assets_dir / "low_contrast_color.png"
    p_uneven_gray = assets_dir / "uneven_lighting_gray.png"

    for p in (p_low_gray, p_low_color, p_uneven_gray):
        if not p.exists():
            raise FileNotFoundError(f"Required sample image not found: {p}")

    low_gray = cv2.imread(str(p_low_gray), cv2.IMREAD_GRAYSCALE)
    low_color = cv2.imread(str(p_low_color), cv2.IMREAD_COLOR)
    uneven_gray = cv2.imread(str(p_uneven_gray), cv2.IMREAD_GRAYSCALE)

    if low_gray is None or low_color is None or uneven_gray is None:
        raise RuntimeError("Failed to decode one or more input PNG images via cv2.imread.")

    print("=" * 78)
    print("CSST106 LAB EXERCISE 3: HISTOGRAM EQUALIZATION AND CONTRAST ADJUSTMENT")
    print("=" * 78)
    print(f"Environment: Python {sys.version.split()[0]} | OpenCV {cv2.__version__} | "
          f"NumPy {np.__version__} | Matplotlib {matplotlib.__version__}")

    # ------------------------------------------------------------------
    # Part 1: Histogram Equalization (Grayscale & Color Spaces)
    # ------------------------------------------------------------------
    low_gray_he = cv2.equalizeHist(low_gray)
    color_to_gray = cv2.cvtColor(low_color, cv2.COLOR_BGR2GRAY)
    color_to_gray_he = cv2.equalizeHist(color_to_gray)

    color_he_yuv = equalize_yuv_luminance(low_color)
    color_he_hsv = equalize_hsv_value(low_color)
    color_he_bgr_naive = equalize_bgr_naive(low_color)

    # ------------------------------------------------------------------
    # Part 2: Contrast Adjustment (Linear Stretching & CLAHE)
    # ------------------------------------------------------------------
    low_gray_minmax = stretch_minmax(low_gray)
    low_gray_pct = stretch_percentile(low_gray, 2.0, 98.0)
    cs_alpha, cs_beta = 2.4, -148.0
    low_gray_scaleabs = cv2.convertScaleAbs(low_gray, alpha=cs_alpha, beta=cs_beta)
    low_gray_clahe = apply_clahe_gray(low_gray, clip_limit=2.0, tile_grid_size=(8, 8))

    color_clahe_yuv = apply_clahe_yuv(low_color, clip_limit=2.0, tile_grid_size=(8, 8))

    uneven_he = cv2.equalizeHist(uneven_gray)
    uneven_clahe = apply_clahe_gray(uneven_gray, clip_limit=2.0, tile_grid_size=(8, 8))

    # Compute structured metrics
    low_gray_metrics = {
        "original": compute_image_metrics(low_gray, FLAT_NOISE_ROI),
        "global_he": compute_image_metrics(low_gray_he, FLAT_NOISE_ROI),
        "linear_minmax": compute_image_metrics(low_gray_minmax, FLAT_NOISE_ROI),
        "linear_percentile_2_98": compute_image_metrics(low_gray_pct, FLAT_NOISE_ROI),
        "linear_convertScaleAbs": compute_image_metrics(low_gray_scaleabs, FLAT_NOISE_ROI),
        "clahe_2_8x8": compute_image_metrics(low_gray_clahe, FLAT_NOISE_ROI),
    }

    color_metrics = {
        "original": compute_image_metrics(low_color),
        "converted_gray": compute_image_metrics(color_to_gray),
        "converted_gray_he": compute_image_metrics(color_to_gray_he),
        "yuv_y_he": compute_image_metrics(color_he_yuv),
        "hsv_v_he": compute_image_metrics(color_he_hsv),
        "bgr_naive_he": compute_image_metrics(color_he_bgr_naive),
        "yuv_y_clahe_2_8x8": compute_image_metrics(color_clahe_yuv),
    }

    color_preservation = {
        "yuv_y_he": compute_color_preservation_metrics(low_color, color_he_yuv),
        "hsv_v_he": compute_color_preservation_metrics(low_color, color_he_hsv),
        "bgr_naive_he": compute_color_preservation_metrics(low_color, color_he_bgr_naive),
        "yuv_y_clahe_2_8x8": compute_color_preservation_metrics(low_color, color_clahe_yuv),
    }

    uneven_metrics = {
        "original": compute_image_metrics(uneven_gray),
        "global_he": compute_image_metrics(uneven_he),
        "clahe_2_8x8": compute_image_metrics(uneven_clahe),
        "shadow_roi": {
            "original": compute_roi_metrics(uneven_gray, SHADOW_ROI),
            "global_he": compute_roi_metrics(uneven_he, SHADOW_ROI),
            "clahe_2_8x8": compute_roi_metrics(uneven_clahe, SHADOW_ROI),
        },
        "highlight_roi": {
            "original": compute_roi_metrics(uneven_gray, HIGHLIGHT_ROI),
            "global_he": compute_roi_metrics(uneven_he, HIGHLIGHT_ROI),
            "clahe_2_8x8": compute_roi_metrics(uneven_clahe, HIGHLIGHT_ROI),
        },
    }

    # CLAHE parameter sweep across clipLimit and tileGridSize on uneven_lighting_gray
    sweep_results: list[dict[str, Any]] = []
    for tsize in [(4, 4), (8, 8), (16, 16)]:
        for clim in [1.0, 2.0, 4.0, 8.0]:
            out_s = apply_clahe_gray(uneven_gray, clip_limit=clim, tile_grid_size=tsize)
            rt_ms = time_callable(lambda c=clim, t=tsize: apply_clahe_gray(uneven_gray, c, t), runs=20)
            met = compute_image_metrics(out_s)
            sh_roi = compute_roi_metrics(out_s, SHADOW_ROI)
            hi_roi = compute_roi_metrics(out_s, HIGHLIGHT_ROI)
            sweep_results.append(
                {
                    "clip_limit": clim,
                    "tile_grid_size": list(tsize),
                    "min": met["min"],
                    "max": met["max"],
                    "mean": met["mean"],
                    "std": met["std"],
                    "median": met["median"],
                    "dynamic_range": met["dynamic_range"],
                    "michelson_contrast": met["michelson_contrast"],
                    "shannon_entropy": met["shannon_entropy"],
                    "shadow_roi_std": sh_roi["std"],
                    "highlight_roi_std": hi_roi["std"],
                    "runtime_ms": rt_ms,
                }
            )

    # Benchmark core operations (20 runs after warmup)
    timings_ms = {
        "runs": 20,
        "cvtColor_BGR2GRAY_ms": time_callable(lambda: cv2.cvtColor(low_color, cv2.COLOR_BGR2GRAY)),
        "calcHist_gray_ms": time_callable(lambda: cv2.calcHist([low_gray], [0], None, [256], [0, 256])),
        "equalizeHist_gray_ms": time_callable(lambda: cv2.equalizeHist(low_gray)),
        "equalizeHist_yuv_ms": time_callable(lambda: equalize_yuv_luminance(low_color)),
        "equalizeHist_hsv_ms": time_callable(lambda: equalize_hsv_value(low_color)),
        "equalizeHist_bgr_naive_ms": time_callable(lambda: equalize_bgr_naive(low_color)),
        "linear_minmax_ms": time_callable(lambda: stretch_minmax(low_gray)),
        "linear_percentile_2_98_ms": time_callable(lambda: stretch_percentile(low_gray, 2.0, 98.0)),
        "convertScaleAbs_ms": time_callable(lambda: cv2.convertScaleAbs(low_gray, alpha=cs_alpha, beta=cs_beta)),
        "clahe_gray_2_8x8_ms": time_callable(lambda: apply_clahe_gray(low_gray, 2.0, (8, 8))),
        "clahe_yuv_2_8x8_ms": time_callable(lambda: apply_clahe_yuv(low_color, 2.0, (8, 8))),
    }

    # Print formatted console summary
    print("\n1. Input Image Inventory:")
    for name, path, arr in [
        ("low_contrast_gray.png", p_low_gray, low_gray),
        ("low_contrast_color.png", p_low_color, low_color),
        ("uneven_lighting_gray.png", p_uneven_gray, uneven_gray),
    ]:
        print(
            f"   {name:<26s}: shape={str(arr.shape):<14s} dtype={arr.dtype} "
            f"size={path.stat().st_size:,} B"
        )

    print("\n2. Grayscale Intensity & Contrast Metrics (low_contrast_gray.png):")
    print(
        f"   {'Method':<26s} | {'Min-Max':<9s} | {'Mean':>6s} | {'Std':>6s} | {'Med':>5s} | "
        f"{'DR':>3s} | {'Michelson':>9s} | {'Entropy':>7s} | {'NoiseStd':>8s}"
    )
    print("   " + "-" * 98)
    for key, label in [
        ("original", "Original"),
        ("global_he", "Global HE (equalizeHist)"),
        ("linear_minmax", "Linear Min-Max Stretch"),
        ("linear_percentile_2_98", "Percentile Stretch (2-98%)"),
        ("linear_convertScaleAbs", f"convertScaleAbs ({cs_alpha},{cs_beta:.0f})"),
        ("clahe_2_8x8", "CLAHE (2.0, 8x8)"),
    ]:
        m = low_gray_metrics[key]
        rng_str = f"[{m['min']:>3d},{m['max']:>3d}]"
        print(
            f"   {label:<26s} | {rng_str:<9s} | {m['mean']:>6.2f} | {m['std']:>6.2f} | "
            f"{m['median']:>5.1f} | {m['dynamic_range']:>3d} | {m['michelson_contrast']:>9.4f} | "
            f"{m['shannon_entropy']:>7.4f} | {m['flat_region_noise_std']:>8.4f}"
        )

    print("\n3. Color Space Equalization & Hue Preservation (low_contrast_color.png):")
    print(
        f"   {'Method':<26s} | {'Y Range':<9s} | {'Y Mean':>6s} | {'Y Std':>6s} | "
        f"{'Michelson':>9s} | {'Entropy':>7s} | {'HueShift(deg)':>13s}"
    )
    print("   " + "-" * 92)
    for key, label in [
        ("original", "Original Color"),
        ("bgr_naive_he", "Naive Per-Channel BGR HE"),
        ("yuv_y_he", "YUV Y-Channel HE"),
        ("hsv_v_he", "HSV V-Channel HE"),
        ("yuv_y_clahe_2_8x8", "YUV Y-Channel CLAHE"),
    ]:
        m = color_metrics[key]
        hue_shift = 0.0 if key == "original" else color_preservation[key]["mean_hue_shift_deg"]
        rng_str = f"[{m['min']:>3d},{m['max']:>3d}]"
        print(
            f"   {label:<26s} | {rng_str:<9s} | {m['mean']:>6.2f} | {m['std']:>6.2f} | "
            f"{m['michelson_contrast']:>9.4f} | {m['shannon_entropy']:>7.4f} | {hue_shift:>13.4f}"
        )

    print("\n4. Uneven Illumination Local ROI Recovery (uneven_lighting_gray.png):")
    for zone_key, zone_label in [("shadow_roi", "Shadow ROI"), ("highlight_roi", "Highlight ROI")]:
        print(f"   {zone_label}:")
        for mkey, mlabel in [
            ("original", "Original"),
            ("global_he", "Global HE"),
            ("clahe_2_8x8", "CLAHE (2.0, 8x8)"),
        ]:
            rm = uneven_metrics[zone_key][mkey]
            print(
                f"     {mlabel:<18s}: [{rm['min']:>3d},{rm['max']:>3d}] | Mean={rm['mean']:>6.2f} | "
                f"Std={rm['std']:>5.2f} | Michelson={rm['michelson_contrast']:.4f} | "
                f"Entropy={rm['shannon_entropy']:.4f} bits"
            )

    print("\n5. CLAHE Parameter Sweep (uneven_lighting_gray.png):")
    print(
        f"   {'Clip':>5s} | {'Grid':<7s} | {'Std':>6s} | {'Michelson':>9s} | "
        f"{'Entropy':>7s} | {'ShadowStd':>9s} | {'HighStd':>8s} | {'Time(ms)':>8s}"
    )
    print("   " + "-" * 76)
    for item in sweep_results:
        g_str = f"{item['tile_grid_size'][0]}x{item['tile_grid_size'][1]}"
        print(
            f"   {item['clip_limit']:>5.1f} | {g_str:<7s} | {item['std']:>6.2f} | "
            f"{item['michelson_contrast']:>9.4f} | {item['shannon_entropy']:>7.4f} | "
            f"{item['shadow_roi_std']:>9.2f} | {item['highlight_roi_std']:>8.2f} | {item['runtime_ms']:>8.4f}"
        )

    print(f"\n6. Average Execution Times ({timings_ms['runs']} runs):")
    for k, v in timings_ms.items():
        if k == "runs":
            continue
        print(f"   {k:<28s}: {v:>8.4f} ms")

    # Save raw PNGs (01_..11_ core + 12_..14_ uneven lighting)
    raw_images: dict[str, np.ndarray] = {
        "01_low_contrast_gray_original.png": low_gray,
        "02_low_contrast_gray_he.png": low_gray_he,
        "03_low_contrast_gray_minmax.png": low_gray_minmax,
        "04_low_contrast_gray_percentile_2_98.png": low_gray_pct,
        "05_low_contrast_gray_convertScaleAbs.png": low_gray_scaleabs,
        "06_low_contrast_gray_clahe_2_8x8.png": low_gray_clahe,
        "07_low_contrast_color_original.png": low_color,
        "08_low_contrast_color_he_yuv.png": color_he_yuv,
        "09_low_contrast_color_he_hsv.png": color_he_hsv,
        "10_low_contrast_color_he_bgr_naive.png": color_he_bgr_naive,
        "11_low_contrast_color_clahe_yuv.png": color_clahe_yuv,
        "12_uneven_lighting_gray_original.png": uneven_gray,
        "13_uneven_lighting_gray_he.png": uneven_he,
        "14_uneven_lighting_gray_clahe_2_8x8.png": uneven_clahe,
    }
    for fname, arr in raw_images.items():
        cv2.imwrite(str(outputs_dir / fname), arr)

    # Save 5 publication-grade 200-DPI Matplotlib figures
    fig_paths = {
        "fig1": outputs_dir / "fig1_grayscale_he_and_histograms.png",
        "fig2": outputs_dir / "fig2_color_he_yuv_hsv.png",
        "fig3": outputs_dir / "fig3_contrast_comparison_and_histograms.png",
        "fig4": outputs_dir / "fig4_uneven_illumination_and_noise_zoom.png",
        "fig5": outputs_dir / "fig5_clahe_parameter_sweep.png",
    }

    save_fig1_grayscale_he_and_histograms(
        low_gray,
        low_gray_he,
        low_gray_metrics["original"],
        low_gray_metrics["global_he"],
        fig_paths["fig1"],
    )
    save_fig2_color_he_yuv_hsv(
        low_color,
        color_he_bgr_naive,
        color_he_yuv,
        color_he_hsv,
        color_metrics,
        color_preservation,
        fig_paths["fig2"],
    )
    save_fig3_contrast_comparison_and_histograms(
        [
            ("1. Original (Narrow Band)", low_gray, low_gray_metrics["original"], "#4c72b0"),
            ("2. Min-Max Linear Stretch", low_gray_minmax, low_gray_metrics["linear_minmax"], "#dd8452"),
            ("3. 2nd-98th Percentile Stretch", low_gray_pct, low_gray_metrics["linear_percentile_2_98"], "#c44e52"),
            (
                f"4. cv2.convertScaleAbs ({cs_alpha}, {cs_beta:.0f})",
                low_gray_scaleabs,
                low_gray_metrics["linear_convertScaleAbs"],
                "#8172b3",
            ),
            ("5. Global HE (equalizeHist)", low_gray_he, low_gray_metrics["global_he"], "#2a8c6b"),
            ("6. CLAHE (clip=2.0, grid=8x8)", low_gray_clahe, low_gray_metrics["clahe_2_8x8"], "#0b6e4f"),
        ],
        fig_paths["fig3"],
    )
    save_fig4_uneven_illumination_and_noise_zoom(
        uneven_gray,
        uneven_he,
        uneven_clahe,
        uneven_metrics,
        {
            "original": (low_gray, low_gray_metrics["original"]),
            "minmax": (low_gray_minmax, low_gray_metrics["linear_minmax"]),
            "global_he": (low_gray_he, low_gray_metrics["global_he"]),
            "clahe": (low_gray_clahe, low_gray_metrics["clahe_2_8x8"]),
        },
        fig_paths["fig4"],
    )
    save_fig5_clahe_parameter_sweep(uneven_gray, sweep_results, fig_paths["fig5"])

    results: dict[str, Any] = {
        "environment": {
            "python": sys.version.split()[0],
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "input_images": {
            "low_contrast_gray": {
                "path": str(p_low_gray),
                "file_size_bytes": int(p_low_gray.stat().st_size),
                "dimensions": low_gray_metrics["original"]["dimensions"],
                "dtype": low_gray_metrics["original"]["dtype"],
            },
            "low_contrast_color": {
                "path": str(p_low_color),
                "file_size_bytes": int(p_low_color.stat().st_size),
                "dimensions": color_metrics["original"]["dimensions"],
                "dtype": color_metrics["original"]["dtype"],
            },
            "uneven_lighting_gray": {
                "path": str(p_uneven_gray),
                "file_size_bytes": int(p_uneven_gray.stat().st_size),
                "dimensions": uneven_metrics["original"]["dimensions"],
                "dtype": uneven_metrics["original"]["dtype"],
            },
        },
        "rois": {
            "flat_noise_roi": FLAT_NOISE_ROI,
            "shadow_roi": SHADOW_ROI,
            "highlight_roi": HIGHLIGHT_ROI,
        },
        "convertScaleAbs_params": {"alpha": cs_alpha, "beta": cs_beta},
        "low_contrast_gray_metrics": low_gray_metrics,
        "low_contrast_color_metrics": color_metrics,
        "color_preservation_metrics": color_preservation,
        "uneven_lighting_metrics": uneven_metrics,
        "clahe_parameter_sweep": sweep_results,
        "timings_ms": timings_ms,
        "outputs": {
            "raw_images": [str(outputs_dir / name) for name in raw_images],
            "figures": {k: str(v) for k, v in fig_paths.items()},
            "results_json": str(outputs_dir / "results.json"),
            "console_output_txt": str(outputs_dir / "console_output.txt"),
        },
    }

    results_path = outputs_dir / "results.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\nSaved {len(raw_images)} raw PNGs and 5 figures (200 DPI) to: {outputs_dir}")
    print(f"Saved structured metrics JSON to: {results_path}")

    if show:
        cv2.imshow("Low Contrast Gray - Original", low_gray)
        cv2.imshow("Low Contrast Gray - Global HE", low_gray_he)
        cv2.imshow("Low Contrast Gray - CLAHE (2.0, 8x8)", low_gray_clahe)
        cv2.imshow("Low Contrast Color - YUV Y-HE", color_he_yuv)
        cv2.imshow("Uneven Lighting - CLAHE (2.0, 8x8)", uneven_clahe)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return results


def parse_args() -> argparse.Namespace:
    lab_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="CSST106 Lab 03: Histogram Equalization & Contrast Adjustment"
    )
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=lab_dir / "assets",
        help="Directory containing sample PNG images",
    )
    parser.add_argument(
        "--outputs",
        type=Path,
        default=lab_dir / "outputs",
        help="Directory for output PNGs, figures, results.json, and console_output.txt",
    )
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
        run_lab(args.assets_dir, args.outputs, show=args.show)
    finally:
        sys.stdout = old_stdout

    console_path = args.outputs / "console_output.txt"
    console_path.write_text(tee.getvalue(), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
