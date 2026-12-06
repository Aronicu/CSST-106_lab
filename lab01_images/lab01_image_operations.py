"""CSST106 Lab Exercise 1: Introduction to Computer Vision & Image Manipulation.

Implements Part 1 (Understanding Digital Images) and Part 2 (Basic Image Operations)
using OpenCV, NumPy, and Matplotlib, saving raw image outputs, 200-DPI annotated
figures, structured metrics (results.json), and full stdout (console_output.txt).
"""

from __future__ import annotations

import argparse
import io
import json
import sys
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


def bgr_to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR image to RGB for Matplotlib display."""
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def configure_matplotlib() -> None:
    """Apply clean, publication-grade Matplotlib styling."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Calibri"],
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 200,
        }
    )


def save_fig1_bgr_channels(img_bgr: np.ndarray, out_path: Path) -> None:
    """Save 2x2 figure showing Original RGB image and B, G, R channel intensities."""
    img_rgb = bgr_to_rgb(img_bgr)
    b_ch, g_ch, r_ch = cv2.split(img_bgr)
    h, w, c = img_bgr.shape

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8))
    fig.suptitle(
        "Part 1: Original Color Image & OpenCV BGR Channel Decomposition",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    ax0 = axes[0, 0]
    ax0.imshow(img_rgb)
    ax0.set_title(f"Original Image (BGR -> RGB)\nShape: ({h}, {w}, {c}) | {w}x{h} px", pad=8)
    ax0.set_xlabel("X (Width, px)")
    ax0.set_ylabel("Y (Height, px)")

    channels = [
        (axes[0, 1], b_ch, "Channel 0: Blue (B = img[:, :, 0])\nBright on Blue Ceramic Bowl & Cyan Cube"),
        (axes[1, 0], g_ch, "Channel 1: Green (G = img[:, :, 1])\nBright on Green Lime & Yellow Lemon"),
        (axes[1, 1], r_ch, "Channel 2: Red (R = img[:, :, 2])\nBright on Red Apple & Yellow Lemon"),
    ]
    for ax, ch_data, title in channels:
        im = ax.imshow(ch_data, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, pad=8)
        ax.set_xlabel("X (Width, px)")
        ax.set_ylabel("Y (Height, px)")
        cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
        cbar.set_label("Intensity (0-255)", fontsize=8.5)

    fig.tight_layout(rect=[0, 0, 1, 0.94], h_pad=2.2, w_pad=1.8)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_fig2_grayscale(img_bgr: np.ndarray, gray_img: np.ndarray, out_path: Path) -> None:
    """Save side-by-side comparison of 3-channel color image and 2D grayscale image."""
    img_rgb = bgr_to_rgb(img_bgr)
    h, w, c = img_bgr.shape
    gh, gw = gray_img.shape

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4))
    fig.suptitle(
        "Part 1: Color (3-Channel BGR) vs. Grayscale (Single-Channel Luminance)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    axes[0].imshow(img_rgb)
    axes[0].set_title(
        f"Color Image (RGB Display)\nShape: ({h}, {w}, {c}) | {img_bgr.nbytes:,} bytes",
        pad=8,
    )
    axes[0].set_xlabel("X (Width, px)")
    axes[0].set_ylabel("Y (Height, px)")

    im_g = axes[1].imshow(gray_img, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title(
        f"Grayscale Image (cv2.COLOR_BGR2GRAY)\nShape: ({gh}, {gw}) | {gray_img.nbytes:,} bytes",
        pad=8,
    )
    axes[1].set_xlabel("X (Width, px)")
    axes[1].set_ylabel("Y (Height, px)")
    cbar = fig.colorbar(im_g, ax=axes[1], fraction=0.042, pad=0.03)
    cbar.set_label("Luminance (0-255)", fontsize=8.5)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_fig3_pixel_inspection(
    img_bgr: np.ndarray,
    modified_bgr: np.ndarray,
    samples: list[dict[str, Any]],
    mod_info: dict[str, Any],
    out_path: Path,
) -> None:
    """Save 3-panel figure: sampled coordinates + 21x21 zoomed Before/After pixel edit."""
    img_rgb = bgr_to_rgb(img_bgr)
    mod_rgb = bgr_to_rgb(modified_bgr)
    py, px = mod_info["y"], mod_info["x"]
    half = 10  # 21x21 window: [py-10 : py+11, px-10 : px+11]
    y1, y2 = py - half, py + half + 1
    x1, x2 = px - half, px + half + 1

    patch_before = img_rgb[y1:y2, x1:x2]
    patch_after = mod_rgb[y1:y2, x1:x2]

    fig = plt.figure(figsize=(15.0, 5.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 1.0, 1.0], wspace=0.25)
    fig.suptitle(
        "Part 1: Pixel Coordinate Inspection & Single-Pixel Color Modification",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Full image with sampled points & zoom box
    ax0 = fig.add_subplot(gs[0])
    ax0.imshow(img_rgb)
    ax0.set_title("Sampled Pixel Locations (y, x) & Zoom Region", pad=8)
    ax0.set_xlabel("X (Width, px)")
    ax0.set_ylabel("Y (Height, px)")

    marker_colors = ["#1f77b4", "#ffdd00", "#00ff88", "#00e5ff"]
    # Explicit absolute label positions (x, y) in open wall/table areas to guarantee zero overlap
    text_positions = [(460, 125), (45, 735), (565, 735), (765, 255)]
    for idx, (s, mcol, (tx, ty)) in enumerate(zip(samples, marker_colors, text_positions), start=1):
        sy, sx = s["y"], s["x"]
        ax0.scatter([sx], [sy], s=95, facecolors="none", edgecolors=mcol, linewidths=2.2, zorder=5)
        ax0.scatter([sx], [sy], s=18, c=mcol, zorder=6)
        label = f"P{idx}: {s['label']}\n({sy}, {sx}) BGR={s['bgr']}"
        ax0.annotate(
            label,
            xy=(sx, sy),
            xytext=(tx, ty),
            fontsize=7.6,
            fontweight="bold",
            color="white",
            bbox=dict(boxstyle="round,pad=0.25", fc="#1a1a1a", ec=mcol, alpha=0.90, lw=1.2),
            arrowprops=dict(arrowstyle="->", color=mcol, lw=1.4, shrinkA=2, shrinkB=4),
            zorder=7,
        )

    # Draw box around modified 21x21 zoom region
    zoom_box = patches.Rectangle(
        (x1, y1), 21, 21, linewidth=2.0, edgecolor="#00ffff", facecolor="none", linestyle="--", zorder=8
    )
    ax0.add_patch(zoom_box)

    # Panels 2 & 3: Zoomed 21x21 pixel grids (Before vs After)
    for ax, patch, state_title, bgr_val in [
        (
            fig.add_subplot(gs[1]),
            patch_before,
            f"Before Edit (21x21 Zoom at y={py}, x={px})",
            mod_info["before_bgr"],
        ),
        (
            fig.add_subplot(gs[2]),
            patch_after,
            f"After Edit (21x21 Zoom at y={py}, x={px})",
            mod_info["after_bgr"],
        ),
    ]:
        ax.imshow(patch, interpolation="nearest")
        ax.set_title(f"{state_title}\nCenter BGR = {bgr_val}", pad=8)
        ax.set_xlabel("X Coordinate (px)")
        ax.set_ylabel("Y Coordinate (px)")

        # Tick labels mapped to actual image coordinates
        tick_idx = [0, 5, 10, 15, 20]
        ax.set_xticks(tick_idx)
        ax.set_xticklabels([str(x1 + i) for i in tick_idx])
        ax.set_yticks(tick_idx)
        ax.set_yticklabels([str(y1 + i) for i in tick_idx])

        # Subtle pixel gridlines
        ax.set_xticks(np.arange(-0.5, 21, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 21, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=0.45, alpha=0.55)
        ax.tick_params(which="minor", bottom=False, left=False)

        # Highlight exact center pixel (10, 10)
        target_cell = patches.Rectangle(
            (half - 0.5, half - 0.5),
            1.0,
            1.0,
            linewidth=2.2,
            edgecolor="#ffffff",
            facecolor="none",
            zorder=5,
        )
        ax.add_patch(target_cell)

    fig.subplots_adjust(left=0.05, right=0.98, top=0.84, bottom=0.12, wspace=0.25)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_fig4_roi_crop(
    img_bgr: np.ndarray,
    roi_bgr: np.ndarray,
    roi_bounds: dict[str, int],
    out_path: Path,
) -> None:
    """Save original image with ROI bounding box alongside cropped ROI."""
    img_rgb = bgr_to_rgb(img_bgr)
    roi_rgb = bgr_to_rgb(roi_bgr)
    y1, y2, x1, x2 = roi_bounds["y1"], roi_bounds["y2"], roi_bounds["x1"], roi_bounds["x2"]
    rh, rw, rc = roi_bgr.shape

    fig = plt.figure(figsize=(12.6, 5.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.24)
    fig.suptitle(
        "Part 2: Region of Interest (ROI) Extraction via NumPy Array Slicing",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    ax0 = fig.add_subplot(gs[0])
    ax0.imshow(img_rgb)
    rect = patches.Rectangle(
        (x1, y1), x2 - x1, y2 - y1, linewidth=2.5, edgecolor="#00e5ff", facecolor="none", linestyle="--"
    )
    ax0.add_patch(rect)
    ax0.text(
        x1,
        max(y1 - 14, 24),
        f"ROI: img[{y1}:{y2}, {x1}:{x2}]",
        color="#00e5ff",
        fontsize=9.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#111111", ec="#00e5ff", alpha=0.88),
    )
    ax0.set_title(f"Original Image with ROI Bounding Box\nShape: {img_bgr.shape}", pad=8)
    ax0.set_xlabel("X (Width, px)")
    ax0.set_ylabel("Y (Height, px)")

    ax1 = fig.add_subplot(gs[1])
    ax1.imshow(roi_rgb)
    ax1.set_title(
        f"Cropped ROI (Red Apple, Stem & Leaf)\nSlice: img[{y1}:{y2}, {x1}:{x2}] | Shape: ({rh}, {rw}, {rc})",
        pad=8,
    )
    ax1.set_xlabel(f"ROI Width ({rw} px)")
    ax1.set_ylabel(f"ROI Height ({rh} px)")

    fig.subplots_adjust(left=0.06, right=0.97, top=0.84, bottom=0.12, wspace=0.24)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_fig5_resize_comparison(
    img_small: np.ndarray,
    img_orig: np.ndarray,
    img_large: np.ndarray,
    out_path: Path,
) -> None:
    """Save 3-panel comparison of 50% downscale, 100% original, and 150% upscale."""
    panels = [
        (img_small, "50% Downscaled\ncv2.INTER_AREA", 0.5),
        (img_orig, "100% Original\n(Reference)", 1.0),
        (img_large, "150% Upscaled\ncv2.INTER_CUBIC", 1.5),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.1), gridspec_kw={"width_ratios": [0.7, 1.0, 1.3]})
    fig.suptitle(
        "Part 2: Image Resizing — Downscaling (INTER_AREA) vs. Upscaling (INTER_CUBIC)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    for ax, (im_bgr, label, _) in zip(axes, panels):
        h, w, c = im_bgr.shape
        ax.imshow(bgr_to_rgb(im_bgr))
        ax.set_title(f"{label}\nShape: ({h}, {w}, {c}) | {w}x{h} px", pad=8)
        ax.set_xlabel("X (Width, px)")
        ax.set_ylabel("Y (Height, px)")

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_fig6_rotation_90(img_orig: np.ndarray, img_rot90: np.ndarray, out_path: Path) -> None:
    """Save side-by-side comparison of Original and 90-degree Clockwise Rotated images."""
    oh, ow, oc = img_orig.shape
    rh, rw, rc = img_rot90.shape

    fig = plt.figure(figsize=(12.4, 6.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 0.95], wspace=0.26)
    fig.suptitle(
        "Part 2: 90° Clockwise Rotation (cv2.ROTATE_90_CLOCKWISE)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    ax0 = fig.add_subplot(gs[0])
    ax0.imshow(bgr_to_rgb(img_orig))
    ax0.set_title(f"Original Image\nShape: ({oh}, {ow}, {oc}) — {ow}W x {oh}H", pad=8)
    ax0.set_xlabel("X (Width, px)")
    ax0.set_ylabel("Y (Height, px)")

    ax1 = fig.add_subplot(gs[1])
    ax1.imshow(bgr_to_rgb(img_rot90))
    ax1.set_title(f"Rotated 90° Clockwise\nShape: ({rh}, {rw}, {rc}) — {rw}W x {rh}H", pad=8)
    ax1.set_xlabel("X (Width, px)")
    ax1.set_ylabel("Y (Height, px)")

    fig.subplots_adjust(left=0.06, right=0.97, top=0.84, bottom=0.11, wspace=0.26)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_lab(image_path: Path, outputs_dir: Path, show: bool = False) -> dict[str, Any]:
    """Execute all Part 1 and Part 2 OpenCV operations and save all outputs."""
    outputs_dir.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    print("=" * 72)
    print("CSST106 LAB EXPERIMENT 01: INTRODUCTION TO COMPUTER VISION (OPENCV)")
    print("=" * 72)

    # ------------------------------------------------------------------
    # PART 1: UNDERSTANDING DIGITAL IMAGES
    # ------------------------------------------------------------------
    print("\n--- PART 1: UNDERSTANDING DIGITAL IMAGES ---")
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Failed to load image at: {image_path}")

    height, width, channels = img.shape
    total_pixels = int(height * width)
    total_elements = int(img.size)
    memory_bytes = int(img.nbytes)

    print(f"Loaded image: {image_path}")
    print(f"img.shape   : {img.shape} -> (height={height}, width={width}, channels={channels})")
    print(f"img.dtype   : {img.dtype} (unsigned 8-bit integer, intensity range 0-255)")
    print(f"Total pixels: {total_pixels:,} ({width} x {height})")
    print(f"Total values: {total_elements:,} ({total_pixels:,} pixels x {channels} channels)")
    print(f"Memory size : {memory_bytes:,} bytes ({memory_bytes / (1024 * 1024):.2f} MB)")
    print(
        "Color order : OpenCV loads color images in BGR (Blue, Green, Red) order by default,\n"
        "              NOT RGB. Index 0 = Blue, Index 1 = Green, Index 2 = Red. Always convert\n"
        "              BGR -> RGB with cv2.cvtColor(img, cv2.COLOR_BGR2RGB) before Matplotlib display."
    )

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g_height, g_width = gray.shape
    print(f"\nGrayscale conversion: cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)")
    print(f"gray.shape  : {gray.shape} -> (height={g_height}, width={g_width}) [2D single-channel]")
    print(f"gray.dtype  : {gray.dtype} | Memory size: {gray.nbytes:,} bytes ({gray.nbytes / (1024 * 1024):.2f} MB)")

    # Explore pixel values at 4 distinct (y, x) coordinates
    sample_specs = [
        ("Image Center", 400, 600),
        ("Red Apple", 525, 480),
        ("Green Lime", 575, 690),
        ("Blue Bowl", 545, 875),
    ]
    print("\nPixel Inspection at 4 Coordinates (y, x):")
    sampled_pixels: list[dict[str, Any]] = []
    for label, sy, sx in sample_specs:
        bgr_val = [int(v) for v in img[sy, sx]]
        rgb_val = [bgr_val[2], bgr_val[1], bgr_val[0]]
        gray_val = int(gray[sy, sx])
        sampled_pixels.append(
            {
                "label": label,
                "y": sy,
                "x": sx,
                "bgr": bgr_val,
                "rgb": rgb_val,
                "grayscale": gray_val,
            }
        )
        print(
            f"  {label:<14s} (y={sy:3d}, x={sx:3d}) -> "
            f"BGR={bgr_val} | RGB={rgb_val} | Gray={gray_val}"
        )

    # Modify a specific pixel's color (single-pixel edit on the Red Apple -> pure Cyan in BGR)
    py, px = 525, 480
    modified_img = img.copy()
    before_bgr = [int(v) for v in modified_img[py, px]]
    new_bgr = [255, 255, 0]  # Pure Cyan in BGR (B=255, G=255, R=0)
    modified_img[py, px] = new_bgr
    after_bgr = [int(v) for v in modified_img[py, px]]

    print(f"\nSingle-Pixel Color Modification at (y={py}, x={px}):")
    print(f"  Before: BGR={before_bgr} (Red-dominant apple surface)")
    print(f"  After : BGR={after_bgr} (Pure Cyan: B=255, G=255, R=0)")
    mod_info = {
        "y": py,
        "x": px,
        "before_bgr": before_bgr,
        "after_bgr": after_bgr,
        "zoom_window": {"y1": py - 10, "y2": py + 11, "x1": px - 10, "x2": px + 11, "size": "21x21"},
    }

    # ------------------------------------------------------------------
    # PART 2: BASIC IMAGE OPERATIONS
    # ------------------------------------------------------------------
    print("\n--- PART 2: BASIC IMAGE OPERATIONS ---")

    # 1. Crop ROI (Red Apple + stem + leaf)
    y1, y2, x1, x2 = 340, 630, 335, 605
    roi = img[y1:y2, x1:x2]
    print(f"ROI Cropping: img[{y1}:{y2}, {x1}:{x2}]")
    print(f"  roi.shape : {roi.shape} -> (height={roi.shape[0]}, width={roi.shape[1]}, channels={roi.shape[2]})")

    # 2. Resize smaller (50% with INTER_AREA) and larger (150% with INTER_CUBIC)
    small_w, small_h = int(width * 0.5), int(height * 0.5)
    large_w, large_h = int(width * 1.5), int(height * 1.5)
    resized_small = cv2.resize(img, (small_w, small_h), interpolation=cv2.INTER_AREA)
    resized_large = cv2.resize(img, (large_w, large_h), interpolation=cv2.INTER_CUBIC)

    print(f"\nResizing:")
    print(f"  50% Downscale (cv2.INTER_AREA) : target=({small_w}, {small_h}) -> shape={resized_small.shape}")
    print(f"  150% Upscale  (cv2.INTER_CUBIC): target=({large_w}, {large_h}) -> shape={resized_large.shape}")

    # 3. Rotate 90 degrees clockwise
    rotated_90cw = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    print(f"\nRotation (cv2.ROTATE_90_CLOCKWISE):")
    print(
        f"  Original shape: {img.shape} -> Rotated shape: {rotated_90cw.shape} "
        f"(height and width swapped: {height}x{width} -> {rotated_90cw.shape[0]}x{rotated_90cw.shape[1]})"
    )

    # ------------------------------------------------------------------
    # SAVE RAW IMAGE OUTPUTS & ANNOTATED MATPLOTLIB FIGURES
    # ------------------------------------------------------------------
    raw_files = {
        "01_original.png": img,
        "02_grayscale.png": gray,
        "03_pixel_modified.png": modified_img,
        "04_roi_cropped.png": roi,
        "05_resized_small.png": resized_small,
        "06_resized_large.png": resized_large,
        "07_rotated_90cw.png": rotated_90cw,
    }
    for fname, arr in raw_files.items():
        cv2.imwrite(str(outputs_dir / fname), arr)

    fig_paths = {
        "fig1": outputs_dir / "fig1_original_and_bgr_channels.png",
        "fig2": outputs_dir / "fig2_original_vs_grayscale.png",
        "fig3": outputs_dir / "fig3_pixel_inspection_modification.png",
        "fig4": outputs_dir / "fig4_roi_crop.png",
        "fig5": outputs_dir / "fig5_resize_comparison.png",
        "fig6": outputs_dir / "fig6_rotation_90.png",
    }

    save_fig1_bgr_channels(img, fig_paths["fig1"])
    save_fig2_grayscale(img, gray, fig_paths["fig2"])
    save_fig3_pixel_inspection(img, modified_img, sampled_pixels, mod_info, fig_paths["fig3"])
    roi_bounds = {"y1": y1, "y2": y2, "x1": x1, "x2": x2}
    save_fig4_roi_crop(img, roi, roi_bounds, fig_paths["fig4"])
    save_fig5_resize_comparison(resized_small, img, resized_large, fig_paths["fig5"])
    save_fig6_rotation_90(img, rotated_90cw, fig_paths["fig6"])

    print(f"\nSaved 7 raw images and 6 figures (200 DPI) to: {outputs_dir}")

    # Optional interactive OpenCV display windows
    if show:
        cv2.imshow("01 - Original Color Image (BGR)", img)
        cv2.imshow("02 - Grayscale Image", gray)
        cv2.imshow("03 - Pixel Modified (Cyan at 525, 480)", modified_img)
        cv2.imshow("04 - Cropped ROI (Red Apple)", roi)
        cv2.imshow("05 - Resized 50% (INTER_AREA)", resized_small)
        cv2.imshow("06 - Resized 150% (INTER_CUBIC)", resized_large)
        cv2.imshow("07 - Rotated 90 deg Clockwise", rotated_90cw)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    results = {
        "input_image": str(image_path),
        "environment": {
            "python": sys.version.split()[0],
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "part1": {
            "original_shape": list(img.shape),
            "height": int(height),
            "width": int(width),
            "channels": int(channels),
            "dtype": str(img.dtype),
            "total_pixels": total_pixels,
            "total_elements": total_elements,
            "memory_bytes": memory_bytes,
            "color_order": "BGR",
            "grayscale_shape": list(gray.shape),
            "grayscale_dtype": str(gray.dtype),
            "grayscale_memory_bytes": int(gray.nbytes),
            "sampled_pixels": sampled_pixels,
            "modified_pixel": mod_info,
        },
        "part2": {
            "roi": {
                "y1": y1,
                "y2": y2,
                "x1": x1,
                "x2": x2,
                "slice_expr": f"img[{y1}:{y2}, {x1}:{x2}]",
                "shape": list(roi.shape),
            },
            "resize_small": {
                "scale": 0.5,
                "interpolation": "cv2.INTER_AREA",
                "target_size_wh": [small_w, small_h],
                "shape": list(resized_small.shape),
            },
            "resize_large": {
                "scale": 1.5,
                "interpolation": "cv2.INTER_CUBIC",
                "target_size_wh": [large_w, large_h],
                "shape": list(resized_large.shape),
            },
            "rotate_90_cw": {
                "operation": "cv2.ROTATE_90_CLOCKWISE",
                "original_shape": list(img.shape),
                "rotated_shape": list(rotated_90cw.shape),
            },
        },
        "outputs": {
            "raw_images": [str(outputs_dir / name) for name in raw_files],
            "figures": {k: str(v) for k, v in fig_paths.items()},
        },
    }

    results_path = outputs_dir / "results.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def parse_args() -> argparse.Namespace:
    default_img = Path(__file__).resolve().parent / "assets" / "sample_color.png"
    default_out = Path(__file__).resolve().parent / "outputs"
    parser = argparse.ArgumentParser(description="CSST106 Lab 01 OpenCV Image Operations")
    parser.add_argument("--image", type=Path, default=default_img, help="Path to input color image")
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
