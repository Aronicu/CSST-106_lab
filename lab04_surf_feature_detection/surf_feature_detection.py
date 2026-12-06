"""CSST106 Lab Exercise 4: SURF Feature Detection in Python using OpenCV.

Executes the complete Lab 04 pipeline cleanly and reproducibly:
  1. Activity Steps 1-3:
     - Load grayscale scenes (`scene_base.png`, `scene_viewpoint.png`, `scene_rotated.png`)
     - Probe `cv2.xfeatures2d.SURF_create` inside try/except (documenting OpenCV 5.0.0
       nonfree exclusion) and run vectorized Bay et al. (2006/2008) Fast-Hessian SURF
     - Draw rich keypoints (`cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS`)
  2. Hessian Threshold Sweep (`[100, 200, 400, 800, 1600]`) for SURF and U-SURF
  3. Feature Matching & Homography Estimation on BOTH pairs (`viewpoint` and `rotated`)
     comparing SURF, U-SURF, SIFT, and ORB via BFMatcher + Lowe's ratio test (0.75)
     + RANSAC homography against ground-truth homographies (`ground_truth.json`)
  4. Multi-run latency benchmarks (warmup + 7 timed runs) with stage breakdown
  5. Export raw OpenCV PNGs, six 200-DPI annotated figures (`fig1`-`fig6`),
     `outputs/results.json`, and `outputs/console_output.txt`.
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
import numpy as np

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from surf_core import BaySURF, probe_opencv_surf  # noqa: E402


THRESHOLDS = [100, 200, 400, 800, 1600]
LOWE_RATIO = 0.75
RANSAC_REPROJ_THRESH = 4.0
BENCH_RUNS = 7


class TeeLogger:
    """Duplicate stdout writes to both the console and an in-memory buffer."""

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
            "legend.fontsize": 8.2,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 200,
        }
    )


def _create_detector(name: str, hessian_threshold: float = 400.0) -> tuple[Any, int, str]:
    """Instantiate detector, BFMatcher norm, and descriptor label."""
    if name == "SURF":
        return BaySURF(hessianThreshold=hessian_threshold, upright=False), cv2.NORM_L2, "64-D float32 Haar"
    if name == "U-SURF":
        return BaySURF(hessianThreshold=hessian_threshold, upright=True), cv2.NORM_L2, "64-D float32 Haar (Upright)"
    if name == "SIFT":
        return cv2.SIFT_create(), cv2.NORM_L2, "128-D float32 DoG"
    if name == "ORB":
        return cv2.ORB_create(nfeatures=1000), cv2.NORM_HAMMING, "256-bit uint8 rBRIEF"
    raise ValueError(f"Unknown detector: {name}")


def _compute_rmse(
    h_est: np.ndarray | None,
    h_gt: np.ndarray,
    points_xy: np.ndarray,
) -> float | None:
    """Compute Euclidean RMSE (px) between H_est and H_gt on points_xy."""
    if h_est is None:
        return None
    pts = points_xy.astype(np.float32).reshape(-1, 1, 2)
    p_gt = cv2.perspectiveTransform(pts, h_gt.astype(np.float64)).reshape(-1, 2)
    p_est = cv2.perspectiveTransform(pts, h_est.astype(np.float64)).reshape(-1, 2)
    if not np.all(np.isfinite(p_est)):
        return None
    return float(np.sqrt(np.mean(np.sum((p_gt - p_est) ** 2, axis=1))))


def run_matching_pair(
    det_name: str,
    img1: np.ndarray,
    img2: np.ndarray,
    h_gt: np.ndarray,
    eval_corners: np.ndarray,
    eval_grid: np.ndarray,
    hessian_threshold: float = 400.0,
) -> dict[str, Any]:
    """Run detectAndCompute + BFMatcher + Lowe ratio + RANSAC homography on an image pair."""
    det, norm_type, desc_label = _create_detector(det_name, hessian_threshold=hessian_threshold)
    kp1, desc1 = det.detectAndCompute(img1, None)
    kp2, desc2 = det.detectAndCompute(img2, None)

    if desc1 is None or desc2 is None or len(kp1) < 2 or len(kp2) < 2:
        return {
            "detector": det_name,
            "descriptor_type": desc_label,
            "kp1": len(kp1),
            "kp2": len(kp2),
            "raw_knn_matches": 0,
            "good_matches": 0,
            "ransac_inliers": 0,
            "inlier_ratio_pct": 0.0,
            "match_retention_pct": 0.0,
            "homography_found": False,
            "roi_corner_rmse_px": None,
            "grid_rmse_px": None,
            "mean_inlier_reproj_err_px": None,
            "H_estimated": None,
            "_artifacts": {
                "kp1": kp1,
                "kp2": kp2,
                "good_matches": [],
                "inlier_mask": [],
                "H_estimated": None,
            },
        }

    bf = cv2.BFMatcher(norm_type, crossCheck=False)
    raw_knn = bf.knnMatch(desc1, desc2, k=2)
    good = [pair[0] for pair in raw_knn if len(pair) == 2 and pair[0].distance < LOWE_RATIO * pair[1].distance]

    h_est: np.ndarray | None = None
    inlier_mask: list[int] = [0] * len(good)
    inliers = 0
    mean_reproj: float | None = None

    if len(good) >= 4:
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        h_est, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, RANSAC_REPROJ_THRESH)
        if mask is not None and h_est is not None:
            inlier_mask = mask.ravel().astype(int).tolist()
            inliers = int(sum(inlier_mask))
            inl_idx = np.array(inlier_mask, dtype=bool)
            if np.any(inl_idx):
                proj = cv2.perspectiveTransform(src_pts[inl_idx], h_est).reshape(-1, 2)
                obs = dst_pts[inl_idx].reshape(-1, 2)
                mean_reproj = float(np.mean(np.linalg.norm(proj - obs, axis=1)))

    corner_rmse = _compute_rmse(h_est, h_gt, eval_corners)
    grid_rmse = _compute_rmse(h_est, h_gt, eval_grid)
    inlier_ratio = (100.0 * inliers / len(good)) if good else 0.0
    retention = (100.0 * len(good) / len(kp1)) if kp1 else 0.0

    return {
        "detector": det_name,
        "descriptor_type": desc_label,
        "kp1": int(len(kp1)),
        "kp2": int(len(kp2)),
        "raw_knn_matches": int(len(raw_knn)),
        "good_matches": int(len(good)),
        "ransac_inliers": int(inliers),
        "inlier_ratio_pct": round(float(inlier_ratio), 2),
        "match_retention_pct": round(float(retention), 2),
        "homography_found": bool(h_est is not None),
        "roi_corner_rmse_px": round(corner_rmse, 3) if corner_rmse is not None else None,
        "grid_rmse_px": round(grid_rmse, 3) if grid_rmse is not None else None,
        "mean_inlier_reproj_err_px": round(mean_reproj, 3) if mean_reproj is not None else None,
        "H_estimated": h_est.tolist() if h_est is not None else None,
        "_artifacts": {
            "kp1": kp1,
            "kp2": kp2,
            "good_matches": good,
            "inlier_mask": inlier_mask,
            "H_estimated": h_est,
        },
    }


def benchmark_detector(det_name: str, img: np.ndarray, runs: int = BENCH_RUNS) -> dict[str, Any]:
    """Measure multi-run latency (after warmup) on a single grayscale image."""
    det, _, desc_label = _create_detector(det_name, hessian_threshold=400.0)
    # Warmup call
    kp_w, desc_w = det.detectAndCompute(img, None)
    n_kp = len(kp_w)

    times_ms: list[float] = []
    stage_accum: dict[str, list[float]] = {
        "integral_ms": [],
        "hessian_detect_ms": [],
        "orientation_ms": [],
        "descriptor_ms": [],
    }
    for _ in range(runs):
        t0 = time.perf_counter()
        det.detectAndCompute(img, None)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
        if isinstance(det, BaySURF) and det.last_stage_timings_ms:
            for k in stage_accum:
                stage_accum[k].append(det.last_stage_timings_ms[k])

    mean_ms = float(np.mean(times_ms))
    median_ms = float(np.median(times_ms))
    std_ms = float(np.std(times_ms))
    result: dict[str, Any] = {
        "detector": det_name,
        "implementation": "Vectorized Python/NumPy + cv2.integral" if isinstance(det, BaySURF) else "OpenCV 5.0.0 C++",
        "descriptor_type": desc_label,
        "keypoints": int(n_kp),
        "descriptor_shape": list(desc_w.shape) if desc_w is not None else [0, 0],
        "runs": int(runs),
        "mean_ms": round(mean_ms, 3),
        "median_ms": round(median_ms, 3),
        "std_ms": round(std_ms, 3),
        "min_ms": round(float(np.min(times_ms)), 3),
        "max_ms": round(float(np.max(times_ms)), 3),
        "ms_per_100_kpts": round(mean_ms / max(n_kp / 100.0, 1e-6), 3),
    }
    if isinstance(det, BaySURF) and stage_accum["integral_ms"]:
        ori_desc = [o + d for o, d in zip(stage_accum["orientation_ms"], stage_accum["descriptor_ms"])]
        result["stage_means_ms"] = {
            "integral_ms": round(float(np.mean(stage_accum["integral_ms"])), 3),
            "hessian_detect_ms": round(float(np.mean(stage_accum["hessian_detect_ms"])), 3),
            "orientation_ms": round(float(np.mean(stage_accum["orientation_ms"])), 3),
            "descriptor_ms": round(float(np.mean(stage_accum["descriptor_ms"])), 3),
            "orientation_plus_descriptor_ms": round(float(np.mean(ori_desc)), 3),
        }
    return result


def _draw_matches_rgb(
    img1: np.ndarray,
    kp1: list[cv2.KeyPoint],
    img2: np.ndarray,
    kp2: list[cv2.KeyPoint],
    matches: list[cv2.DMatch],
    inlier_mask: list[int],
    match_color: tuple[int, int, int] = (0, 210, 80),
) -> np.ndarray:
    """Render side-by-side inlier matches in RGB for crisp Matplotlib embedding."""
    inliers = [m for m, flag in zip(matches, inlier_mask) if flag]
    draw_list = inliers if inliers else matches[:25]
    color_bgr = (match_color[2], match_color[1], match_color[0])
    vis_bgr = cv2.drawMatches(
        img1,
        kp1,
        img2,
        kp2,
        draw_list,
        None,
        matchColor=color_bgr,
        singlePointColor=(140, 140, 140),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    return cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)


def _overlay_roi_polygons(
    ax: plt.Axes,
    x_offset: float,
    eval_corners: np.ndarray,
    h_gt: np.ndarray,
    h_est: np.ndarray | None,
) -> None:
    """Draw ground-truth (cyan dashed) and RANSAC-estimated (orange/red) ROI polygons on img2."""
    pts = eval_corners.astype(np.float32).reshape(-1, 1, 2)
    if h_est is not None:
        est_poly = cv2.perspectiveTransform(pts, h_est.astype(np.float64)).reshape(-1, 2)
        if np.all(np.isfinite(est_poly)) and np.max(np.abs(est_poly)) < 4000:
            est_poly_shifted = est_poly + np.array([x_offset, 0.0])
            p_est = patches.Polygon(
                est_poly_shifted,
                closed=True,
                fill=False,
                edgecolor="#ff6b00",
                linewidth=2.2,
                linestyle="-",
                label="RANSAC ROI",
                zorder=4,
            )
            ax.add_patch(p_est)

    gt_poly = cv2.perspectiveTransform(pts, h_gt.astype(np.float64)).reshape(-1, 2)
    gt_poly_shifted = gt_poly + np.array([x_offset, 0.0])
    p_gt = patches.Polygon(
        gt_poly_shifted,
        closed=True,
        fill=False,
        edgecolor="#00e5ff",
        linewidth=1.8,
        linestyle="--",
        label="GT ROI",
        zorder=5,
    )
    ax.add_patch(p_gt)


def save_fig1_surf_keypoints_rich(
    img_base: np.ndarray,
    kp_surf: list[cv2.KeyPoint],
    img_kp_bgr: np.ndarray,
    out_path: Path,
) -> None:
    """Figure 1: Grayscale base scene, rich SURF keypoints (T=400), and detail zoom."""
    img_kp_rgb = cv2.cvtColor(img_kp_bgr, cv2.COLOR_BGR2RGB)
    fig = plt.figure(figsize=(13.0, 5.2), dpi=200)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.78], wspace=0.12)

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(img_base, cmap="gray", vmin=0, vmax=255)
    ax0.set_title("1. Input Grayscale Scene (800x600)")
    ax0.axis("off")
    ax0.text(
        0.02,
        0.03,
        f"uint8 grayscale | mean={img_base.mean():.1f}, std={img_base.std():.1f}",
        transform=ax0.transAxes,
        fontsize=7.8,
        color="white",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#111827", alpha=0.78, edgecolor="none"),
    )

    ax1 = fig.add_subplot(gs[0, 1])
    ax1.imshow(img_kp_rgb)
    ax1.set_title(f"2. SURF Rich Keypoints (T=400, N={len(kp_surf)})")
    ax1.axis("off")
    # Highlight zoom ROI (star emblem + multi-scale blobs region)
    zx1, zy1, zx2, zy2 = 415, 250, 625, 430
    rect = patches.Rectangle(
        (zx1, zy1),
        zx2 - zx1,
        zy2 - zy1,
        linewidth=1.8,
        edgecolor="#f59e0b",
        facecolor="none",
        linestyle="--",
    )
    ax1.add_patch(rect)

    ax2 = fig.add_subplot(gs[0, 2])
    ax2.imshow(img_kp_rgb[zy1:zy2, zx1:zx2])
    ax2.set_title("3. Zoomed Keypoints (Scale & Orientation)")
    ax2.axis("off")
    scales = [kp.size for kp in kp_surf]
    resps = [kp.response for kp in kp_surf]
    ax2.text(
        0.03,
        0.04,
        (
            f"Scale dia: {min(scales):.1f} - {max(scales):.1f} px\n"
            f"Median dia: {np.median(scales):.1f} px\n"
            f"Max det(H): {max(resps):.0f}"
        ),
        transform=ax2.transAxes,
        fontsize=7.8,
        color="white",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#111827", alpha=0.82, edgecolor="#f59e0b"),
    )

    fig.suptitle(
        "CSST106 Lab 04 — SURF Fast-Hessian Keypoint Detection (Bay et al., hessianThreshold = 400)",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.04)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_fig2_hessian_threshold_sweep(
    img_base: np.ndarray,
    sweep_rows: list[dict[str, Any]],
    sweep_kpts_surf: dict[int, list[cv2.KeyPoint]],
    out_path: Path,
) -> None:
    """Figure 2: Hessian threshold sweep curve + visual sparsification strip."""
    thresholds = [r["hessianThreshold"] for r in sweep_rows]
    counts_surf = [r["surf_keypoints"] for r in sweep_rows]
    counts_usurf = [r["usurf_keypoints"] for r in sweep_rows]

    fig = plt.figure(figsize=(13.2, 7.0), dpi=200)
    outer_gs = fig.add_gridspec(2, 1, height_ratios=[1.15, 0.92], hspace=0.28)
    top_gs = outer_gs[0].subgridspec(1, 2, wspace=0.24)
    bot_gs = outer_gs[1].subgridspec(1, 4, wspace=0.06)

    ax_curve = fig.add_subplot(top_gs[0, 0])
    ax_curve.plot(
        thresholds,
        counts_surf,
        marker="o",
        linewidth=2.3,
        color="#1d4ed8",
        label="SURF (upright=False)",
    )
    ax_curve.plot(
        thresholds,
        counts_usurf,
        marker="s",
        linewidth=1.8,
        linestyle="--",
        color="#059669",
        label="U-SURF (upright=True)",
    )
    ax_curve.axvline(400, color="#dc2626", linestyle=":", linewidth=1.5, label="Default T = 400")
    for x_t, y_c in zip(thresholds, counts_surf):
        ax_curve.annotate(
            f"{y_c}",
            (x_t, y_c),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.3,
            fontweight="bold",
            color="#1e3a8a",
        )
    ax_curve.set_xscale("log")
    ax_curve.set_xticks(thresholds)
    ax_curve.set_xticklabels([str(t) for t in thresholds])
    ax_curve.set_ylim(0, max(counts_surf) * 1.16)
    ax_curve.set_xlabel("Hessian Determinant Threshold (log scale)")
    ax_curve.set_ylabel("Detected Keypoints (N)")
    ax_curve.set_title("Monotonic Keypoint Reduction vs. Hessian Threshold")
    ax_curve.grid(True, linestyle="--", alpha=0.35)
    ax_curve.legend(loc="upper right", frameon=True)

    # Panel B: Mean Fast-Hessian response & per-octave counts bar chart
    ax_oct = fig.add_subplot(top_gs[0, 1])
    oct_labels = ["Oct 0\n(9-33 px)", "Oct 1\n(15-63 px)", "Oct 2\n(27-123 px)", "Oct 3\n(51-195 px)"]
    x_pos = np.arange(len(oct_labels))
    bar_w = 0.16
    colors = ["#1d4ed8", "#2563eb", "#f59e0b", "#ea580c", "#dc2626"]
    for idx, row in enumerate(sweep_rows):
        oct_counts = [row["surf_octave_counts"].get(str(o), 0) for o in range(4)]
        ax_oct.bar(
            x_pos + (idx - 2) * bar_w,
            oct_counts,
            width=bar_w,
            color=colors[idx],
            label=f"T={row['hessianThreshold']}",
        )
    ax_oct.set_xticks(x_pos)
    ax_oct.set_xticklabels(oct_labels)
    ax_oct.set_ylabel("Keypoints per Octave")
    ax_oct.set_title("Scale-Space Octave Distribution Across Thresholds")
    ax_oct.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_oct.legend(ncol=3, loc="upper right", fontsize=7.6)

    # Bottom row: 4 visual snapshots for T = 100, 400, 800, 1600
    show_thresholds = [100, 400, 800, 1600]
    for col_idx, th in enumerate(show_thresholds):
        ax_im = fig.add_subplot(bot_gs[0, col_idx])
        kps = sweep_kpts_surf[th]
        vis_bgr = cv2.drawKeypoints(
            img_base,
            kps,
            None,
            (255, 80, 0),
            cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
        )
        ax_im.imshow(cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB))
        ax_im.set_title(f"T = {th}  (N = {len(kps)})", fontsize=9.5)
        ax_im.axis("off")

    fig.suptitle(
        "CSST106 Lab 04 — Effect of Hessian Threshold on Keypoint Count & Spatial Density",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.05, right=0.98, top=0.90, bottom=0.04)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_fig3_surf_feature_matching(
    img_base: np.ndarray,
    img_view: np.ndarray,
    img_rot: np.ndarray,
    surf_view: dict[str, Any],
    surf_rot: dict[str, Any],
    eval_corners: np.ndarray,
    h_view_gt: np.ndarray,
    h_rot_gt: np.ndarray,
    out_path: Path,
) -> None:
    """Figure 3: SURF feature matching + RANSAC homography alignment on Viewpoint & Rotated pairs."""
    fig, axes = plt.subplots(2, 1, figsize=(13.0, 8.6), dpi=200)
    w_base = img_base.shape[1]

    configs = [
        (
            axes[0],
            "Pair A — SURF Matching on Viewpoint & Illumination Shift (~0.88x scale, 0 deg)",
            img_view,
            surf_view,
            h_view_gt,
            (0, 200, 80),
        ),
        (
            axes[1],
            "Pair B — SURF Matching on In-Plane Rotation (35 deg CCW, 0.92x scale)",
            img_rot,
            surf_rot,
            h_rot_gt,
            (37, 130, 246),
        ),
    ]

    for ax, title, img2, res, h_gt, color in configs:
        art = res["_artifacts"]
        rgb = _draw_matches_rgb(
            img_base,
            art["kp1"],
            img2,
            art["kp2"],
            art["good_matches"],
            art["inlier_mask"],
            match_color=color,
        )
        ax.imshow(rgb)
        _overlay_roi_polygons(ax, w_base, eval_corners, h_gt, art["H_estimated"])
        ax.set_title(title, fontsize=10.5)
        ax.axis("off")
        ax.legend(loc="upper right", fontsize=8.0, framealpha=0.88)
        stats_txt = (
            f"kp1={res['kp1']}, kp2={res['kp2']} | "
            f"Lowe Good={res['good_matches']} | "
            f"RANSAC Inliers={res['ransac_inliers']} ({res['inlier_ratio_pct']:.1f}%) | "
            f"Grid RMSE={res['grid_rmse_px']:.3f} px"
        )
        ax.text(
            0.015,
            0.04,
            stats_txt,
            transform=ax.transAxes,
            fontsize=8.3,
            color="white",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#111827", alpha=0.85, edgecolor="#9ca3af"),
        )

    fig.suptitle(
        "CSST106 Lab 04 — SURF BFMatcher (L2) + Lowe Ratio (0.75) + RANSAC Homography Alignment",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.91, bottom=0.03, hspace=0.14)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_fig4_detector_comparison_keypoints(
    panels: list[tuple[str, np.ndarray, str]],
    out_path: Path,
) -> None:
    """Figure 4: 2x2 visual comparison of SURF, U-SURF, SIFT, and ORB keypoints."""
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.8), dpi=200)
    for ax, (title, bgr_img, badge) in zip(axes.ravel(), panels):
        ax.imshow(cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB))
        ax.set_title(title, fontsize=10.5)
        ax.axis("off")
        ax.text(
            0.02,
            0.035,
            badge,
            transform=ax.transAxes,
            fontsize=8.0,
            color="white",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#111827", alpha=0.84, edgecolor="none"),
        )

    fig.suptitle(
        "CSST106 Lab 04 — Rich Keypoint Visualization: SURF vs. U-SURF vs. SIFT vs. ORB",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.91, bottom=0.03, wspace=0.06, hspace=0.12)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_fig5_detector_matching_benchmark(
    view_results: dict[str, dict[str, Any]],
    rot_results: dict[str, dict[str, Any]],
    bench_results: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    """Figure 5: Quantitative matching accuracy & latency comparison across SURF, U-SURF, SIFT, ORB."""
    detectors = ["SURF", "U-SURF", "SIFT", "ORB"]
    x = np.arange(len(detectors))
    w = 0.34

    fig = plt.figure(figsize=(13.4, 5.4), dpi=200)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.05], wspace=0.28)

    for panel_idx, (title, res_map) in enumerate(
        [
            ("A. Viewpoint Pair (0 deg, ~0.88x)", view_results),
            ("B. Rotated Pair (35 deg, 0.92x)", rot_results),
        ]
    ):
        ax = fig.add_subplot(gs[0, panel_idx])
        goods = [res_map[d]["good_matches"] for d in detectors]
        inls = [res_map[d]["ransac_inliers"] for d in detectors]
        rmses = [res_map[d]["grid_rmse_px"] for d in detectors]

        b1 = ax.bar(x - w / 2, goods, width=w, color="#60a5fa", label="Lowe Good (0.75)")
        b2 = ax.bar(x + w / 2, inls, width=w, color="#1d4ed8", label="RANSAC Inliers")
        ax.set_xticks(x)
        ax.set_xticklabels(detectors, fontweight="bold")
        ax.set_ylabel("Match Count")
        ax.set_title(title)
        max_h = max(goods + [10])
        ax.set_ylim(0, max_h * 1.28)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="upper left", fontsize=7.6)

        for idx, (rect1, rect2, rmse) in enumerate(zip(b1, b2, rmses)):
            top_y = max(rect1.get_height(), rect2.get_height())
            rmse_str = f"{rmse:.2f}px" if rmse is not None else "fail"
            col = "#dc2626" if (rmse is None or rmse > 10.0) else "#065f46"
            ax.text(
                x[idx],
                top_y + max_h * 0.03,
                f"Inl:{inls[idx]}\nRMSE:{rmse_str}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color=col,
            )

    # Panel C: Latency benchmark (log scale so both C++ ms and Python-vectorized ms are readable)
    ax_lat = fig.add_subplot(gs[0, 2])
    means = [bench_results[d]["mean_ms"] for d in detectors]
    bar_colors = ["#1d4ed8", "#059669", "#7c3aed", "#d97706"]
    bars = ax_lat.bar(x, means, width=0.52, color=bar_colors)
    ax_lat.set_yscale("log")
    ax_lat.set_xticks(x)
    ax_lat.set_xticklabels(detectors, fontweight="bold")
    ax_lat.set_ylabel("Mean Latency (ms, log scale)")
    ax_lat.set_title(f"C. Detection+Description Latency (n={BENCH_RUNS})")
    ax_lat.set_ylim(min(means) * 0.45, max(means) * 2.8)
    ax_lat.grid(True, axis="y", linestyle="--", alpha=0.35)
    for rect, d, val in zip(bars, detectors, means):
        tag = "Py/NumPy" if d in ("SURF", "U-SURF") else "C++ OCV5"
        ax_lat.text(
            rect.get_x() + rect.get_width() / 2.0,
            val * 1.15,
            f"{val:.2f} ms\n({tag})",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
        )

    # Highlight U-SURF stage speedup note in clean upper-right whitespace
    s_ori_desc = bench_results["SURF"]["stage_means_ms"]["orientation_plus_descriptor_ms"]
    u_ori_desc = bench_results["U-SURF"]["stage_means_ms"]["orientation_plus_descriptor_ms"]
    stage_speedup = s_ori_desc / max(u_ori_desc, 1e-6)
    ax_lat.text(
        0.97,
        0.96,
        f"Ori+Desc stage:\nSURF {s_ori_desc:.1f} ms\nU-SURF {u_ori_desc:.1f} ms\n({stage_speedup:.2f}x faster)",
        transform=ax_lat.transAxes,
        ha="right",
        va="top",
        fontsize=7.4,
        color="#111827",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#fef3c7", alpha=0.95, edgecolor="#d97706"),
    )

    fig.suptitle(
        "CSST106 Lab 04 — Quantitative Comparison: Matching Accuracy, Rotation Robustness & Latency",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.05, right=0.98, top=0.84, bottom=0.11)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_fig6_surf_vs_usurf_rotation(
    img_base: np.ndarray,
    img_view: np.ndarray,
    img_rot: np.ndarray,
    usurf_view: dict[str, Any],
    surf_view: dict[str, Any],
    usurf_rot: dict[str, Any],
    surf_rot: dict[str, Any],
    eval_corners: np.ndarray,
    h_view_gt: np.ndarray,
    h_rot_gt: np.ndarray,
    out_path: Path,
) -> None:
    """Figure 6: Direct 2x2 SURF vs U-SURF ablation across Viewpoint (0 deg) and Rotated (35 deg)."""
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 6.8), dpi=200)
    w_base = img_base.shape[1]

    cells = [
        (axes[0, 0], "U-SURF on Viewpoint (0 deg) — Upright Excels", img_view, usurf_view, h_view_gt, (0, 190, 90)),
        (axes[0, 1], "SURF on Viewpoint (0 deg) — Robust Baseline", img_view, surf_view, h_view_gt, (37, 130, 246)),
        (axes[1, 0], "U-SURF on Rotated (35 deg) — Fails Without Orientation", img_rot, usurf_rot, h_rot_gt, (220, 38, 38)),
        (axes[1, 1], "SURF on Rotated (35 deg) — Haar Orientation Preserves Match", img_rot, surf_rot, h_rot_gt, (37, 130, 246)),
    ]

    for ax, title, img2, res, h_gt, color in cells:
        art = res["_artifacts"]
        rgb = _draw_matches_rgb(
            img_base,
            art["kp1"],
            img2,
            art["kp2"],
            art["good_matches"],
            art["inlier_mask"],
            match_color=color,
        )
        ax.imshow(rgb)
        _overlay_roi_polygons(ax, w_base, eval_corners, h_gt, art["H_estimated"])
        ax.set_title(title, fontsize=9.8)
        ax.axis("off")

        rmse_val = res["grid_rmse_px"]
        rmse_txt = f"{rmse_val:.2f} px" if rmse_val is not None else "N/A"
        status_col = "#ef4444" if (rmse_val is None or rmse_val > 10.0) else "#10b981"
        ax.text(
            0.02,
            0.05,
            f"Good={res['good_matches']} | Inl={res['ransac_inliers']} ({res['inlier_ratio_pct']:.1f}%) | RMSE={rmse_txt}",
            transform=ax.transAxes,
            fontsize=7.8,
            color="white",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#111827", alpha=0.86, edgecolor=status_col, linewidth=1.4),
        )

    axes[0, 1].legend(loc="upper right", fontsize=7.6, framealpha=0.90)

    fig.suptitle(
        "CSST106 Lab 04 — U-SURF (Upright) vs. Standard SURF: Viewpoint Advantage vs. Rotation Breakdown",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.015, right=0.985, top=0.90, bottom=0.03, wspace=0.05, hspace=0.14)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def run_lab(assets_dir: Path, outputs_dir: Path, show: bool = False) -> dict[str, Any]:
    """Run all Lab 04 experiments and export all artifacts."""
    configure_matplotlib()
    outputs_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CSST106 Lab Exercise 4: SURF Feature Detection in Python using OpenCV")
    print("=" * 72)
    print(f"Environment: Python {sys.version.split()[0]} | OpenCV {cv2.__version__} | NumPy {np.__version__} | Matplotlib {matplotlib.__version__}")

    # Probe official cv2.xfeatures2d.SURF_create
    probe = probe_opencv_surf(hessian_threshold=400.0)
    print(f"\n[Runtime Probe] cv2.xfeatures2d.SURF_create available: {probe['available']}")
    if probe["error"]:
        print(f"  Detail: {probe['error']}")
    print(f"  Note: {probe['note']}")

    # Step 1: Load images in grayscale
    p_base = assets_dir / "scene_base.png"
    p_view = assets_dir / "scene_viewpoint.png"
    p_rot = assets_dir / "scene_rotated.png"
    p_gt = assets_dir / "ground_truth.json"

    img_base = cv2.imread(str(p_base), cv2.IMREAD_GRAYSCALE)
    img_view = cv2.imread(str(p_view), cv2.IMREAD_GRAYSCALE)
    img_rot = cv2.imread(str(p_rot), cv2.IMREAD_GRAYSCALE)
    if img_base is None or img_view is None or img_rot is None:
        raise FileNotFoundError(f"Failed to load one or more sample images from {assets_dir}")

    gt = json.loads(p_gt.read_text(encoding="utf-8"))
    h_view_gt = np.array(gt["H_base_to_viewpoint"], dtype=np.float64)
    h_rot_gt = np.array(gt["H_base_to_rotated"], dtype=np.float64)
    eval_corners = np.array(gt["eval_roi_corners_xy"], dtype=np.float64)
    eval_grid = np.array(gt["eval_grid_points_xy"], dtype=np.float64)

    print(
        f"\n[Step 1] Loaded grayscale scenes: "
        f"base={img_base.shape[1]}x{img_base.shape[0]}, "
        f"viewpoint={img_view.shape[1]}x{img_view.shape[0]}, "
        f"rotated={img_rot.shape[1]}x{img_rot.shape[0]}"
    )

    # Step 2 & 3: SURF (hessianThreshold=400) detection + rich keypoints
    surf_default = BaySURF(hessianThreshold=400.0, upright=False)
    kp_surf, desc_surf = surf_default.detectAndCompute(img_base, None)
    usurf_default = BaySURF(hessianThreshold=400.0, upright=True)
    kp_usurf, desc_usurf = usurf_default.detectAndCompute(img_base, None)
    sift_det = cv2.SIFT_create()
    kp_sift, desc_sift = sift_det.detectAndCompute(img_base, None)
    orb_det = cv2.ORB_create(nfeatures=1000)
    kp_orb, desc_orb = orb_det.detectAndCompute(img_base, None)

    print(f"\n[Step 2] SURF (hessianThreshold=400): {len(kp_surf)} keypoints, descriptors={desc_surf.shape} {desc_surf.dtype}")
    print(f"         U-SURF (hessianThreshold=400): {len(kp_usurf)} keypoints, descriptors={desc_usurf.shape} {desc_usurf.dtype}")
    print(f"         SIFT: {len(kp_sift)} keypoints, descriptors={desc_sift.shape} {desc_sift.dtype}")
    print(f"         ORB (nfeatures=1000): {len(kp_orb)} keypoints, descriptors={desc_orb.shape} {desc_orb.dtype}")

    img_surf_rich = cv2.drawKeypoints(img_base, kp_surf, None, (255, 0, 0), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    img_usurf_rich = cv2.drawKeypoints(img_base, kp_usurf, None, (0, 180, 60), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    img_sift_rich = cv2.drawKeypoints(img_base, kp_sift, None, (200, 60, 200), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    img_orb_rich = cv2.drawKeypoints(img_base, kp_orb, None, (0, 140, 255), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    raw_files: list[str] = []
    for fname, im_arr in [
        ("01_surf_keypoints_rich.png", img_surf_rich),
        ("02_usurf_keypoints_rich.png", img_usurf_rich),
        ("03_sift_keypoints_rich.png", img_sift_rich),
        ("04_orb_keypoints_rich.png", img_orb_rich),
    ]:
        cv2.imwrite(str(outputs_dir / fname), im_arr)
        raw_files.append(fname)

    # Hessian Threshold Sweep
    print("\n[Hessian Threshold Sweep on scene_base.png]")
    sweep_rows: list[dict[str, Any]] = []
    sweep_kpts_surf: dict[int, list[cv2.KeyPoint]] = {}
    for th in THRESHOLDS:
        s_det = BaySURF(hessianThreshold=float(th), upright=False)
        u_det = BaySURF(hessianThreshold=float(th), upright=True)
        t0 = time.perf_counter()
        kps_s, _ = s_det.detectAndCompute(img_base, None)
        t1 = time.perf_counter()
        kps_u, _ = u_det.detectAndCompute(img_base, None)
        t2 = time.perf_counter()

        oct_counts = {str(o): 0 for o in range(4)}
        for kp in kps_s:
            oct_counts[str(kp.octave)] = oct_counts.get(str(kp.octave), 0) + 1
        mean_resp = float(np.mean([kp.response for kp in kps_s])) if kps_s else 0.0
        row = {
            "hessianThreshold": th,
            "surf_keypoints": len(kps_s),
            "usurf_keypoints": len(kps_u),
            "surf_mean_response": round(mean_resp, 2),
            "surf_time_ms": round((t1 - t0) * 1000.0, 2),
            "usurf_time_ms": round((t2 - t1) * 1000.0, 2),
            "surf_octave_counts": oct_counts,
        }
        sweep_rows.append(row)
        sweep_kpts_surf[th] = kps_s
        print(
            f"  T={th:4d} -> SURF={row['surf_keypoints']:4d} kps ({row['surf_time_ms']:6.1f} ms), "
            f"U-SURF={row['usurf_keypoints']:4d} kps ({row['usurf_time_ms']:6.1f} ms), "
            f"mean_resp={row['surf_mean_response']:7.1f}"
        )

    # Verify strict monotonicity
    surf_counts_seq = [r["surf_keypoints"] for r in sweep_rows]
    usurf_counts_seq = [r["usurf_keypoints"] for r in sweep_rows]
    monotonic_surf = all(a > b for a, b in zip(surf_counts_seq, surf_counts_seq[1:]))
    monotonic_usurf = all(a > b for a, b in zip(usurf_counts_seq, usurf_counts_seq[1:]))
    print(f"  Monotonic keypoint decrease verified: SURF={monotonic_surf}, U-SURF={monotonic_usurf}")

    # Feature Matching across both pairs
    detectors_order = ["SURF", "U-SURF", "SIFT", "ORB"]
    view_results: dict[str, dict[str, Any]] = {}
    rot_results: dict[str, dict[str, Any]] = {}

    print("\n[Feature Matching — Pair A: scene_base -> scene_viewpoint (0 deg, ~0.88x)]")
    for dname in detectors_order:
        res = run_matching_pair(dname, img_base, img_view, h_view_gt, eval_corners, eval_grid)
        view_results[dname] = res
        print(
            f"  {dname:6s}: kp=({res['kp1']:4d},{res['kp2']:4d}) | good={res['good_matches']:3d} | "
            f"inliers={res['ransac_inliers']:3d} ({res['inlier_ratio_pct']:5.1f}%) | "
            f"grid_RMSE={res['grid_rmse_px']} px | corner_RMSE={res['roi_corner_rmse_px']} px"
        )

    print("\n[Feature Matching — Pair B: scene_base -> scene_rotated (35 deg, 0.92x)]")
    for dname in detectors_order:
        res = run_matching_pair(dname, img_base, img_rot, h_rot_gt, eval_corners, eval_grid)
        rot_results[dname] = res
        print(
            f"  {dname:6s}: kp=({res['kp1']:4d},{res['kp2']:4d}) | good={res['good_matches']:3d} | "
            f"inliers={res['ransac_inliers']:3d} ({res['inlier_ratio_pct']:5.1f}%) | "
            f"grid_RMSE={res['grid_rmse_px']} px | corner_RMSE={res['roi_corner_rmse_px']} px"
        )

    # Save raw match images
    for fname, img2, res_obj, col in [
        ("05_surf_matches_viewpoint.png", img_view, view_results["SURF"], (0, 200, 80)),
        ("06_surf_matches_rotated.png", img_rot, rot_results["SURF"], (37, 130, 246)),
        ("07_usurf_matches_rotated.png", img_rot, rot_results["U-SURF"], (220, 38, 38)),
    ]:
        art = res_obj["_artifacts"]
        rgb_m = _draw_matches_rgb(
            img_base, art["kp1"], img2, art["kp2"], art["good_matches"], art["inlier_mask"], match_color=col
        )
        cv2.imwrite(str(outputs_dir / fname), cv2.cvtColor(rgb_m, cv2.COLOR_RGB2BGR))
        raw_files.append(fname)

    # Multi-run Latency Benchmark
    print(f"\n[Latency Benchmark on scene_base.png (warmup + {BENCH_RUNS} runs)]")
    bench_results: dict[str, dict[str, Any]] = {}
    for dname in detectors_order:
        b_res = benchmark_detector(dname, img_base, runs=BENCH_RUNS)
        bench_results[dname] = b_res
        extra = ""
        if "stage_means_ms" in b_res:
            st = b_res["stage_means_ms"]
            extra = f" [detect={st['hessian_detect_ms']:.1f}, ori={st['orientation_ms']:.1f}, desc={st['descriptor_ms']:.1f}]"
        print(
            f"  {dname:6s}: mean={b_res['mean_ms']:7.3f} ms (med={b_res['median_ms']:7.3f}, "
            f"std={b_res['std_ms']:5.2f}) | kps={b_res['keypoints']:4d} | "
            f"{b_res['ms_per_100_kpts']:6.2f} ms/100kpts{extra}"
        )

    surf_tot = bench_results["SURF"]["mean_ms"]
    usurf_tot = bench_results["U-SURF"]["mean_ms"]
    surf_od = bench_results["SURF"]["stage_means_ms"]["orientation_plus_descriptor_ms"]
    usurf_od = bench_results["U-SURF"]["stage_means_ms"]["orientation_plus_descriptor_ms"]
    speedup_summary = {
        "usurf_vs_surf_total_speedup": round(surf_tot / max(usurf_tot, 1e-6), 3),
        "usurf_vs_surf_total_reduction_pct": round(100.0 * (surf_tot - usurf_tot) / max(surf_tot, 1e-6), 2),
        "usurf_vs_surf_ori_desc_speedup": round(surf_od / max(usurf_od, 1e-6), 3),
        "usurf_vs_surf_ori_desc_reduction_pct": round(100.0 * (surf_od - usurf_od) / max(surf_od, 1e-6), 2),
    }
    print(
        f"  U-SURF vs SURF Speedup: total={speedup_summary['usurf_vs_surf_total_speedup']:.3f}x "
        f"(-{speedup_summary['usurf_vs_surf_total_reduction_pct']:.1f}%), "
        f"ori+desc stage={speedup_summary['usurf_vs_surf_ori_desc_speedup']:.3f}x "
        f"(-{speedup_summary['usurf_vs_surf_ori_desc_reduction_pct']:.1f}%)"
    )

    # Save 6 Figures (200 DPI)
    fig_paths = {
        "fig1": outputs_dir / "fig1_surf_keypoints_rich.png",
        "fig2": outputs_dir / "fig2_hessian_threshold_sweep.png",
        "fig3": outputs_dir / "fig3_surf_feature_matching.png",
        "fig4": outputs_dir / "fig4_detector_comparison_keypoints.png",
        "fig5": outputs_dir / "fig5_detector_matching_benchmark.png",
        "fig6": outputs_dir / "fig6_surf_vs_usurf_rotation.png",
    }

    save_fig1_surf_keypoints_rich(img_base, kp_surf, img_surf_rich, fig_paths["fig1"])
    save_fig2_hessian_threshold_sweep(img_base, sweep_rows, sweep_kpts_surf, fig_paths["fig2"])
    save_fig3_surf_feature_matching(
        img_base,
        img_view,
        img_rot,
        view_results["SURF"],
        rot_results["SURF"],
        eval_corners,
        h_view_gt,
        h_rot_gt,
        fig_paths["fig3"],
    )
    save_fig4_detector_comparison_keypoints(
        [
            (f"SURF (T=400, N={len(kp_surf)})", img_surf_rich, "64-D float32 Haar | Rotation-Invariant"),
            (f"U-SURF (T=400, N={len(kp_usurf)})", img_usurf_rich, "64-D float32 Haar | Upright (0 deg)"),
            (f"SIFT (N={len(kp_sift)})", img_sift_rich, "128-D float32 DoG | Rotation-Invariant"),
            (f"ORB (nfeatures=1000, N={len(kp_orb)})", img_orb_rich, "256-bit uint8 rBRIEF | Oriented FAST"),
        ],
        fig_paths["fig4"],
    )
    save_fig5_detector_matching_benchmark(view_results, rot_results, bench_results, fig_paths["fig5"])
    save_fig6_surf_vs_usurf_rotation(
        img_base,
        img_view,
        img_rot,
        view_results["U-SURF"],
        view_results["SURF"],
        rot_results["U-SURF"],
        rot_results["SURF"],
        eval_corners,
        h_view_gt,
        h_rot_gt,
        fig_paths["fig6"],
    )

    # Strip internal non-JSON artifacts before serialization
    def _clean_match_dict(d: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        return {k: {fk: fv for fk, fv in v.items() if fk != "_artifacts"} for k, v in d.items()}

    results: dict[str, Any] = {
        "environment": {
            "python": sys.version.split()[0],
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "opencv_surf_probe": probe,
        "input_images": {
            "scene_base": {"path": str(p_base), "width": int(img_base.shape[1]), "height": int(img_base.shape[0])},
            "scene_viewpoint": {"path": str(p_view), "width": int(img_view.shape[1]), "height": int(img_view.shape[0])},
            "scene_rotated": {"path": str(p_rot), "width": int(img_rot.shape[1]), "height": int(img_rot.shape[0])},
        },
        "surf_default_summary": {
            "hessianThreshold": 400,
            "nOctaves": 4,
            "nOctaveLayers": 3,
            "keypoints_count": len(kp_surf),
            "descriptor_shape": list(desc_surf.shape),
            "descriptor_dtype": str(desc_surf.dtype),
            "keypoint_size_min_px": round(float(min(k.size for k in kp_surf)), 2),
            "keypoint_size_median_px": round(float(np.median([k.size for k in kp_surf])), 2),
            "keypoint_size_max_px": round(float(max(k.size for k in kp_surf)), 2),
            "response_min": round(float(min(k.response for k in kp_surf)), 2),
            "response_median": round(float(np.median([k.response for k in kp_surf])), 2),
            "response_max": round(float(max(k.response for k in kp_surf)), 2),
        },
        "hessian_threshold_sweep": {
            "thresholds": THRESHOLDS,
            "monotonic_surf": monotonic_surf,
            "monotonic_usurf": monotonic_usurf,
            "rows": sweep_rows,
        },
        "matching_config": {
            "matcher": "cv2.BFMatcher",
            "lowe_ratio": LOWE_RATIO,
            "ransac_reproj_thresh_px": RANSAC_REPROJ_THRESH,
        },
        "matching_viewpoint_pair": _clean_match_dict(view_results),
        "matching_rotated_pair": _clean_match_dict(rot_results),
        "latency_benchmarks": {
            "runs_after_warmup": BENCH_RUNS,
            "detectors": bench_results,
            "usurf_vs_surf_speedup": speedup_summary,
            "benchmark_note": (
                "SIFT and ORB run in OpenCV 5.0.0 compiled C++ (SIMD), whereas BaySURF "
                "runs vectorized Python/NumPy integral-image operations (~15-30x constant factor). "
                "The U-SURF vs SURF comparison isolates the true algorithmic orientation-assignment savings."
            ),
        },
        "outputs": {
            "raw_images": [str(outputs_dir / name) for name in raw_files],
            "figures": {k: str(v) for k, v in fig_paths.items()},
            "results_json": str(outputs_dir / "results.json"),
            "console_output_txt": str(outputs_dir / "console_output.txt"),
        },
    }

    results_path = outputs_dir / "results.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\nSaved {len(raw_files)} raw PNGs and 6 figures (200 DPI) to: {outputs_dir}")
    print(f"Saved structured metrics JSON to: {results_path}")

    if show:
        cv2.imshow("SURF Keypoints", img_surf_rich)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return results


def parse_args() -> argparse.Namespace:
    lab_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="CSST106 Lab 04: SURF Feature Detection")
    parser.add_argument("--assets-dir", type=Path, default=lab_dir / "assets")
    parser.add_argument("--outputs", type=Path, default=lab_dir / "outputs")
    parser.add_argument("--show", action="store_true", default=False)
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
