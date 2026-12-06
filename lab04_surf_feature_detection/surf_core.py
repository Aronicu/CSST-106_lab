"""SURF & U-SURF Core Module (OpenCV 5.0.0 Probe + Vectorized Bay et al. 2006/2008).

Provides:
  1. ``probe_opencv_surf``: Safely attempts ``cv2.xfeatures2d.SURF_create`` inside
     ``try/except`` to document OpenCV 5.0.0's exclusion of patented/nonfree
     ``xfeatures2d`` modules in standard binary wheels.
  2. ``BaySURF``: A clean, vectorized, mathematically faithful implementation of
     Bay, Ess, Tuytelaars & Van Gool (2006/2008) SURF and U-SURF:
       - Integral image computation via ``cv2.integral``
       - Fast-Hessian box-filter determinant approximation:
         ``det(H_approx) = Dxx * Dyy - (0.9 * Dxy)^2``
       - Multi-octave scale-space pyramid (``nOctaves``, ``nOctaveLayers``)
       - 3x3x3 3D non-maximum suppression and sub-pixel / sub-scale quadratic
         interpolation
       - 60-degree sliding-window dominant Haar-wavelet orientation assignment
         (bypassed when ``upright=True`` for U-SURF)
       - 64-D L2-normalized Haar-wavelet descriptor over a 4x4 grid of 5x5
         oriented sub-regions (``[sum(dx), sum(dy), sum(|dx|), sum(|dy|)]``)
       - Returns genuine ``cv2.KeyPoint`` objects and ``np.float32 (N, 64)``
         descriptor matrices directly compatible with ``cv2.drawKeypoints``,
         ``cv2.BFMatcher``, ``cv2.drawMatches``, and ``cv2.findHomography``.
"""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np


def probe_opencv_surf(hessian_threshold: float = 400.0) -> dict[str, Any]:
    """Probe whether cv2.xfeatures2d.SURF_create is available in the runtime."""
    status: dict[str, Any] = {
        "opencv_version": cv2.__version__,
        "has_xfeatures2d": hasattr(cv2, "xfeatures2d"),
        "available": False,
        "error": None,
        "note": "",
    }
    try:
        surf = cv2.xfeatures2d.SURF_create(hessianThreshold=hessian_threshold)  # type: ignore[attr-defined]
        status["available"] = surf is not None
        status["note"] = "cv2.xfeatures2d.SURF_create initialized successfully."
    except (AttributeError, cv2.error) as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
        status["note"] = (
            f"OpenCV {cv2.__version__} standard wheel excludes the patented "
            "nonfree xfeatures2d SURF module (cv2.xfeatures2d.SURF_create unavailable). "
            "Falling back to vectorized Bay et al. (2006/2008) Fast-Hessian + Haar SURF."
        )
    return status


def _slice_box_sum(
    integral: np.ndarray,
    ys_start: int,
    ys_stop: int,
    xs_start: int,
    xs_stop: int,
    step: int,
    dy1: int,
    dx1: int,
    dy2: int,
    dx2: int,
) -> np.ndarray:
    """Zero-copy strided-slice rectangle sum over [y+dy1..y+dy2, x+dx1..x+dx2]."""
    return (
        integral[ys_start + dy2 + 1 : ys_stop + dy2 + 1 : step, xs_start + dx2 + 1 : xs_stop + dx2 + 1 : step]
        - integral[ys_start + dy1 : ys_stop + dy1 : step, xs_start + dx2 + 1 : xs_stop + dx2 + 1 : step]
        - integral[ys_start + dy2 + 1 : ys_stop + dy2 + 1 : step, xs_start + dx1 : xs_stop + dx1 : step]
        + integral[ys_start + dy1 : ys_stop + dy1 : step, xs_start + dx1 : xs_stop + dx1 : step]
    )


def _box_sum(
    integral: np.ndarray,
    y1: np.ndarray,
    x1: np.ndarray,
    y2: np.ndarray,
    x2: np.ndarray,
) -> np.ndarray:
    """Vectorized inclusive rectangle sum over [y1..y2, x1..x2] using cv2.integral.

    Note: ``cv2.integral`` for an (H, W) image has shape (H+1, W+1) where
    ``integral[y+1, x+1]`` is the sum over ``[0..y, 0..x]``.
    """
    return (
        integral[y2 + 1, x2 + 1]
        - integral[y1, x2 + 1]
        - integral[y2 + 1, x1]
        + integral[y1, x1]
    )


def _clamp_box_sum(
    integral: np.ndarray,
    y1: np.ndarray,
    x1: np.ndarray,
    y2: np.ndarray,
    x2: np.ndarray,
    height: int,
    width: int,
) -> np.ndarray:
    """Clamped inclusive rectangle sum safe for points near image borders."""
    cy1 = np.clip(y1, 0, height - 1)
    cy2 = np.clip(y2, 0, height - 1)
    cx1 = np.clip(x1, 0, width - 1)
    cx2 = np.clip(x2, 0, width - 1)
    valid = (cy2 >= cy1) & (cx2 >= cx1)
    cy2_safe = np.maximum(cy2, cy1)
    cx2_safe = np.maximum(cx2, cx1)
    sums = _box_sum(integral, cy1, cx1, cy2_safe, cx2_safe)
    return np.where(valid, sums, 0.0)


class BaySURF:
    """Vectorized Bay et al. (2006/2008) Fast-Hessian + Haar-wavelet SURF / U-SURF."""

    def __init__(
        self,
        hessianThreshold: float = 400.0,
        nOctaves: int = 4,
        nOctaveLayers: int = 3,
        upright: bool = False,
        maxKeypoints: int | None = None,
    ) -> None:
        self.hessianThreshold = float(hessianThreshold)
        self.nOctaves = int(nOctaves)
        self.nOctaveLayers = int(nOctaveLayers)
        self.upright = bool(upright)
        self.maxKeypoints = maxKeypoints
        self.last_stage_timings_ms: dict[str, float] = {}

        # Precompute normalized 6x6 circular grid offsets for dominant orientation (radius < 6)
        grid_rng = np.arange(-6, 7, dtype=np.float64)
        gy, gx = np.meshgrid(grid_rng, grid_rng, indexing="ij")
        r2 = gx * gx + gy * gy
        mask = r2 < 36.0
        self._ori_gx = gx[mask]
        self._ori_gy = gy[mask]
        self._ori_gauss = np.exp(-r2[mask] / (2.0 * (2.5 ** 2)))

        # Precompute 20x20 descriptor sampling grid in keypoint frame (4x4 subregions of 5x5)
        coords_1d = np.arange(-9.5, 10.0, 1.0, dtype=np.float64)  # length 20
        dv, du = np.meshgrid(coords_1d, coords_1d, indexing="ij")
        self._desc_u = du.ravel()  # (400,)
        self._desc_v = dv.ravel()  # (400,)
        self._desc_gauss = np.exp(-(self._desc_u ** 2 + self._desc_v ** 2) / (2.0 * (3.3 ** 2)))
        # Sub-region index in [0..15] for each of the 400 points
        sub_y = np.repeat(np.arange(4), 5)
        sub_x = np.repeat(np.arange(4), 5)
        sy_grid, sx_grid = np.meshgrid(sub_y, sub_x, indexing="ij")
        self._desc_sub_idx = (sy_grid * 4 + sx_grid).ravel()  # (400,)

        # Orientation sliding window parameters: 72 bins (5 deg each), 60-deg arc = 12 bins
        self._n_ori_bins = 72
        self._ori_win_bins = 12

    @staticmethod
    def _filter_sizes_for_octave(octave: int, n_layers: int) -> list[int]:
        """Return Bay et al. filter sizes L = 3 * lobe for an octave (n_layers + 2 sizes)."""
        # Matches Bay et al.: Oct 0: 9,15,21,27,33; Oct 1: 15,27,39,51,63; etc.
        step_lobe = 1 << (octave + 1)
        return [3 * (step_lobe * (i + 1) + 1) for i in range(n_layers + 2)]

    def _compute_octave_responses(
        self,
        integral: np.ndarray,
        img_h: int,
        img_w: int,
        filter_size: int,
        sample_step: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute Fast-Hessian det(H) and trace sign for one scale layer."""
        lobe = filter_size // 3
        half = (filter_size - 1) // 2
        hl_w = lobe - 1  # half-width of Dxx/Dyy full box = 2*lobe - 1 => +/- (lobe-1)
        hl_m = (lobe - 1) // 2

        # Grid coordinates where entire filter fits inside image bounds
        ys = np.arange(half, img_h - half, sample_step, dtype=np.int32)
        xs = np.arange(half, img_w - half, sample_step, dtype=np.int32)
        if ys.size < 3 or xs.size < 3:
            empty = np.zeros((0, 0), dtype=np.float64)
            return empty, np.zeros((0, 0), dtype=np.int8), ys, xs

        ys0, ys1 = int(ys[0]), int(ys[-1]) + 1
        xs0, xs1 = int(xs[0]), int(xs[-1]) + 1
        inv_area = 1.0 / float(filter_size * filter_size)

        # Dyy: full rect [y-half..y+half, x-hl_w..x+hl_w] - 3 * middle [y-hl_m..y+hl_m, x-hl_w..x+hl_w]
        dyy_full = _slice_box_sum(integral, ys0, ys1, xs0, xs1, sample_step, -half, -hl_w, half, hl_w)
        dyy_mid = _slice_box_sum(integral, ys0, ys1, xs0, xs1, sample_step, -hl_m, -hl_w, hl_m, hl_w)
        dyy = (dyy_full - 3.0 * dyy_mid) * inv_area

        # Dxx: full rect [y-hl_w..y+hl_w, x-half..x+half] - 3 * middle [y-hl_w..y+hl_w, x-hl_m..x+hl_m]
        dxx_full = _slice_box_sum(integral, ys0, ys1, xs0, xs1, sample_step, -hl_w, -half, hl_w, half)
        dxx_mid = _slice_box_sum(integral, ys0, ys1, xs0, xs1, sample_step, -hl_w, -hl_m, hl_w, hl_m)
        dxx = (dxx_full - 3.0 * dxx_mid) * inv_area

        # Dxy: four lobe x lobe quadrants with 1-px gap around axes
        q_tl = _slice_box_sum(integral, ys0, ys1, xs0, xs1, sample_step, -lobe, -lobe, -1, -1)
        q_tr = _slice_box_sum(integral, ys0, ys1, xs0, xs1, sample_step, -lobe, 1, -1, lobe)
        q_bl = _slice_box_sum(integral, ys0, ys1, xs0, xs1, sample_step, 1, -lobe, lobe, -1)
        q_br = _slice_box_sum(integral, ys0, ys1, xs0, xs1, sample_step, 1, 1, lobe, lobe)
        dxy = (q_tl - q_tr - q_bl + q_br) * inv_area

        det = dxx * dyy - (0.9 * dxy) ** 2
        lap_sign = np.where((dxx + dyy) >= 0.0, 1, -1).astype(np.int8)
        return det, lap_sign, ys, xs

    def _detect_octave_extrema(
        self,
        integral: np.ndarray,
        img_h: int,
        img_w: int,
        octave: int,
    ) -> list[tuple[float, float, float, float, int, int]]:
        """Detect 3D local maxima with quadratic sub-pixel/sub-scale refinement in one octave."""
        filter_sizes = self._filter_sizes_for_octave(octave, self.nOctaveLayers)
        sample_step = 1 << octave
        # Common interior coordinate grid defined by the largest filter in the octave
        largest_half = (filter_sizes[-1] - 1) // 2
        ys_common = np.arange(largest_half, img_h - largest_half, sample_step, dtype=np.int32)
        xs_common = np.arange(largest_half, img_w - largest_half, sample_step, dtype=np.int32)
        if ys_common.size < 3 or xs_common.size < 3:
            return []

        gh, gw = ys_common.size, xs_common.size
        det_cube = np.empty((len(filter_sizes), gh, gw), dtype=np.float64)
        lap_cube = np.empty((len(filter_sizes), gh, gw), dtype=np.int8)

        for idx, fsize in enumerate(filter_sizes):
            det, lap, ys, xs = self._compute_octave_responses(integral, img_h, img_w, fsize, sample_step)
            # Align smaller-filter grid onto the common largest-filter grid
            y_off = int(np.searchsorted(ys, ys_common[0]))
            x_off = int(np.searchsorted(xs, xs_common[0]))
            det_cube[idx] = det[y_off : y_off + gh, x_off : x_off + gw]
            lap_cube[idx] = lap[y_off : y_off + gh, x_off : x_off + gw]

        # Vectorized 3x3x3 strict non-maximum suppression on interior slices
        center = det_cube[1:-1, 1:-1, 1:-1]
        is_max = center > self.hessianThreshold
        if not np.any(is_max):
            return []

        for ds in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if ds == 0 and dy == 0 and dx == 0:
                        continue
                    neighbor = det_cube[
                        1 + ds : det_cube.shape[0] - 1 + ds,
                        1 + dy : gh - 1 + dy,
                        1 + dx : gw - 1 + dx,
                    ]
                    is_max &= center > neighbor

        cand_s, cand_y, cand_x = np.nonzero(is_max)
        if cand_s.size == 0:
            return []

        # Offset back to full cube indices
        cand_s = cand_s + 1
        cand_y = cand_y + 1
        cand_x = cand_x + 1

        size_step = float(filter_sizes[1] - filter_sizes[0])
        accepted: list[tuple[float, float, float, float, int, int]] = []

        # 3D quadratic interpolation per candidate
        for s_idx, y_idx, x_idx in zip(cand_s.tolist(), cand_y.tolist(), cand_x.tolist()):
            val = det_cube[s_idx, y_idx, x_idx]
            dx_g = 0.5 * (det_cube[s_idx, y_idx, x_idx + 1] - det_cube[s_idx, y_idx, x_idx - 1])
            dy_g = 0.5 * (det_cube[s_idx, y_idx + 1, x_idx] - det_cube[s_idx, y_idx - 1, x_idx])
            ds_g = 0.5 * (det_cube[s_idx + 1, y_idx, x_idx] - det_cube[s_idx - 1, y_idx, x_idx])

            dxx = det_cube[s_idx, y_idx, x_idx + 1] - 2.0 * val + det_cube[s_idx, y_idx, x_idx - 1]
            dyy = det_cube[s_idx, y_idx + 1, x_idx] - 2.0 * val + det_cube[s_idx, y_idx - 1, x_idx]
            dss = det_cube[s_idx + 1, y_idx, x_idx] - 2.0 * val + det_cube[s_idx - 1, y_idx, x_idx]

            dxy = 0.25 * (
                det_cube[s_idx, y_idx + 1, x_idx + 1]
                - det_cube[s_idx, y_idx + 1, x_idx - 1]
                - det_cube[s_idx, y_idx - 1, x_idx + 1]
                + det_cube[s_idx, y_idx - 1, x_idx - 1]
            )
            dxs = 0.25 * (
                det_cube[s_idx + 1, y_idx, x_idx + 1]
                - det_cube[s_idx + 1, y_idx, x_idx - 1]
                - det_cube[s_idx - 1, y_idx, x_idx + 1]
                + det_cube[s_idx - 1, y_idx, x_idx - 1]
            )
            dys = 0.25 * (
                det_cube[s_idx + 1, y_idx + 1, x_idx]
                - det_cube[s_idx + 1, y_idx - 1, x_idx]
                - det_cube[s_idx - 1, y_idx + 1, x_idx]
                + det_cube[s_idx - 1, y_idx - 1, x_idx]
            )

            hess = np.array(
                [[dxx, dxy, dxs], [dxy, dyy, dys], [dxs, dys, dss]],
                dtype=np.float64,
            )
            grad = np.array([dx_g, dy_g, ds_g], dtype=np.float64)
            try:
                offset = -np.linalg.solve(hess, grad)
            except np.linalg.LinAlgError:
                continue

            if np.max(np.abs(offset)) >= 0.5:
                continue

            interp_resp = float(val + 0.5 * float(np.dot(grad, offset)))
            if interp_resp <= self.hessianThreshold:
                continue

            x_px = float(xs_common[x_idx]) + float(offset[0]) * sample_step
            y_px = float(ys_common[y_idx]) + float(offset[1]) * sample_step
            filter_l = float(filter_sizes[s_idx]) + float(offset[2]) * size_step
            sigma = 1.2 * (filter_l / 9.0)
            if sigma <= 0.0 or x_px < 0.0 or x_px >= img_w or y_px < 0.0 or y_px >= img_h:
                continue

            lap_sign = int(lap_cube[s_idx, y_idx, x_idx])
            accepted.append((x_px, y_px, sigma, interp_resp, octave, lap_sign))

        return accepted

    def _compute_orientations(
        self,
        integral: np.ndarray,
        img_h: int,
        img_w: int,
        kpts_raw: list[tuple[float, float, float, float, int, int]],
    ) -> np.ndarray:
        """Compute 60-deg sliding-window dominant Haar orientation for each keypoint."""
        n_kp = len(kpts_raw)
        if n_kp == 0 or self.upright:
            return np.zeros(n_kp, dtype=np.float64)

        xs = np.array([k[0] for k in kpts_raw], dtype=np.float64)[:, None]  # (N, 1)
        ys = np.array([k[1] for k in kpts_raw], dtype=np.float64)[:, None]
        sigmas = np.array([k[2] for k in kpts_raw], dtype=np.float64)[:, None]

        # Sample points around each keypoint: (N, 109)
        px = np.rint(xs + sigmas * self._ori_gx[None, :]).astype(np.int32)
        py = np.rint(ys + sigmas * self._ori_gy[None, :]).astype(np.int32)
        # Haar wavelet size = 4s => half-radius r = round(2s)
        radii = np.maximum(1, np.rint(2.0 * sigmas)).astype(np.int32)

        # Horizontal Haar dx = right half - left half
        dx = _clamp_box_sum(integral, py - radii, px + 1, py + radii, px + radii, img_h, img_w) - _clamp_box_sum(
            integral, py - radii, px - radii, py + radii, px - 1, img_h, img_w
        )
        # Vertical Haar dy = bottom half - top half
        dy = _clamp_box_sum(integral, py + 1, px - radii, py + radii, px + radii, img_h, img_w) - _clamp_box_sum(
            integral, py - radii, px - radii, py - 1, px + radii, img_h, img_w
        )

        # Zero out samples outside image bounds
        in_bounds = (
            (px - radii >= 0)
            & (px + radii < img_w)
            & (py - radii >= 0)
            & (py + radii < img_h)
        )
        w = np.where(in_bounds, self._ori_gauss[None, :], 0.0)
        wx = dx * w
        wy = dy * w

        # Bin wavelets into 72 angular sectors (5 deg each) and slide a 60-deg (12-bin) arc
        angles = np.mod(np.arctan2(dy, dx), 2.0 * np.pi)
        n_bins = self._n_ori_bins
        bin_idx = np.floor(angles * (n_bins / (2.0 * np.pi))).astype(np.int32) % n_bins

        hist_x = np.zeros((n_kp, n_bins), dtype=np.float64)
        hist_y = np.zeros((n_kp, n_bins), dtype=np.float64)
        row_ids = np.repeat(np.arange(n_kp)[:, None], px.shape[1], axis=1)
        np.add.at(hist_x, (row_ids, bin_idx), wx)
        np.add.at(hist_y, (row_ids, bin_idx), wy)

        # Circular sliding window sum over 12 consecutive bins (60 degrees)
        win = self._ori_win_bins
        ext_x = np.concatenate([hist_x, hist_x[:, : win - 1]], axis=1)
        ext_y = np.concatenate([hist_y, hist_y[:, : win - 1]], axis=1)
        cs_x = np.pad(np.cumsum(ext_x, axis=1), ((0, 0), (1, 0)))
        cs_y = np.pad(np.cumsum(ext_y, axis=1), ((0, 0), (1, 0)))
        win_x = cs_x[:, win : win + n_bins] - cs_x[:, :n_bins]
        win_y = cs_y[:, win : win + n_bins] - cs_y[:, :n_bins]

        mag2 = win_x * win_x + win_y * win_y
        best_bin = np.argmax(mag2, axis=1)
        kp_idx = np.arange(n_kp)
        best_wx = win_x[kp_idx, best_bin]
        best_wy = win_y[kp_idx, best_bin]
        dom_deg = np.mod(np.degrees(np.arctan2(best_wy, best_wx)), 360.0)
        return dom_deg

    def _compute_descriptors(
        self,
        integral: np.ndarray,
        img_h: int,
        img_w: int,
        kpts_raw: list[tuple[float, float, float, float, int, int]],
        angles_deg: np.ndarray,
    ) -> np.ndarray:
        """Compute 64-D L2-normalized Haar-wavelet descriptors for all keypoints."""
        n_kp = len(kpts_raw)
        if n_kp == 0:
            return np.zeros((0, 64), dtype=np.float32)

        xs = np.array([k[0] for k in kpts_raw], dtype=np.float64)[:, None]
        ys = np.array([k[1] for k in kpts_raw], dtype=np.float64)[:, None]
        sigmas = np.array([k[2] for k in kpts_raw], dtype=np.float64)[:, None]

        thetas = np.deg2rad(angles_deg)[:, None]
        if self.upright:
            px = np.rint(xs + sigmas * self._desc_u[None, :]).astype(np.int32)
            py = np.rint(ys + sigmas * self._desc_v[None, :]).astype(np.int32)
        else:
            cos_t = np.cos(thetas)
            sin_t = np.sin(thetas)
            # Rotate 20x20 local sample coordinates (400 pts) into image space
            u = sigmas * self._desc_u[None, :]
            v = sigmas * self._desc_v[None, :]
            px = np.rint(xs + (u * cos_t - v * sin_t)).astype(np.int32)
            py = np.rint(ys + (u * sin_t + v * cos_t)).astype(np.int32)

        # Haar wavelet size = 2s => half-radius r = max(1, round(s))
        radii = np.maximum(1, np.rint(sigmas)).astype(np.int32)
        dx = _clamp_box_sum(integral, py - radii, px + 1, py + radii, px + radii, img_h, img_w) - _clamp_box_sum(
            integral, py - radii, px - radii, py + radii, px - 1, img_h, img_w
        )
        dy = _clamp_box_sum(integral, py + 1, px - radii, py + radii, px + radii, img_h, img_w) - _clamp_box_sum(
            integral, py - radii, px - radii, py - 1, px + radii, img_h, img_w
        )

        # Mask out border-clipped wavelet evaluations
        in_bounds = (
            (px - radii >= 0)
            & (px + radii < img_w)
            & (py - radii >= 0)
            & (py + radii < img_h)
        )
        dx = np.where(in_bounds, dx, 0.0)
        dy = np.where(in_bounds, dy, 0.0)

        if self.upright:
            du, dv = dx, dy
        else:
            # Project image-axis wavelets onto oriented keypoint axes (u_hat, v_hat)
            du = dx * cos_t + dy * sin_t
            dv = -dx * sin_t + dy * cos_t

        w = self._desc_gauss[None, :]
        w_du = du * w
        w_dv = dv * w
        w_adu = np.abs(du) * w
        w_adv = np.abs(dv) * w

        # Accumulate into 16 sub-regions (4x4 of 5x5) x 4 components = 64-D vector
        desc = np.stack(
            [
                (du * w).reshape(n_kp, 4, 5, 4, 5).sum(axis=(2, 4)),
                (dv * w).reshape(n_kp, 4, 5, 4, 5).sum(axis=(2, 4)),
                (np.abs(du) * w).reshape(n_kp, 4, 5, 4, 5).sum(axis=(2, 4)),
                (np.abs(dv) * w).reshape(n_kp, 4, 5, 4, 5).sum(axis=(2, 4)),
            ],
            axis=-1,
        )

        flat_desc = desc.reshape(n_kp, 64)
        norms = np.linalg.norm(flat_desc, axis=1, keepdims=True)
        flat_desc = np.divide(flat_desc, np.maximum(norms, 1e-12))
        return flat_desc.astype(np.float32)

    def detectAndCompute(
        self,
        image: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> tuple[list[cv2.KeyPoint], np.ndarray]:
        """Detect SURF/U-SURF keypoints and compute 64-D Haar-wavelet descriptors."""
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        img_h, img_w = gray.shape

        t0 = time.perf_counter()
        integral = cv2.integral(gray, sdepth=cv2.CV_64F)
        t1 = time.perf_counter()

        kpts_raw: list[tuple[float, float, float, float, int, int]] = []
        for octave in range(self.nOctaves):
            kpts_raw.extend(self._detect_octave_extrema(integral, img_h, img_w, octave))

        if mask is not None:
            kpts_raw = [
                k for k in kpts_raw if mask[int(round(k[1])), int(round(k[0]))] > 0
            ]

        # Sort descending by Fast-Hessian response
        kpts_raw.sort(key=lambda item: item[3], reverse=True)
        if self.maxKeypoints is not None and len(kpts_raw) > self.maxKeypoints:
            kpts_raw = kpts_raw[: self.maxKeypoints]
        t2 = time.perf_counter()

        angles_deg = self._compute_orientations(integral, img_h, img_w, kpts_raw)
        t3 = time.perf_counter()
        descriptors = self._compute_descriptors(integral, img_h, img_w, kpts_raw, angles_deg)
        t4 = time.perf_counter()

        self.last_stage_timings_ms = {
            "integral_ms": (t1 - t0) * 1000.0,
            "hessian_detect_ms": (t2 - t1) * 1000.0,
            "orientation_ms": (t3 - t2) * 1000.0,
            "descriptor_ms": (t4 - t3) * 1000.0,
            "total_ms": (t4 - t0) * 1000.0,
        }

        keypoints = [
            cv2.KeyPoint(
                x=float(x),
                y=float(y),
                size=float(sigma * 10.0),
                angle=float(ang),
                response=float(resp),
                octave=int(oct_idx),
                class_id=int(lap_sign),
            )
            for (x, y, sigma, resp, oct_idx, lap_sign), ang in zip(kpts_raw, angles_deg.tolist())
        ]
        return keypoints, descriptors
