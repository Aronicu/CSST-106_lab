"""Generate deterministic 800x600 multi-scale test scenes for CSST106 Lab 04.

Synthesizes three reproducible scenes under ``assets/`` tailored to evaluate
SURF, U-SURF, SIFT, and ORB feature detection, matching, and invariance:
  1. scene_base.png (800x600, uint8 grayscale):
     Rich multi-scale blob & corner structures with distinct local descriptors:
     varied-scale Gaussian blobs, architectural facade with arches/windows/pilasters,
     asymmetric circular/star emblems, multi-scale fiducial patterns, and smooth
     multi-octave textured patches. Outer margins are kept uniform so
     BORDER_REPLICATE warps introduce zero artificial boundary edges.
  2. scene_viewpoint.png (800x600, uint8 grayscale):
     Exact projective warp (~0.88x scale, mild perspective foreshortening,
     0 deg in-plane rotation) + mild illumination shift and light noise.
     Tests viewpoint/scale matching and U-SURF's advantage when rotation is absent.
  3. scene_rotated.png (800x600, uint8 grayscale):
     Exact 35 deg in-plane rotation + 0.92x scale + translation (+18, -12) px
     + light Gaussian noise. Tests rotation invariance of standard SURF/SIFT/ORB
     versus sharp degradation of upright U-SURF.
  4. ground_truth.json:
     Exact 3x3 homography matrices (H_base_to_viewpoint, H_base_to_rotated),
     warp parameters, and evaluation point sets for RMSE calculation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


WIDTH = 800
HEIGHT = 600


def _add_gaussian_blob(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    sigma_x: float,
    sigma_y: float,
    amplitude: float,
    angle_rad: float = 0.0,
) -> None:
    """Add an oriented 2D elliptical Gaussian blob to the float32 canvas."""
    h, w = canvas.shape
    radius = int(np.ceil(3.5 * max(sigma_x, sigma_y)))
    x0 = max(0, int(np.floor(cx)) - radius)
    x1 = min(w, int(np.ceil(cx)) + radius + 1)
    y0 = max(0, int(np.floor(cy)) - radius)
    y1 = min(h, int(np.ceil(cy)) + radius + 1)
    if x0 >= x1 or y0 >= y1:
        return

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx = xx - cx
    dy = yy - cy
    cos_a = float(np.cos(angle_rad))
    sin_a = float(np.sin(angle_rad))
    xr = cos_a * dx + sin_a * dy
    yr = -sin_a * dx + cos_a * dy
    blob = amplitude * np.exp(-0.5 * ((xr / sigma_x) ** 2 + (yr / sigma_y) ** 2))
    canvas[y0:y1, x0:x1] += blob


def _draw_unique_checker_patch(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    cell_size: int,
    cols: int,
    rows: int,
    seed: int,
) -> None:
    """Draw a checkerboard with unique per-cell contrast/markers so corners match uniquely."""
    rng = np.random.default_rng(seed)
    total_w = cols * cell_size
    total_h = rows * cell_size
    cv2.rectangle(canvas, (x0 - 4, y0 - 4), (x0 + total_w + 4, y0 + total_h + 4), 42.0, -1)
    for r in range(rows):
        for c in range(cols):
            cx0 = x0 + c * cell_size
            cy0 = y0 + r * cell_size
            is_bright = (r + c) % 2 == 0
            # Modulate each cell uniquely so neighboring corners have distinct descriptors
            grad = 22.0 * (c / max(cols - 1, 1)) - 14.0 * (r / max(rows - 1, 1))
            jitter = float(rng.uniform(-16.0, 16.0))
            val = (218.0 if is_bright else 46.0) + grad + jitter
            val = float(np.clip(val, 22.0, 238.0))
            cv2.rectangle(canvas, (cx0, cy0), (cx0 + cell_size - 1, cy0 + cell_size - 1), val, -1)
            # Add occasional asymmetric inner dots/rings to break translational symmetry
            if (r * 3 + c * 5) % 4 == 0:
                dot_val = 58.0 if is_bright else 210.0
                cv2.circle(
                    canvas,
                    (cx0 + cell_size // 2, cy0 + cell_size // 2),
                    max(2, cell_size // 5),
                    dot_val,
                    -1,
                    lineType=cv2.LINE_AA,
                )


def _draw_star_emblem(
    canvas: np.ndarray,
    cx: int,
    cy: int,
    outer_r: int,
    inner_r: int,
    points: int,
    rotation_deg: float,
    fg_val: float,
    bg_val: float,
) -> None:
    """Draw a crisp circular medallion with an asymmetric multi-point star."""
    cv2.circle(canvas, (cx, cy), outer_r + 10, bg_val, -1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), outer_r + 10, 32.0, 2, lineType=cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), outer_r + 3, 224.0, 2, lineType=cv2.LINE_AA)

    verts = []
    base_rad = np.deg2rad(rotation_deg)
    for i in range(2 * points):
        angle = base_rad + i * np.pi / points
        r = outer_r if i % 2 == 0 else inner_r
        verts.append([int(round(cx + r * np.cos(angle))), int(round(cy + r * np.sin(angle)))])
    pts = np.array(verts, dtype=np.int32).reshape((-1, 1, 2))
    cv2.fillPoly(canvas, [pts], fg_val, lineType=cv2.LINE_AA)

    # Asymmetric offset accent circle to ensure unambiguous orientation
    accent_ang = base_rad + 0.35
    ax = int(round(cx + 0.52 * outer_r * np.cos(accent_ang)))
    ay = int(round(cy + 0.52 * outer_r * np.sin(accent_ang)))
    cv2.circle(canvas, (ax, ay), max(3, outer_r // 6), 240.0 if fg_val < 128 else 32.0, -1, lineType=cv2.LINE_AA)


def _generate_smooth_texture(height: int, width: int, seed: int) -> np.ndarray:
    """Generate band-limited multi-octave spatial texture rich in natural blobs."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((height, width), dtype=np.float32)
    for sigma, weight in [(4.0, 0.30), (9.0, 0.42), (18.0, 0.28)]:
        noise = rng.normal(0.0, 1.0, (height, width)).astype(np.float32)
        blurred = cv2.GaussianBlur(noise, (0, 0), sigmaX=sigma, sigmaY=sigma)
        std = float(np.std(blurred)) + 1e-6
        acc += weight * (blurred / std)
    return acc


def create_scene_base(width: int = WIDTH, height: int = HEIGHT, seed: int = 401) -> np.ndarray:
    """Synthesize the 800x600 base multi-scale scene for feature detection."""
    rng = np.random.default_rng(seed)
    canvas = np.full((height, width), 128.0, dtype=np.float32)

    # Smooth low-frequency illumination field inside interior region (outer 24 px stays smooth)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    radial = np.exp(-(((xx - 400.0) / 360.0) ** 2 + ((yy - 300.0) / 260.0) ** 2))
    canvas += 26.0 * radial - 14.0 * ((xx - 400.0) / 400.0) * 0.4

    # Soft multi-octave background texture tapered to 0 near borders for clean BORDER_REPLICATE
    wx = np.clip(np.minimum(xx, width - 1 - xx) / 36.0, 0.0, 1.0)
    wy = np.clip(np.minimum(yy, height - 1 - yy) / 36.0, 0.0, 1.0)
    border_taper = wx * wy
    texture = _generate_smooth_texture(height, width, seed=seed + 10)
    canvas += border_taper * (14.0 * texture)

    # 1. Architectural Facade Complex (center-left, rich multi-scale corners & arches)
    cv2.rectangle(canvas, (92, 96), (376, 392), 188.0, -1)
    cv2.rectangle(canvas, (84, 78), (384, 98), 44.0, -1)       # Cornice
    cv2.rectangle(canvas, (88, 388), (380, 408), 58.0, -1)     # Plinth
    # Stepped pediment gable above facade
    pediment = np.array([[96, 78], [234, 42], [372, 78]], dtype=np.int32)
    cv2.fillPoly(canvas, [pediment], 156.0, lineType=cv2.LINE_AA)
    cv2.polylines(canvas, [pediment], True, 36.0, 3, lineType=cv2.LINE_AA)
    cv2.circle(canvas, (234, 64), 9, 44.0, -1, lineType=cv2.LINE_AA)

    # Varied multi-scale windows on facade (each window has distinct interior motif)
    win_specs = [
        (114, 118, 62, 76, 42.0, "cross"),
        (198, 118, 68, 76, 56.0, "diag"),
        (288, 118, 66, 76, 48.0, "ring"),
        (114, 214, 62, 64, 52.0, "bars"),
    ]
    for wx0, wy0, ww, wh, wbg, motif in win_specs:
        cv2.rectangle(canvas, (wx0 - 4, wy0 - 4), (wx0 + ww + 4, wy0 + wh + 4), 226.0, 2)
        cv2.rectangle(canvas, (wx0, wy0), (wx0 + ww, wy0 + wh), wbg, -1)
        if motif == "cross":
            cv2.line(canvas, (wx0 + ww // 2, wy0), (wx0 + ww // 2, wy0 + wh), 214.0, 3)
            cv2.line(canvas, (wx0, wy0 + wh // 2), (wx0 + ww, wy0 + wh // 2), 214.0, 3)
            cv2.circle(canvas, (wx0 + 16, wy0 + 18), 6, 232.0, -1, lineType=cv2.LINE_AA)
        elif motif == "diag":
            cv2.line(canvas, (wx0, wy0), (wx0 + ww, wy0 + wh), 220.0, 3, lineType=cv2.LINE_AA)
            cv2.circle(canvas, (wx0 + 48, wy0 + 20), 8, 200.0, -1, lineType=cv2.LINE_AA)
        elif motif == "ring":
            cv2.circle(canvas, (wx0 + ww // 2, wy0 + wh // 2), 18, 218.0, 3, lineType=cv2.LINE_AA)
            cv2.circle(canvas, (wx0 + ww // 2, wy0 + wh // 2), 7, 236.0, -1, lineType=cv2.LINE_AA)
        elif motif == "bars":
            for by in range(wy0 + 12, wy0 + wh - 6, 14):
                cv2.rectangle(canvas, (wx0 + 8, by), (wx0 + ww - 8, by + 5), 210.0, -1)

    # Semicircular colonnade archway on lower-right of facade
    arch_cx, arch_cy, arch_r = 274, 272, 46
    cv2.ellipse(canvas, (arch_cx, arch_cy), (arch_r + 10, arch_r + 10), 0, 180, 360, 232.0, -1, lineType=cv2.LINE_AA)
    cv2.rectangle(canvas, (arch_cx - arch_r - 10, arch_cy), (arch_cx + arch_r + 10, 388), 232.0, -1)
    cv2.ellipse(canvas, (arch_cx, arch_cy), (arch_r, arch_r), 0, 180, 360, 34.0, -1, lineType=cv2.LINE_AA)
    cv2.rectangle(canvas, (arch_cx - arch_r, arch_cy), (arch_cx + arch_r, 388), 34.0, -1)
    # Keystone & steps inside arch
    cv2.circle(canvas, (arch_cx, arch_cy - arch_r + 8), 7, 220.0, -1, lineType=cv2.LINE_AA)
    for idx, sy in enumerate([342, 358, 374]):
        cv2.rectangle(canvas, (arch_cx - 32 + idx * 4, sy), (arch_cx + 32 - idx * 4, sy + 8), 96.0 + idx * 24.0, -1)

    # 2. Multi-scale Gaussian & concentric blob panel (upper-right)
    cv2.rectangle(canvas, (414, 72), (704, 266), 64.0, -1)
    cv2.rectangle(canvas, (414, 72), (704, 266), 230.0, 2)
    blob_specs = [
        (456, 114, 6.0, 6.0, 155.0, 0.0),
        (506, 110, 10.5, 8.0, 165.0, 0.4),
        (572, 116, 15.0, 15.0, 160.0, 0.0),
        (650, 118, 22.0, 14.0, 150.0, -0.5),
        (454, 184, 4.5, 4.5, 170.0, 0.0),
        (504, 194, 8.5, 12.0, -45.0, 0.7),
        (578, 202, 17.0, 11.0, 158.0, 0.9),
        (656, 206, 12.0, 12.0, 162.0, 0.0),
    ]
    for bx, by, sx, sy, amp, ang in blob_specs:
        _add_gaussian_blob(canvas, bx, by, sx, sy, amp, ang)
    # Crisp dark/light rings inside the blob panel for multi-scale response
    cv2.circle(canvas, (504, 194), 22, 222.0, 3, lineType=cv2.LINE_AA)
    cv2.circle(canvas, (656, 206), 25, 36.0, 3, lineType=cv2.LINE_AA)
    cv2.circle(canvas, (656, 206), 7, 240.0, -1, lineType=cv2.LINE_AA)

    # 3. Asymmetric Star & Concentric Emblems (mid-right & lower-left)
    _draw_star_emblem(canvas, 488, 344, outer_r=44, inner_r=19, points=7, rotation_deg=14.0, fg_val=38.0, bg_val=214.0)
    _draw_star_emblem(canvas, 650, 340, outer_r=36, inner_r=16, points=5, rotation_deg=-22.0, fg_val=228.0, bg_val=52.0)

    # 4. Unique-Contrast Checkerboard / Calibration Target (lower-left)
    _draw_unique_checker_patch(canvas, x0=98, y0=422, cell_size=20, cols=8, rows=5, seed=seed + 22)

    # 5. Multi-scale Textured Landmark & Fiducial Block (lower-right)
    cv2.rectangle(canvas, (316, 424), (710, 544), 174.0, -1)
    cv2.rectangle(canvas, (316, 424), (710, 544), 38.0, 2)
    # Textured circular patches of varying diameters
    patch_centers = [(368, 484, 34), (452, 484, 28), (532, 484, 32)]
    for idx, (px, py, pr) in enumerate(patch_centers):
        cv2.circle(canvas, (px, py), pr + 4, 42.0, -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (px, py), pr, 212.0 - idx * 24.0, -1, lineType=cv2.LINE_AA)
        # Inner asymmetric spokes & blobs
        for k in range(idx + 3):
            ang = 2.0 * np.pi * k / float(idx + 3) + 0.4 * idx
            ix = int(round(px + 0.55 * pr * np.cos(ang)))
            iy = int(round(py + 0.55 * pr * np.sin(ang)))
            cv2.circle(canvas, (ix, iy), max(3, pr // 5), 32.0 + 30.0 * (k % 2), -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (px, py), max(4, pr // 4), 40.0, -1, lineType=cv2.LINE_AA)

    # Crisp label & geometric cluster on far lower-right (CV_8U mask safe for OpenCV 5.0.0)
    cv2.rectangle(canvas, (582, 438), (696, 530), 46.0, -1)
    for txt, org, fscale, val in [("SURF", (592, 474), 0.9, 232.0), ("L04", (604, 514), 0.8, 198.0)]:
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.putText(mask, txt, org, cv2.FONT_HERSHEY_SIMPLEX, fscale, 255, 2, cv2.LINE_AA)
        alpha = mask.astype(np.float32) / 255.0
        canvas = canvas * (1.0 - alpha) + val * alpha

    # Scattered distinctive multi-scale dot-clusters in upper/mid open zones
    cluster_pts = [
        (140, 54, 7), (168, 46, 5), (326, 48, 8), (366, 62, 5),
        (398, 288, 9), (412, 326, 6), (408, 372, 11), (566, 286, 8),
        (596, 404, 7), (732, 148, 9), (740, 294, 8), (736, 434, 10),
    ]
    for idx, (cx, cy, rad) in enumerate(cluster_pts):
        outer_c = 232.0 if idx % 2 == 0 else 38.0
        inner_c = 36.0 if idx % 2 == 0 else 234.0
        cv2.circle(canvas, (cx, cy), rad + 3, outer_c, -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), max(2, rad - 2), inner_c, -1, lineType=cv2.LINE_AA)

    # Light realistic sensor grain inside interior
    canvas += border_taper * rng.normal(0.0, 1.5, (height, width)).astype(np.float32)
    return np.clip(np.rint(canvas), 0, 255).astype(np.uint8)


def create_viewpoint_scene(
    base_img: np.ndarray,
    seed: int = 402,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Apply mild perspective warp (~0.88x scale, 0 deg rotation) + mild lighting shift."""
    h, w = base_img.shape
    src_pts = np.array(
        [[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]],
        dtype=np.float32,
    )
    # Mild projective foreshortening: ~0.88x centered scale, top slightly narrower than bottom, 0 deg tilt
    dst_pts = np.array(
        [
            [64.0, 42.0],
            [w - 48.0, 38.0],
            [w - 28.0, h - 42.0],
            [42.0, h - 38.0],
        ],
        dtype=np.float32,
    )
    h_mat = cv2.getPerspectiveTransform(src_pts, dst_pts)

    warped = cv2.warpPerspective(
        base_img.astype(np.float32),
        h_mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    # Mild illumination shift + subtle shading gradient + light Gaussian noise
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    illum_grad = 10.0 * ((xx / float(w)) - 0.5) - 6.0 * ((yy / float(h)) - 0.5)
    noise = rng.normal(0.0, 2.0, (h, w)).astype(np.float32)
    out = np.clip(np.rint(warped * 1.04 + 6.0 + illum_grad + noise), 0, 255).astype(np.uint8)

    params = {
        "rotation_deg": 0.0,
        "approx_scale": 0.88,
        "src_corners_xy": src_pts.tolist(),
        "dst_corners_xy": dst_pts.tolist(),
        "illumination_gain": 1.04,
        "illumination_bias": 6.0,
        "noise_sigma": 2.0,
    }
    return out, h_mat, params


def create_rotated_scene(
    base_img: np.ndarray,
    angle_deg: float = 35.0,
    scale: float = 0.92,
    tx: float = 14.0,
    ty: float = 6.0,
    seed: int = 403,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Apply exact 35 deg in-plane rotation + 0.92x scale + translation + light noise."""
    h, w = base_img.shape
    m_2x3 = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, scale)
    m_2x3[0, 2] += tx
    m_2x3[1, 2] += ty
    h_mat = np.vstack([m_2x3, [0.0, 0.0, 1.0]])

    warped = cv2.warpPerspective(
        base_img.astype(np.float32),
        h_mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 2.0, (h, w)).astype(np.float32)
    out = np.clip(np.rint(warped + noise), 0, 255).astype(np.uint8)

    params = {
        "rotation_deg": angle_deg,
        "scale": scale,
        "translation_xy": [tx, ty],
        "center_xy": [w / 2.0, h / 2.0],
        "noise_sigma": 2.0,
    }
    return out, h_mat, params


def generate_all(assets_dir: Path) -> dict:
    """Generate all sample images and ground_truth.json into assets_dir."""
    assets_dir.mkdir(parents=True, exist_ok=True)

    scene_base = create_scene_base()
    scene_view, h_view, view_params = create_viewpoint_scene(scene_base)
    scene_rot, h_rot, rot_params = create_rotated_scene(scene_base)

    p_base = assets_dir / "scene_base.png"
    p_view = assets_dir / "scene_viewpoint.png"
    p_rot = assets_dir / "scene_rotated.png"
    p_gt = assets_dir / "ground_truth.json"

    cv2.imwrite(str(p_base), scene_base)
    cv2.imwrite(str(p_view), scene_view)
    cv2.imwrite(str(p_rot), scene_rot)

    # Evaluation ROI corners (interior active region) and grid points for ground-truth RMSE
    eval_corners = np.array(
        [[90.0, 70.0], [710.0, 70.0], [710.0, 530.0], [90.0, 530.0]],
        dtype=np.float64,
    )
    gx, gy = np.meshgrid(np.linspace(120.0, 680.0, 5), np.linspace(100.0, 500.0, 4))
    eval_grid = np.column_stack([gx.ravel(), gy.ravel()])

    gt_data = {
        "image_size": {"width": WIDTH, "height": HEIGHT},
        "eval_roi_corners_xy": eval_corners.tolist(),
        "eval_grid_points_xy": eval_grid.tolist(),
        "H_base_to_viewpoint": h_view.tolist(),
        "H_base_to_rotated": h_rot.tolist(),
        "viewpoint_params": view_params,
        "rotated_params": rot_params,
    }
    p_gt.write_text(json.dumps(gt_data, indent=2), encoding="utf-8")

    print(f"Generated {p_base.name}: {scene_base.shape[1]}x{scene_base.shape[0]} uint8")
    print(f"Generated {p_view.name}: {scene_view.shape[1]}x{scene_view.shape[0]} uint8")
    print(f"Generated {p_rot.name}: {scene_rot.shape[1]}x{scene_rot.shape[0]} uint8")
    print(f"Saved ground-truth transforms to {p_gt}")
    return gt_data


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate CSST106 Lab 04 sample scenes")
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "assets",
        help="Output directory for generated assets",
    )
    args = parser.parse_args()
    generate_all(args.assets_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
