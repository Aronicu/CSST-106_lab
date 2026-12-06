"""Generate a 1200x800 high-resolution architectural/studio geometric scene for CSST106 Lab 02.

The scene (input.jpg) is engineered to clearly demonstrate every stage of the edge
detection pipeline:
  - Sharp horizontal and vertical window mullions and blocks (Sobel Gx vs. Gy)
  - Crisp diagonal roof/truss/paving lines (combined sqrt(Gx^2 + Gy^2) magnitude)
  - Smooth curved archways and 3D-shaded spheres (continuous shading gradients vs. 1-px contours)
  - High-contrast silhouettes and subtle low-contrast architectural edges (Canny hysteresis)
  - Fine fluted/louvered textures (Sobel thick ridges vs. Canny NMS thinning)
  - Realistic subtle sensor noise (Gaussian blur 3x3 denoising comparison)
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def create_architectural_scene(width: int = 1200, height: int = 800, seed: int = 106) -> np.ndarray:
    """Render a 1200x800 architectural and studio geometric scene in BGR format."""
    y_grid, x_grid = np.mgrid[0:height, 0:width].astype(np.float32)
    img = np.zeros((height, width, 3), dtype=np.float32)

    horizon_y = 560

    # 1. Studio / Sky backdrop (upper region) with soft radial studio illumination
    sky_t = np.clip(y_grid / float(horizon_y), 0.0, 1.0)
    radial = np.sqrt(((x_grid - 860.0) / 720.0) ** 2 + ((y_grid - 210.0) / 420.0) ** 2)
    glow = np.clip(1.0 - 0.22 * radial, 0.72, 1.0)
    sky_b = (212.0 - 28.0 * (1.0 - sky_t)) * glow
    sky_g = (216.0 - 22.0 * (1.0 - sky_t)) * glow
    sky_r = (218.0 - 18.0 * (1.0 - sky_t)) * glow
    sky_bgr = np.stack([sky_b, sky_g, sky_r], axis=-1)

    # 2. Architectural courtyard plaza (lower region) with subtle concrete micro-texture
    rng = np.random.default_rng(seed)
    floor_t = np.clip((y_grid - horizon_y) / float(height - horizon_y), 0.0, 1.0)
    fine_grain = (
        0.5 * np.sin(x_grid * 0.45 + y_grid * 0.20)
        + 0.5 * np.cos(x_grid * 0.18 - y_grid * 0.55)
    )
    floor_val = 152.0 - 26.0 * floor_t + 2.2 * fine_grain
    floor_bgr = np.stack([floor_val + 4.0, floor_val + 2.0, floor_val], axis=-1)

    mask_sky = y_grid < horizon_y
    img[mask_sky] = sky_bgr[mask_sky]
    img[~mask_sky] = floor_bgr[~mask_sky]

    # Perspective courtyard paving lines (diagonal + horizontal edges)
    vp_x, vp_y = 620, 480
    for gx in range(-400, 1700, 160):
        # Compute intersection with bottom edge (y=height-1) and horizon (y=horizon_y)
        t_hor = (horizon_y - vp_y) / float((height - 1) - vp_y)
        hx = int(round(vp_x + t_hor * (gx - vp_x)))
        cv2.line(img, (hx, horizon_y), (gx, height - 1), (118, 118, 120), 2, lineType=cv2.LINE_AA)

    for row_y in [580, 610, 650, 702, 765]:
        cv2.line(img, (0, row_y), (width - 1, row_y), (116, 116, 118), 2, lineType=cv2.LINE_AA)

    # Horizon separation sill
    cv2.line(img, (0, horizon_y), (width - 1, horizon_y), (92, 92, 95), 3, lineType=cv2.LINE_AA)

    # 3. Main Modernist Pavilion (left-center, x=70..710, y=95..560)
    # Soft drop shadow on plaza
    shadow_poly = np.array([[70, 560], [710, 560], [748, 594], [100, 594]], np.int32)
    cv2.fillPoly(img, [shadow_poly], (104, 105, 108), lineType=cv2.LINE_AA)

    # Main concrete facade block
    cv2.rectangle(img, (70, 115), (710, 560), (204, 206, 208), -1)
    # Top cornice / parapet (sharp horizontal lines)
    cv2.rectangle(img, (62, 96), (718, 118), (74, 78, 84), -1)
    cv2.rectangle(img, (62, 118), (718, 126), (146, 148, 152), -1)
    # Base plinth
    cv2.rectangle(img, (68, 540), (712, 560), (88, 92, 98), -1)

    # Left vertical pier with fine vertical fluted grooves (fine texture test region)
    cv2.rectangle(img, (70, 126), (122, 540), (176, 179, 184), -1)
    for fx in range(76, 120, 6):
        cv2.line(img, (fx, 134), (fx, 532), (146, 149, 154), 2, lineType=cv2.LINE_AA)
        cv2.line(img, (fx + 2, 134), (fx + 2, 532), (192, 195, 200), 1, lineType=cv2.LINE_AA)

    # Curtain-wall window bay (x=136..448, y=144..488): sharp vertical & horizontal mullions
    cv2.rectangle(img, (132, 140), (452, 492), (48, 52, 58), -1)
    # Glass gradient inside bay (diagonal reflection)
    bay_x = x_grid[144:488, 136:448]
    bay_y = y_grid[144:488, 136:448]
    glass_diag = 0.5 + 0.5 * np.sin((bay_x * 0.015) + (bay_y * 0.012))
    glass_b = 112.0 + 38.0 * glass_diag
    glass_g = 94.0 + 34.0 * glass_diag
    glass_r = 74.0 + 28.0 * glass_diag
    img[144:488, 136:448] = np.stack([glass_b, glass_g, glass_r], axis=-1)

    # Crisp diagonal reflection sheen inside the glass bay
    pts_sheen = np.array([[160, 144], [235, 144], [385, 488], [310, 488]], np.int32)
    sheen_mask = np.zeros((height, width), dtype=np.float32)
    cv2.fillPoly(sheen_mask, [pts_sheen], 1.0, lineType=cv2.LINE_AA)
    img[:] = img * (1.0 - 0.18 * sheen_mask[..., None]) + np.array([215.0, 222.0, 228.0]) * (0.18 * sheen_mask[..., None])

    # Vertical mullions (4 panes wide -> 3 interior vertical bars + borders)
    for vx in [136, 214, 292, 370, 444]:
        cv2.rectangle(img, (vx, 144), (vx + 6, 488), (34, 38, 44), -1)
    # Horizontal mullions (4 panes tall -> 3 interior horizontal bars + borders)
    for hy in [144, 230, 316, 402, 482]:
        cv2.rectangle(img, (136, hy), (450, hy + 6), (34, 38, 44), -1)

    # Fine horizontal louver grille below window bay (x=136..448, y=500..534)
    cv2.rectangle(img, (136, 500), (448, 534), (168, 171, 176), -1)
    for ly in range(504, 533, 5):
        cv2.line(img, (140, ly), (444, ly), (72, 76, 82), 2, lineType=cv2.LINE_AA)

    # 4. Diagonal Architectural Roof / Bracing Wing & Semicircular Arch Portal (x=468..710)
    # Angled diagonal awning / pediment above the arch
    roof_tri = np.array([[468, 202], [704, 134], [704, 154], [468, 222]], np.int32)
    cv2.fillPoly(img, [roof_tri], (66, 72, 80), lineType=cv2.LINE_AA)
    # Framed diagonal cross-brace louver panel in upper-center bay (cleanly above awning)
    cv2.rectangle(img, (474, 132), (574, 166), (178, 181, 185), -1)
    cv2.rectangle(img, (474, 132), (574, 166), (72, 76, 82), 2)
    cv2.line(img, (476, 134), (572, 164), (58, 62, 68), 3, lineType=cv2.LINE_AA)
    cv2.line(img, (572, 134), (476, 164), (58, 62, 68), 3, lineType=cv2.LINE_AA)

    # Semicircular Archway Portal (center x=588, springline y=330, radius=92)
    arch_cx, arch_cy, arch_r = 588, 330, 92
    # Outer recessed stone arch ring (low-to-medium contrast)
    cv2.ellipse(img, (arch_cx, arch_cy), (arch_r + 16, arch_r + 16), 0, 180, 360, (168, 170, 174), -1, lineType=cv2.LINE_AA)
    cv2.rectangle(img, (arch_cx - arch_r - 16, arch_cy), (arch_cx + arch_r + 16, 540), (168, 170, 174), -1)

    # Deep shadowed arch opening (high contrast outer edge)
    cv2.ellipse(img, (arch_cx, arch_cy), (arch_r, arch_r), 0, 180, 360, (42, 46, 54), -1, lineType=cv2.LINE_AA)
    cv2.rectangle(img, (arch_cx - arch_r, arch_cy), (arch_cx + arch_r, 540), (42, 46, 54), -1)

    # Subtle low-contrast inner vestibule steps & doorway inside the dark arch
    cv2.ellipse(img, (arch_cx, arch_cy + 14), (arch_r - 28, arch_r - 28), 0, 180, 360, (60, 65, 74), -1, lineType=cv2.LINE_AA)
    cv2.rectangle(img, (arch_cx - (arch_r - 28), arch_cy + 14), (arch_cx + (arch_r - 28), 540), (60, 65, 74), -1)
    # Subtle stepped floor inside vestibule
    for idx, sy in enumerate([528, 516, 504]):
        tone = 74 + idx * 8
        cv2.rectangle(img, (arch_cx - arch_r + 6, sy), (arch_cx + arch_r - 6, sy + 10), (tone, tone + 2, tone + 4), -1)

    # 5. Diagonal Ramp / Staircase Structure on Right Side of Pavilion (x=710..815)
    ramp_pts = np.array([[710, 420], [825, 560], [710, 560]], np.int32)
    cv2.fillPoly(img, [ramp_pts], (158, 160, 165), lineType=cv2.LINE_AA)
    cv2.line(img, (710, 420), (825, 560), (52, 56, 62), 5, lineType=cv2.LINE_AA)
    # Handrail parallel diagonal
    cv2.line(img, (710, 392), (825, 532), (48, 52, 58), 4, lineType=cv2.LINE_AA)
    for post_t in [0.15, 0.42, 0.68, 0.94]:
        px = int(round(710 + post_t * (825 - 710)))
        py_bot = int(round(420 + post_t * (560 - 420)))
        py_top = py_bot - 28
        cv2.line(img, (px, py_top), (px, py_bot), (52, 56, 62), 3, lineType=cv2.LINE_AA)

    # 6. Studio Sculptural Pedestal & Smooth Shaded Spheres (Right Side, x=835..1145)
    # High-contrast stepped plinth
    cv2.rectangle(img, (860, 445), (1120, 560), (132, 136, 142), -1)
    cv2.rectangle(img, (852, 430), (1128, 447), (186, 189, 194), -1)
    # Low-contrast recessed panel on front of plinth (subtle edge for Canny threshold ablation)
    cv2.rectangle(img, (882, 464), (1098, 540), (144, 148, 154), -1)

    # Low-contrast architectural wall monolith behind spheres (subtle background step edge)
    cv2.rectangle(img, (970, 130), (1148, 430), (192, 195, 198), -1)
    # Subtle low-contrast horizontal band on monolith
    cv2.rectangle(img, (970, 215), (1148, 250), (180, 183, 186), -1)

    def draw_sphere(
        cx: float,
        cy: float,
        radius: float,
        base_bgr: tuple[float, float, float],
        spec_strength: float = 0.45,
        ambient: float = 0.30,
    ) -> None:
        nx = (x_grid - cx) / radius
        ny = (y_grid - cy) / radius
        r2 = nx * nx + ny * ny
        nz = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))

        lx, ly, lz = -0.50, -0.52, 0.69
        diffuse = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
        rim = 0.10 * np.clip(1.0 - nz, 0.0, 1.0) ** 2
        shading = ambient + 0.72 * diffuse + rim

        hx, hy, hz = -0.28, -0.30, 0.91
        h_norm = np.sqrt(hx * hx + hy * hy + hz * hz)
        spec_dot = np.clip((nx * hx + ny * hy + nz * hz) / h_norm, 0.0, 1.0)
        specular = spec_strength * (spec_dot ** 32)

        alpha = np.clip((1.0 - np.sqrt(r2)) * radius * 0.55, 0.0, 1.0)
        base = np.array(base_bgr, dtype=np.float32)
        shaded = np.clip(base * shading[..., None] + 255.0 * specular[..., None], 0.0, 255.0)
        img[:] = img * (1.0 - alpha[..., None]) + shaded * alpha[..., None]

    # Contact shadows under spheres
    for scx, scy, srx, sry in [(948, 428, 84, 14), (1068, 428, 56, 10)]:
        d2 = ((x_grid - scx) / srx) ** 2 + ((y_grid - scy) / sry) ** 2
        sh = 0.45 * np.exp(-2.2 * d2)
        img[:] *= 1.0 - sh[..., None]

    # Large High-Contrast Dark Slate Sphere (x=945, y=354, r=76)
    draw_sphere(945.0, 354.0, 76.0, base_bgr=(64.0, 58.0, 54.0), spec_strength=0.48, ambient=0.25)

    # Medium Low-Contrast Pale Plaster Sphere against light gray monolith (x=1068, y=378, r=50)
    draw_sphere(1068.0, 378.0, 50.0, base_bgr=(196.0, 198.0, 200.0), spec_strength=0.14, ambient=0.58)

    # 7. Subtle Geometric Calibration / Resolution Target Plaque (Bottom-Right Plaza)
    # Demonstrates fine high-frequency edges + diagonal lines
    cv2.rectangle(img, (935, 610), (1125, 745), (222, 224, 226), -1)
    cv2.rectangle(img, (935, 610), (1125, 745), (56, 60, 66), 3)
    # Concentric circles + crosshair + diagonal X inside plaque
    cv2.circle(img, (1000, 678), 44, (52, 56, 62), 2, lineType=cv2.LINE_AA)
    cv2.circle(img, (1000, 678), 24, (52, 56, 62), 2, lineType=cv2.LINE_AA)
    cv2.line(img, (948, 678), (1052, 678), (52, 56, 62), 2, lineType=cv2.LINE_AA)
    cv2.line(img, (1000, 626), (1000, 730), (52, 56, 62), 2, lineType=cv2.LINE_AA)
    # Fine bar pattern on right side of plaque
    for by in range(626, 732, 8):
        cv2.line(img, (1065, by), (1112, by), (52, 56, 62), 3, lineType=cv2.LINE_AA)

    # 8. Add subtle realistic sensor noise (demonstrates Gaussian blur 3x3 denoising)
    noise = rng.normal(0.0, 4.5, size=img.shape).astype(np.float32)
    img_uint8 = np.clip(img + noise, 0.0, 255.0).astype(np.uint8)
    return img_uint8


def main() -> None:
    out_path = Path(__file__).resolve().parent / "input.jpg"
    scene = create_architectural_scene(1200, 800)
    ok = cv2.imwrite(str(out_path), scene, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError(f"Failed to write {out_path}")
    print(f"Saved {out_path} | shape={scene.shape} | size={out_path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
