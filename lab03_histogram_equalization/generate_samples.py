"""Generate three deterministic 960x640 sample images for CSST106 Lab 03.

Synthesizes rich, reproducible test scenes under ``assets/`` tailored to
demonstrate every part of Histogram Equalization and Contrast Adjustment:
  1. low_contrast_gray.png (960x640, uint8 grayscale):
     Narrow mid-intensity band (~[70, 150]) featuring architectural geometry,
     fine louver/fluted details, subtle shadow/highlight structures, smooth tonal
     gradients, and mild Gaussian noise in a flat background region.
  2. low_contrast_color.png (960x640, uint8 BGR color):
     Hazy, low-contrast 3-channel color scene with distinct colored objects,
     shaded regions, and bright highlights for comparing YUV Y-channel and
     HSV V-channel equalization against naive per-channel BGR equalization.
  3. uneven_lighting_gray.png (960x640, uint8 grayscale):
     Strong left-to-right illumination gradient with a deep shadow half and a
     bright overexposed half—both containing fine geometric patterns and text—so
     global histogram equalization underperforms locally while CLAHE excels.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


WIDTH = 960
HEIGHT = 640


def _render_text_mask(
    shape: tuple[int, int],
    text: str,
    org: tuple[int, int],
    font_scale: float,
    thickness: int,
) -> np.ndarray:
    """Render anti-aliased text into a [0, 1] float32 alpha mask (CV_8U safe for OpenCV 5+)."""
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.putText(mask, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 255, thickness, cv2.LINE_AA)
    return mask.astype(np.float32) / 255.0


def create_low_contrast_gray(width: int = WIDTH, height: int = HEIGHT, seed: int = 301) -> np.ndarray:
    """Create a 960x640 low-contrast grayscale scene compressed into ~[70, 150]."""
    rng = np.random.default_rng(seed)
    y_grid, x_grid = np.mgrid[0:height, 0:width].astype(np.float32)

    # Start with a full-range studio scene in [0, 255], then softly compress into [70, 150]
    canvas = np.zeros((height, width), dtype=np.float32)

    horizon_y = 445
    # Smooth sky/backdrop gradient (upper-left region x in [20, 260], y in [20, 180] kept flat for noise ROI)
    sky_t = np.clip(y_grid / float(horizon_y), 0.0, 1.0)
    sky_val = 198.0 - 26.0 * (1.0 - sky_t)
    # Smooth radial glow on right half so upper-left stays clean and uniform
    glow_dist = np.sqrt(((x_grid - 730.0) / 360.0) ** 2 + ((y_grid - 150.0) / 230.0) ** 2)
    sky_val += 22.0 * np.clip(1.0 - glow_dist, 0.0, 1.0)

    floor_t = np.clip((y_grid - horizon_y) / float(height - horizon_y), 0.0, 1.0)
    floor_val = 132.0 - 28.0 * floor_t

    mask_sky = y_grid < horizon_y
    canvas[mask_sky] = sky_val[mask_sky]
    canvas[~mask_sky] = floor_val[~mask_sky]

    # Perspective plaza lines on floor
    vp_x, vp_y = 480, 380
    for gx in range(-280, 1320, 140):
        t_hor = (horizon_y - vp_y) / float((height - 1) - vp_y)
        hx = int(round(vp_x + t_hor * (gx - vp_x)))
        cv2.line(canvas, (hx, horizon_y), (gx, height - 1), 98.0, 2, lineType=cv2.LINE_AA)
    for ry in [468, 500, 542, 596]:
        cv2.line(canvas, (0, ry), (width - 1, ry), 96.0, 2, lineType=cv2.LINE_AA)
    cv2.line(canvas, (0, horizon_y), (width - 1, horizon_y), 76.0, 3, lineType=cv2.LINE_AA)

    # Architectural facade block (centered-left, leaving upper-left x<260, y<190 unobstructed)
    cv2.rectangle(canvas, (265, 110), (685, 445), 186.0, -1)
    cv2.rectangle(canvas, (258, 92), (692, 112), 54.0, -1)  # Cornice
    cv2.rectangle(canvas, (262, 430), (688, 445), 68.0, -1)  # Plinth

    # Fine vertical fluted grooves on left facade pier (x=270..312)
    cv2.rectangle(canvas, (270, 116), (312, 430), 160.0, -1)
    for fx in range(275, 310, 5):
        cv2.line(canvas, (fx, 124), (fx, 422), 118.0, 1, lineType=cv2.LINE_AA)
        cv2.line(canvas, (fx + 2, 124), (fx + 2, 422), 192.0, 1, lineType=cv2.LINE_AA)

    # Window grid with diagonal smooth tonal gradient inside glass
    cv2.rectangle(canvas, (324, 130), (508, 378), 38.0, -1)
    wx = x_grid[134:374, 328:504]
    wy = y_grid[134:374, 328:504]
    canvas[134:374, 328:504] = 86.0 + 48.0 * (0.5 + 0.5 * np.sin(wx * 0.02 + wy * 0.015))
    for vx in [328, 386, 444, 500]:
        cv2.rectangle(canvas, (vx, 134), (vx + 4, 374), 28.0, -1)
    for hy in [134, 214, 294, 370]:
        cv2.rectangle(canvas, (328, hy), (504, hy + 4), 28.0, -1)

    # Fine horizontal louvers below window
    cv2.rectangle(canvas, (326, 388), (506, 420), 152.0, -1)
    for ly in range(392, 419, 5):
        cv2.line(canvas, (330, ly), (502, ly), 64.0, 2, lineType=cv2.LINE_AA)

    # Semicircular archway with subtle recessed inner shadow details
    arch_cx, arch_cy, arch_r = 595, 255, 68
    cv2.ellipse(canvas, (arch_cx, arch_cy), (arch_r + 12, arch_r + 12), 0, 180, 360, 148.0, -1, lineType=cv2.LINE_AA)
    cv2.rectangle(canvas, (arch_cx - arch_r - 12, arch_cy), (arch_cx + arch_r + 12, 430), 148.0, -1)
    cv2.ellipse(canvas, (arch_cx, arch_cy), (arch_r, arch_r), 0, 180, 360, 24.0, -1, lineType=cv2.LINE_AA)
    cv2.rectangle(canvas, (arch_cx - arch_r, arch_cy), (arch_cx + arch_r, 430), 24.0, -1)
    # Subtle shadow vestibule rings/steps inside dark arch
    cv2.ellipse(canvas, (arch_cx, arch_cy + 10), (arch_r - 22, arch_r - 22), 0, 180, 360, 44.0, -1, lineType=cv2.LINE_AA)
    cv2.rectangle(canvas, (arch_cx - (arch_r - 22), arch_cy + 10), (arch_cx + (arch_r - 22), 430), 44.0, -1)
    for idx, sy in enumerate([416, 402, 388]):
        cv2.rectangle(canvas, (arch_cx - arch_r + 8, sy), (arch_cx + arch_r - 8, sy + 10), 56.0 + idx * 10.0, -1)

    # Subtle highlight calibration wedges & stepped tonal ramp on lower-left plaza
    for step in range(8):
        x0 = 42 + step * 26
        val = 36.0 + step * 28.0
        cv2.rectangle(canvas, (x0, 505), (x0 + 24, 555), val, -1)
    cv2.rectangle(canvas, (42, 505), (250, 555), 40.0, 1)

    # Smooth 3D shaded sphere on pedestal (right side, x=790, y=340)
    cv2.rectangle(canvas, (725, 392), (885, 445), 118.0, -1)
    cv2.rectangle(canvas, (718, 380), (892, 394), 178.0, -1)
    cx, cy, rad = 805.0, 316.0, 64.0
    nx = (x_grid - cx) / rad
    ny = (y_grid - cy) / rad
    r2 = nx * nx + ny * ny
    nz = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
    diffuse = np.clip(nx * (-0.50) + ny * (-0.52) + nz * 0.69, 0.0, 1.0)
    spec = 0.55 * (np.clip(nx * (-0.28) + ny * (-0.30) + nz * 0.91, 0.0, 1.0) ** 30)
    alpha = np.clip((1.0 - np.sqrt(r2)) * rad * 0.6, 0.0, 1.0)
    sphere_val = np.clip(58.0 + 145.0 * diffuse + 200.0 * spec, 0.0, 255.0)
    canvas = canvas * (1.0 - alpha) + sphere_val * alpha

    # Subtle radial calibration target & fine text on right wall
    cv2.rectangle(canvas, (735, 118), (895, 212), 205.0, -1)
    for r_ring, tone in [(34, 175.0), (24, 224.0), (14, 152.0), (6, 238.0)]:
        cv2.circle(canvas, (815, 165), r_ring, tone, -1, lineType=cv2.LINE_AA)
    text_alpha = _render_text_mask((height, width), "CSST-106", (54, 488), 0.72, 2)
    canvas = canvas * (1.0 - text_alpha) + 48.0 * text_alpha

    # Compress entire tonal range strictly into ~[70, 150]
    c_min = float(np.min(canvas))
    c_max = float(np.max(canvas))
    compressed = 72.0 + ((canvas - c_min) / max(c_max - c_min, 1e-6)) * 74.0

    # Add mild Gaussian noise across the flat background & scene (sigma=2.0 in compressed domain)
    noise = rng.normal(0.0, 1.8, size=(height, width)).astype(np.float32)
    # Keep upper-left background region extra flat (remove sky gradient inside ROI x=20..220, y=20..160)
    compressed[16:172, 16:228] = 122.0 + rng.normal(0.0, 1.8, size=(156, 212)).astype(np.float32)
    noisy = compressed + noise
    # Keep flat ROI strictly controlled so its noise floor is clean and measurable
    noisy[16:172, 16:228] = 122.0 + rng.normal(0.0, 1.8, size=(156, 212)).astype(np.float32)

    return np.clip(np.round(noisy), 70.0, 150.0).astype(np.uint8)


def create_low_contrast_color(width: int = WIDTH, height: int = HEIGHT, seed: int = 302) -> np.ndarray:
    """Create a hazy, low-contrast 960x640 BGR color scene with colored objects & highlights."""
    rng = np.random.default_rng(seed)
    y_grid, x_grid = np.mgrid[0:height, 0:width].astype(np.float32)
    scene = np.zeros((height, width, 3), dtype=np.float32)

    horizon_y = 430
    # Warm-cool atmospheric sky gradient (BGR)
    sky_t = np.clip(y_grid / float(horizon_y), 0.0, 1.0)
    sky_b = 215.0 - 38.0 * (1.0 - sky_t)
    sky_g = 190.0 - 24.0 * (1.0 - sky_t)
    sky_r = 165.0 - 15.0 * (1.0 - sky_t)
    sky_bgr = np.stack([sky_b, sky_g, sky_r], axis=-1)

    # Sunlit terracotta/sandstone plaza floor (BGR)
    floor_t = np.clip((y_grid - horizon_y) / float(height - horizon_y), 0.0, 1.0)
    floor_b = 112.0 - 24.0 * floor_t
    floor_g = 134.0 - 22.0 * floor_t
    floor_r = 158.0 - 20.0 * floor_t
    floor_bgr = np.stack([floor_b, floor_g, floor_r], axis=-1)

    mask_sky = y_grid < horizon_y
    scene[mask_sky] = sky_bgr[mask_sky]
    scene[~mask_sky] = floor_bgr[~mask_sky]

    # Bright sunlit clouds/highlight bands in upper sky
    for cx, cy, rx, ry in [(210, 105, 130, 38), (640, 88, 165, 42), (760, 125, 110, 30)]:
        d2 = ((x_grid - cx) / rx) ** 2 + ((y_grid - cy) / ry) ** 2
        cloud = np.exp(-1.8 * d2)
        scene += cloud[..., None] * np.array([42.0, 44.0, 48.0], dtype=np.float32)

    # Perspective paving lines
    vp_x, vp_y = 480, 360
    for gx in range(-240, 1260, 150):
        t_hor = (horizon_y - vp_y) / float((height - 1) - vp_y)
        hx = int(round(vp_x + t_hor * (gx - vp_x)))
        cv2.line(scene, (hx, horizon_y), (gx, height - 1), (86, 104, 124), 2, lineType=cv2.LINE_AA)
    cv2.line(scene, (0, horizon_y), (width - 1, horizon_y), (74, 88, 108), 3, lineType=cv2.LINE_AA)

    # Architectural pavilion with warm limestone walls & cool shaded portico
    # Shaded cast shadow on plaza
    shadow_poly = np.array([[100, 430], [560, 430], [600, 482], [130, 482]], np.int32)
    cv2.fillPoly(scene, [shadow_poly], (76.0, 84.0, 96.0), lineType=cv2.LINE_AA)

    # Main sandstone wall (warm beige)
    cv2.rectangle(scene, (100, 145), (560, 430), (146.0, 174.0, 196.0), -1)
    # Terracotta cornice (deep burnt orange-red)
    cv2.rectangle(scene, (92, 122), (568, 148), (52.0, 82.0, 168.0), -1)
    # Cobalt-blue glazed tile band
    cv2.rectangle(scene, (100, 154), (560, 180), (168.0, 102.0, 46.0), -1)

    # Deep shaded archway with subtle emerald/teal inner door
    cv2.ellipse(scene, (250, 290), (68, 68), 0, 180, 360, (54.0, 60.0, 68.0), -1, lineType=cv2.LINE_AA)
    cv2.rectangle(scene, (182, 290), (318, 430), (54.0, 60.0, 68.0), -1)
    cv2.ellipse(scene, (250, 298), (46, 46), 0, 180, 360, (88.0, 118.0, 52.0), -1, lineType=cv2.LINE_AA)
    cv2.rectangle(scene, (204, 298), (296, 430), (88.0, 118.0, 52.0), -1)

    # Golden-ochre banner panel & crimson emblem on right half of pavilion
    cv2.rectangle(scene, (360, 215), (518, 365), (56.0, 168.0, 216.0), -1)
    cv2.rectangle(scene, (360, 215), (518, 365), (44.0, 56.0, 74.0), 3)
    cv2.circle(scene, (439, 290), 42, (58.0, 52.0, 194.0), -1, lineType=cv2.LINE_AA)

    # Distinct colored 3D shaded spheres on right courtyard (Emerald, Crimson, Cobalt, Gold)
    def draw_color_sphere(cx: float, cy: float, rad: float, bgr: tuple[float, float, float]) -> None:
        nx = (x_grid - cx) / rad
        ny = (y_grid - cy) / rad
        r2 = nx * nx + ny * ny
        nz = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
        diffuse = np.clip(nx * (-0.48) + ny * (-0.50) + nz * 0.72, 0.0, 1.0)
        shading = 0.28 + 0.72 * diffuse
        spec = 0.45 * (np.clip(nx * (-0.28) + ny * (-0.30) + nz * 0.91, 0.0, 1.0) ** 28)
        alpha = np.clip((1.0 - np.sqrt(r2)) * rad * 0.6, 0.0, 1.0)
        base = np.array(bgr, dtype=np.float32)
        shaded = np.clip(base * shading[..., None] + 240.0 * spec[..., None], 0.0, 255.0)
        scene[:] = scene * (1.0 - alpha[..., None]) + shaded * alpha[..., None]

    # Pedestal for spheres
    cv2.rectangle(scene, (615, 370), (890, 430), (118.0, 126.0, 136.0), -1)
    cv2.rectangle(scene, (608, 356), (897, 372), (168.0, 174.0, 182.0), -1)
    # Contact shadows
    for scx, scy, srx in [(680, 355, 52), (775, 355, 42), (848, 355, 36)]:
        d2 = ((x_grid - scx) / srx) ** 2 + ((y_grid - scy) / 10.0) ** 2
        scene[:] *= 1.0 - 0.35 * np.exp(-2.0 * d2)[..., None]

    draw_color_sphere(680.0, 304.0, 52.0, (54.0, 58.0, 212.0))   # Crimson red
    draw_color_sphere(775.0, 314.0, 42.0, (68.0, 176.0, 56.0))   # Emerald green
    draw_color_sphere(848.0, 320.0, 36.0, (206.0, 114.0, 48.0))  # Cobalt blue

    # Color checker swatches in lower-left plaza
    swatches = [
        (46.0, 46.0, 198.0),    # Red
        (52.0, 164.0, 218.0),   # Yellow/Amber
        (68.0, 168.0, 62.0),    # Green
        (178.0, 152.0, 52.0),   # Cyan
        (196.0, 96.0, 50.0),    # Blue
        (164.0, 74.0, 178.0),   # Magenta
    ]
    for idx, col in enumerate(swatches):
        x0 = 64 + idx * 54
        cv2.rectangle(scene, (x0, 505), (x0 + 46, 565), col, -1)
        cv2.rectangle(scene, (x0, 505), (x0 + 46, 565), (56.0, 56.0, 56.0), 1)

    # Apply realistic atmospheric low-contrast veil (slight cool-gray haze + contrast compression)
    # Skewing channels slightly in the veil makes naive per-channel BGR HE shift white balance!
    veil = np.array([154.0, 146.0, 138.0], dtype=np.float32)
    hazy = scene * 0.38 + veil * 0.62
    hazy += rng.normal(0.0, 1.4, size=(height, width, 3)).astype(np.float32)

    return np.clip(np.round(hazy), 0.0, 255.0).astype(np.uint8)


def create_uneven_lighting_gray(width: int = WIDTH, height: int = HEIGHT, seed: int = 303) -> np.ndarray:
    """Create a 960x640 grayscale scene with dark shadow half and bright overexposed half.

    Both halves embed fine geometric patterns, architectural louvers, and text
    at subtle local contrast so global HE leaves local detail washed out or
    crushed, whereas CLAHE cleanly enhances details across both halves.
    """
    rng = np.random.default_rng(seed)
    y_grid, x_grid = np.mgrid[0:height, 0:width].astype(np.float32)

    # Strong bimodal illumination field:
    # Left half (x < 420) sits around ~28, smooth sigmoid ramp across x=480,
    # Right half (x > 540) sits around ~226.
    ramp = 1.0 / (1.0 + np.exp(-(x_grid - 480.0) / 55.0))
    vertical_shade = 0.04 * (y_grid / float(height) - 0.5) * 255.0
    base_illum = 26.0 + 202.0 * ramp - vertical_shade
    img = base_illum.copy()

    # Subtle architectural grid across the entire wall so continuity is visible
    for gx in range(40, width, 80):
        delta = 7.0 if gx < 480 else -7.0
        img[:, max(0, gx - 1) : min(width, gx + 1)] += delta
    for gy in range(40, height, 80):
        delta = np.where(x_grid[gy, :] < 480, 7.0, -7.0)
        img[gy - 1 : gy + 1, :] += delta[None, :]

    # --- LEFT HALF: Dark Shadow Zone (intensities ~[8, 55]) with rich fine details ---
    shadow_layer = np.zeros((height, width), dtype=np.float32)
    # Recessed arch portal in shadow
    cv2.ellipse(shadow_layer, (215, 220), (110, 110), 0, 180, 360, 14.0, 3, lineType=cv2.LINE_AA)
    cv2.ellipse(shadow_layer, (215, 220), (80, 80), 0, 180, 360, 10.0, 2, lineType=cv2.LINE_AA)
    cv2.rectangle(shadow_layer, (105, 220), (325, 430), 14.0, 3)
    # Fine horizontal louvers inside dark doorway
    for ly in range(236, 420, 12):
        cv2.line(shadow_layer, (124, ly), (306, ly), 12.0, 2, lineType=cv2.LINE_AA)
    # Fine concentric target & resolution bars in lower-left shadow
    for rad in [54, 40, 26, 13]:
        cv2.circle(shadow_layer, (150, 525), rad, 13.0, 2, lineType=cv2.LINE_AA)
    for idx, bx in enumerate(range(240, 390, 14)):
        h_bar = 65 if idx % 2 == 0 else 45
        cv2.rectangle(shadow_layer, (bx, 555 - h_bar), (bx + 7, 555), 14.0, -1)
    shadow_layer += 16.0 * _render_text_mask((height, width), "SHADOW ZONE", (78, 76), 0.92, 2)
    shadow_layer += 13.0 * _render_text_mask((height, width), "FINE LOUVERS & ARCH", (72, 462), 0.58, 1)

    # --- RIGHT HALF: Bright Overexposed Zone (intensities ~[195, 248]) with rich fine details ---
    bright_layer = np.zeros((height, width), dtype=np.float32)
    # Sunlit geometric facade & diagonal truss in overexposed half
    cv2.rectangle(bright_layer, (590, 120), (875, 410), -14.0, 3)
    for fx in range(608, 865, 16):
        cv2.line(bright_layer, (fx, 132), (fx, 398), -11.0, 2, lineType=cv2.LINE_AA)
    for hy in range(155, 395, 48):
        cv2.line(bright_layer, (594, hy), (871, hy), -13.0, 2, lineType=cv2.LINE_AA)
    # Diagonal cross-brace inside sunlit bay
    cv2.line(bright_layer, (595, 125), (870, 405), -14.0, 3, lineType=cv2.LINE_AA)
    cv2.line(bright_layer, (870, 125), (595, 405), -14.0, 3, lineType=cv2.LINE_AA)
    # Fine concentric rings & resolution bars in lower-right bright region
    for rad in [54, 40, 26, 13]:
        cv2.circle(bright_layer, (655, 525), rad, -13.0, 2, lineType=cv2.LINE_AA)
    for idx, bx in enumerate(range(740, 890, 14)):
        h_bar = 65 if idx % 2 == 0 else 45
        cv2.rectangle(bright_layer, (bx, 555 - h_bar), (bx + 7, 555), -14.0, -1)
    bright_layer += -16.0 * _render_text_mask((height, width), "HIGHLIGHT ZONE", (575, 76), 0.92, 2)
    bright_layer += -13.0 * _render_text_mask((height, width), "OVEREXPOSED FACADE", (598, 462), 0.58, 1)

    # --- CENTER TRANSITION BAND: Midtone calibration circles & chevron pattern ---
    mid_layer = np.zeros((height, width), dtype=np.float32)
    for cy in range(150, 560, 70):
        cv2.circle(mid_layer, (480, cy), 22, 16.0, 2, lineType=cv2.LINE_AA)
        cv2.circle(mid_layer, (480, cy), 10, -16.0, -1, lineType=cv2.LINE_AA)

    img = img + shadow_layer + bright_layer + mid_layer
    # Subtle realistic sensor noise
    img += rng.normal(0.0, 1.2, size=(height, width)).astype(np.float32)

    return np.clip(np.round(img), 4.0, 251.0).astype(np.uint8)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate CSST106 Lab 03 deterministic sample images")
    default_assets = Path(__file__).resolve().parent / "assets"
    parser.add_argument("--assets-dir", type=Path, default=default_assets, help="Output directory for sample PNGs")
    args = parser.parse_args()

    args.assets_dir.mkdir(parents=True, exist_ok=True)

    gray_low = create_low_contrast_gray()
    color_low = create_low_contrast_color()
    gray_uneven = create_uneven_lighting_gray()

    p1 = args.assets_dir / "low_contrast_gray.png"
    p2 = args.assets_dir / "low_contrast_color.png"
    p3 = args.assets_dir / "uneven_lighting_gray.png"

    cv2.imwrite(str(p1), gray_low)
    cv2.imwrite(str(p2), color_low)
    cv2.imwrite(str(p3), gray_uneven)

    print(
        f"Generated {p1.name}: shape={gray_low.shape}, dtype={gray_low.dtype}, "
        f"min={int(gray_low.min())}, max={int(gray_low.max())}, std={float(gray_low.std()):.2f}"
    )
    print(
        f"Generated {p2.name}: shape={color_low.shape}, dtype={color_low.dtype}, "
        f"min={int(color_low.min())}, max={int(color_low.max())}, std={float(color_low.std()):.2f}"
    )
    print(
        f"Generated {p3.name}: shape={gray_uneven.shape}, dtype={gray_uneven.dtype}, "
        f"min={int(gray_uneven.min())}, max={int(gray_uneven.max())}, std={float(gray_uneven.std()):.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
