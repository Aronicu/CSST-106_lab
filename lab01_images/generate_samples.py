"""Generate high-resolution sample color and grayscale images for CSST106 Lab 01."""

from pathlib import Path
import cv2
import numpy as np


def create_tabletop_scene(width: int = 1200, height: int = 800) -> np.ndarray:
    """Create a 3D-shaded studio tabletop still-life scene in BGR format."""
    y_grid, x_grid = np.mgrid[0:height, 0:width].astype(np.float32)

    horizon_y = int(height * 0.50)
    img = np.zeros((height, width, 3), dtype=np.float32)

    # Soft studio wall gradient (warm cream-gray with subtle spotlight)
    wall_dist = np.sqrt(((x_grid - width * 0.48) / (width * 0.62)) ** 2 + ((y_grid - height * 0.24) / (height * 0.48)) ** 2)
    wall_shade = np.clip(1.0 - 0.26 * wall_dist, 0.70, 1.0)
    wall_bgr = np.stack([232 * wall_shade, 237 * wall_shade, 242 * wall_shade], axis=-1)

    # Warm oak wood-grain tabletop with subtle grain waves and perspective darkening
    table_t = np.clip((y_grid - horizon_y) / (height - horizon_y), 0.0, 1.0)
    grain = (
        0.55 * np.sin(y_grid * 0.22 + 3.0 * np.sin(x_grid * 0.008))
        + 0.30 * np.sin(y_grid * 0.55 + x_grid * 0.004)
        + 0.15 * np.sin(y_grid * 1.15)
    )
    wood_factor = 0.92 + 0.07 * grain - 0.14 * table_t
    table_bgr = np.stack([90 * wood_factor, 136 * wood_factor, 186 * wood_factor], axis=-1)

    mask_wall = y_grid < horizon_y
    img[mask_wall] = wall_bgr[mask_wall]
    img[~mask_wall] = table_bgr[~mask_wall]

    # Subtle horizon baseboard / shadow line
    horizon_band = np.exp(-((y_grid - horizon_y) ** 2) / (2.0 * 3.0 ** 2))
    img *= (1.0 - 0.20 * horizon_band[..., None])

    # Framed minimalist Bauhaus geometric art print on the studio wall (adds sharp edges for resize/rotation)
    # Frame shadow
    cv2.rectangle(img, (128, 72), (382, 292), (165, 170, 176), -1)
    # Outer dark walnut frame
    cv2.rectangle(img, (120, 64), (374, 284), (58, 76, 102), -1)
    # White mat
    cv2.rectangle(img, (134, 78), (360, 270), (242, 244, 246), -1)
    # Inner artwork: Bauhaus shapes (deep blue, crimson, gold, teal)
    cv2.rectangle(img, (152, 96), (342, 252), (228, 224, 214), -1)
    cv2.circle(img, (220, 168), 44, (45, 62, 205), -1, lineType=cv2.LINE_AA)
    cv2.rectangle(img, (242, 130), (324, 232), (185, 110, 38), -1)
    cv2.circle(img, (282, 180), 22, (48, 198, 235), -1, lineType=cv2.LINE_AA)
    cv2.line(img, (165, 225), (330, 225), (42, 42, 46), 4, lineType=cv2.LINE_AA)

    # Subtle woven linen runner mat on the right-center tabletop
    runner_pts = np.array([[560, 425], [1075, 425], [1140, 665], [510, 665]], np.int32)
    cv2.fillPoly(img, [runner_pts], (195, 204, 212), lineType=cv2.LINE_AA)
    # Subtle cross-hatch weave lines on runner
    for k in range(0, 25):
        y_line = 432 + k * 9
        t = (y_line - 425) / 240.0
        x_l = int(560 - 50 * t)
        x_r = int(1075 + 65 * t)
        cv2.line(img, (x_l, y_line), (x_r, y_line), (182, 192, 202), 1, lineType=cv2.LINE_AA)

    def apply_soft_shadow(cx: float, cy: float, rx: float, ry: float, strength: float = 0.48):
        d2 = ((x_grid - cx) / rx) ** 2 + ((y_grid - cy) / ry) ** 2
        shadow = strength * np.exp(-2.0 * d2)
        img[:] *= (1.0 - shadow[..., None])

    def draw_shaded_sphere(
        cx: float,
        cy: float,
        rx: float,
        ry: float,
        base_bgr: tuple[float, float, float],
        spec_strength: float = 0.65,
        apple_indent: bool = False,
        lemon_tips: bool = False,
    ):
        nx = (x_grid - cx) / rx
        ny = (y_grid - cy) / ry
        if apple_indent:
            taper = 1.0 - 0.10 * ny
            nx_adj = nx / np.clip(taper, 0.75, 1.25)
            indent = 0.14 * np.exp(-((nx_adj / 0.32) ** 2)) * np.clip(-ny, 0.0, 1.0)
            r2 = nx_adj ** 2 + (ny + indent) ** 2
        elif lemon_tips:
            # Tapered lemon tips along horizontal axis
            pinch = 1.0 + 0.25 * np.exp(-((np.abs(nx) - 0.92) / 0.18) ** 2) * (ny ** 2)
            r2 = (nx * 0.94) ** 2 + (ny * pinch) ** 2
        else:
            r2 = nx ** 2 + ny ** 2

        nz = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))

        lx, ly, lz = -0.48, -0.55, 0.68
        diffuse = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
        ambient = 0.28
        rim = 0.12 * np.clip(1.0 - nz, 0.0, 1.0) ** 2
        shading = ambient + 0.78 * diffuse + rim

        hx, hy, hz = -0.26, -0.30, 0.92
        h_norm = np.sqrt(hx * hx + hy * hy + hz * hz)
        spec_dot = np.clip((nx * hx + ny * hy + nz * hz) / h_norm, 0.0, 1.0)
        specular = spec_strength * (spec_dot ** 36)

        edge = np.clip((1.0 - np.sqrt(r2)) * min(rx, ry) * 0.45, 0.0, 1.0)
        base = np.array(base_bgr, dtype=np.float32)
        shaded = base * shading[..., None] + 255.0 * specular[..., None]
        shaded = np.clip(shaded, 0.0, 255.0)
        img[:] = img * (1.0 - edge[..., None]) + shaded * edge[..., None]

    # 1. Grounded contact shadows on tabletop
    apply_soft_shadow(885, 588, 175, 42, 0.46)   # Blue ceramic bowl
    apply_soft_shadow(255, 540, 115, 28, 0.40)   # Cyan wooden cube
    apply_soft_shadow(395, 505, 85, 22, 0.36)    # Orange prism block
    apply_soft_shadow(478, 610, 120, 34, 0.52)   # Red apple
    apply_soft_shadow(688, 634, 96, 28, 0.46)    # Green lime
    apply_soft_shadow(258, 650, 102, 26, 0.46)   # Yellow lemon

    # 2. Geometric wooden blocks (back-left)
    # Cyan/Teal wooden cube sitting cleanly on tabletop (bottom y=540)
    pts_front = np.array([[160, 405], [285, 405], [285, 540], [160, 540]], np.int32)
    pts_top = np.array([[160, 405], [208, 365], [333, 365], [285, 405]], np.int32)
    pts_side = np.array([[285, 405], [333, 365], [333, 500], [285, 540]], np.int32)
    cv2.fillPoly(img, [pts_front], (195, 175, 42), lineType=cv2.LINE_AA)
    cv2.fillPoly(img, [pts_top], (232, 218, 82), lineType=cv2.LINE_AA)
    cv2.fillPoly(img, [pts_side], (145, 125, 28), lineType=cv2.LINE_AA)

    # Warm orange triangular prism resting on the table beside the cube (bottom y=505)
    pts_p_front = np.array([[325, 505], [425, 505], [375, 412]], np.int32)
    pts_p_side = np.array([[425, 505], [462, 472], [412, 382], [375, 412]], np.int32)
    cv2.fillPoly(img, [pts_p_front], (42, 145, 242), lineType=cv2.LINE_AA)
    cv2.fillPoly(img, [pts_p_side], (28, 105, 198), lineType=cv2.LINE_AA)

    # 3. Cobalt Blue Ceramic Bowl (right-back)
    bowl_cx, bowl_cy = 875, 485
    bowl_rx, bowl_ry = 170, 110
    nx_b = (x_grid - bowl_cx) / bowl_rx
    ny_b = (y_grid - bowl_cy) / bowl_ry
    bowl_mask = (nx_b ** 2 + ny_b ** 2 <= 1.0) & (y_grid >= bowl_cy - 5)
    nz_b = np.sqrt(np.clip(1.0 - nx_b ** 2 - ny_b ** 2, 0.0, 1.0))
    diff_b = np.clip(-0.45 * nx_b - 0.35 * ny_b + 0.72 * nz_b, 0.0, 1.0)
    spec_b = 0.55 * (np.clip(-0.22 * nx_b - 0.25 * ny_b + 0.94 * nz_b, 0.0, 1.0) ** 32)
    bowl_col = np.array([220.0, 88.0, 24.0], dtype=np.float32) * (0.28 + 0.80 * diff_b[..., None]) + 255.0 * spec_b[..., None]
    bowl_col = np.clip(bowl_col, 0.0, 255.0)
    img[bowl_mask] = bowl_col[bowl_mask]

    cv2.ellipse(img, (bowl_cx, bowl_cy - 5), (bowl_rx, 46), 0, 0, 360, (135, 52, 16), -1, lineType=cv2.LINE_AA)
    cv2.ellipse(img, (bowl_cx + 15, bowl_cy - 2), (bowl_rx - 18, 34), 0, 190, 350, (175, 78, 28), -1, lineType=cv2.LINE_AA)
    cv2.ellipse(img, (bowl_cx, bowl_cy - 5), (bowl_rx, 46), 0, 0, 360, (240, 135, 70), 5, lineType=cv2.LINE_AA)

    # 4. Prominent Bright Red Apple (center-left foreground)
    apple_cx, apple_cy = 468, 505
    draw_shaded_sphere(apple_cx, apple_cy, 112, 108, base_bgr=(24, 28, 218), spec_strength=0.72, apple_indent=True)
    stem_pts = np.array([[463, 407], [471, 407], [480, 360], [469, 358]], np.int32)
    cv2.fillPoly(img, [stem_pts], (42, 68, 105), lineType=cv2.LINE_AA)
    leaf_pts = np.array([[476, 380], [508, 356], [546, 361], [520, 387], [485, 387]], np.int32)
    cv2.fillPoly(img, [leaf_pts], (48, 168, 56), lineType=cv2.LINE_AA)
    cv2.line(img, (478, 381), (532, 365), (75, 205, 85), 2, lineType=cv2.LINE_AA)

    # 5. Vibrant Green Lime (right-center foreground)
    draw_shaded_sphere(678, 560, 88, 76, base_bgr=(36, 195, 42), spec_strength=0.58)
    cv2.circle(img, (758, 554), 4, (30, 118, 36), -1, lineType=cv2.LINE_AA)

    # 6. Bright Yellow Lemon (front-left)
    draw_shaded_sphere(248, 592, 95, 62, base_bgr=(28, 215, 240), spec_strength=0.60, lemon_tips=True)

    # Subtle photographic sensor grain
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 1.3, size=img.shape).astype(np.float32)
    img = np.clip(img + noise, 0.0, 255.0).astype(np.uint8)
    return img


def main() -> None:
    assets_dir = Path(__file__).resolve().parent / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    color_path = assets_dir / "sample_color.png"
    gray_path = assets_dir / "sample_grayscale.png"

    color_img = create_tabletop_scene(1200, 800)
    gray_img = cv2.cvtColor(color_img, cv2.COLOR_BGR2GRAY)

    cv2.imwrite(str(color_path), color_img)
    cv2.imwrite(str(gray_path), gray_img)
    print(f"Saved {color_path} shape={color_img.shape}")
    print(f"Saved {gray_path} shape={gray_img.shape}")


if __name__ == "__main__":
    main()
