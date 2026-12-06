"""
CSST106 - Laboratory Activity 7: Segmentation Techniques
Implements and compares:
1. Thresholding Segmentation (Global Otsu's Method & Adaptive Thresholding)
2. Region-Based Segmentation (Region Growing & Watershed Algorithm)
3. Edge-Based Segmentation (Canny Edge Detection & Closed Contour Extraction)
4. Semantic Segmentation (Pre-trained DeepLabV3-ResNet50)
"""

import os
from collections import deque
import time
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torchvision.transforms as T
from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def compute_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute Intersection over Union (IoU) between two binary masks."""
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)
    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    return float(intersection) / float(union)


def create_thresholding_image():
    """Create a grayscale image with non-uniform illumination and ground truth."""
    h, w = 360, 480
    # Non-uniform illumination gradient from left (dark) to right (bright)
    x = np.linspace(40, 200, w, dtype=np.float32)
    bg = np.tile(x, (h, 1))
    gt = np.zeros((h, w), dtype=np.uint8)

    img = bg.copy()
    # Add foreground objects (brighter than local background)
    cv2.circle(img, (110, 120), 45, 220, -1)
    cv2.circle(gt, (110, 120), 45, 255, -1)

    cv2.rectangle(img, (210, 70), (310, 170), 235, -1)
    cv2.rectangle(gt, (210, 70), (310, 170), 255, -1)

    cv2.ellipse(img, (380, 240), (55, 35), 25, 0, 360, 245, -1)
    cv2.ellipse(gt, (380, 240), (55, 35), 25, 0, 360, 255, -1)

    cv2.circle(img, (140, 265), 38, 160, -1)
    cv2.circle(gt, (140, 265), 38, 255, -1)

    # Add mild Gaussian noise
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 6, (h, w)).astype(np.float32)
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    return img, gt


def run_thresholding(img: np.ndarray, gt: np.ndarray):
    """Apply Otsu's global thresholding and adaptive Gaussian thresholding."""
    t0 = time.perf_counter()
    _, otsu = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t_otsu = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    adaptive = cv2.adaptiveThreshold(
        img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, -10
    )
    # Clean small speckles
    kernel = np.ones((3, 3), np.uint8)
    adaptive_clean = cv2.morphologyEx(adaptive, cv2.MORPH_OPEN, kernel)
    t_adapt = (time.perf_counter() - t0) * 1000

    iou_otsu = compute_iou(otsu, gt)
    iou_adapt = compute_iou(adaptive_clean, gt)

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    titles = [
        "Input (Non-Uniform Light)",
        f"Ground Truth",
        f"Otsu Global (IoU={iou_otsu:.3f})",
        f"Adaptive Gaussian (IoU={iou_adapt:.3f})",
    ]
    for ax, im, title in zip(axes, [img, gt, otsu, adaptive_clean], titles):
        ax.imshow(im, cmap="gray")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "01_thresholding_comparison.png")
    plt.savefig(out_path, dpi=150)
    plt.close()

    return {
        "otsu_iou": iou_otsu,
        "adaptive_iou": iou_adapt,
        "otsu_ms": t_otsu,
        "adaptive_ms": t_adapt,
        "out_path": out_path,
    }


def region_growing(img: np.ndarray, seeds: list, threshold: int = 18) -> np.ndarray:
    """BFS-based region growing from seed points using intensity similarity."""
    h, w = img.shape
    mask = np.zeros((h, w), dtype=np.uint8)
    visited = np.zeros((h, w), dtype=bool)
    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    for sy, sx in seeds:
        if visited[sy, sx]:
            continue
        seed_val = float(img[sy, sx])
        q = deque([(sy, sx)])
        visited[sy, sx] = True
        while q:
            y, x = q.popleft()
            mask[y, x] = 255
            for dy, dx in neighbors:
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx]:
                    if abs(float(img[ny, nx]) - seed_val) <= threshold:
                        visited[ny, nx] = True
                        q.append((ny, nx))
    return mask


def create_touching_objects_image():
    """Create a color/grayscale image with touching circular objects for watershed."""
    h, w = 360, 480
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (30, 30, 35)
    gt = np.zeros((h, w), dtype=np.uint8)

    centers = [(150, 150, 52), (225, 165, 48), (185, 235, 50), (350, 180, 55), (410, 235, 45)]
    seeds = []
    for cx, cy, r in centers:
        cv2.circle(img, (cx, cy), r, (210, 215, 225), -1)
        cv2.circle(gt, (cx, cy), r, 255, -1)
        seeds.append((cy, cx))

    rng = np.random.default_rng(7)
    noise = rng.normal(0, 5, img.shape).astype(np.float32)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img, gt, seeds


def run_region_based(img_bgr: np.ndarray, gt: np.ndarray, seeds: list):
    """Run Region Growing and Watershed segmentation."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 1. Region Growing
    t0 = time.perf_counter()
    rg_mask = region_growing(gray, seeds, threshold=25)
    t_rg = (time.perf_counter() - t0) * 1000
    iou_rg = compute_iou(rg_mask, gt)

    # 2. Watershed
    t0 = time.perf_counter()
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)

    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist_transform, 0.45 * dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)

    num_labels, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    ws_vis = img_bgr.copy()
    markers = cv2.watershed(ws_vis, markers)
    ws_vis[markers == -1] = [0, 0, 255]  # Red boundaries
    ws_mask = np.where(markers > 1, 255, 0).astype(np.uint8)
    t_ws = (time.perf_counter() - t0) * 1000
    iou_ws = compute_iou(ws_mask, gt)

    # Plot
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    axes[0].imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    for sy, sx in seeds:
        axes[0].plot(sx, sy, "r*", markersize=8)
    axes[0].set_title("Input + Seeds", fontsize=10)

    axes[1].imshow(rg_mask, cmap="gray")
    axes[1].set_title(f"Region Growing (IoU={iou_rg:.3f})", fontsize=10)

    axes[2].imshow(dist_transform, cmap="jet")
    axes[2].set_title("Distance Transform", fontsize=10)

    axes[3].imshow(cv2.cvtColor(ws_vis, cv2.COLOR_BGR2RGB))
    axes[3].set_title(f"Watershed (IoU={iou_ws:.3f}, {num_labels-1} objs)", fontsize=10)

    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "02_region_based_segmentation.png")
    plt.savefig(out_path, dpi=150)
    plt.close()

    return {
        "rg_iou": iou_rg,
        "ws_iou": iou_ws,
        "rg_ms": t_rg,
        "ws_ms": t_ws,
        "watershed_objects": num_labels - 1,
        "out_path": out_path,
    }


def run_edge_based(img_bgr: np.ndarray, gt: np.ndarray):
    """Apply Canny edge detection + morphological closing + contour filling."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    t0 = time.perf_counter()
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.2)
    edges = cv2.Canny(blurred, 50, 150)

    kernel = np.ones((5, 5), np.uint8)
    closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    edge_mask = np.zeros_like(gray)
    cv2.drawContours(edge_mask, contours, -1, 255, thickness=cv2.FILLED)
    t_edge = (time.perf_counter() - t0) * 1000
    iou_edge = compute_iou(edge_mask, gt)

    contour_vis = img_bgr.copy()
    cv2.drawContours(contour_vis, contours, -1, (0, 255, 0), 2)

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    axes[0].imshow(gray, cmap="gray")
    axes[0].set_title("Grayscale Input", fontsize=10)
    axes[1].imshow(edges, cmap="gray")
    axes[1].set_title("Canny Edges", fontsize=10)
    axes[2].imshow(cv2.cvtColor(contour_vis, cv2.COLOR_BGR2RGB))
    axes[2].set_title(f"Closed Contours ({len(contours)})", fontsize=10)
    axes[3].imshow(edge_mask, cmap="gray")
    axes[3].set_title(f"Edge-Based Mask (IoU={iou_edge:.3f})", fontsize=10)
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "03_edge_based_segmentation.png")
    plt.savefig(out_path, dpi=150)
    plt.close()

    return {
        "edge_iou": iou_edge,
        "edge_ms": t_edge,
        "num_contours": len(contours),
        "out_path": out_path,
    }


def run_semantic_segmentation():
    """Run pre-trained DeepLabV3-ResNet50 on a real natural scene."""
    import urllib.request
    sample_path = os.path.join(OUT_DIR, "sample_scene.jpg")
    if not os.path.exists(sample_path):
        try:
            urllib.request.urlretrieve(
                "https://raw.githubusercontent.com/pytorch/hub/master/images/deeplab1.png",
                sample_path,
            )
        except Exception:
            pass

    if os.path.exists(sample_path):
        pil_img = Image.open(sample_path).convert("RGB")
        scene = np.array(pil_img)
        h, w = scene.shape[:2]
    else:
        h, w = 360, 480
        scene = np.zeros((h, w, 3), dtype=np.uint8)
        scene[:200, :] = (135, 206, 235)
        scene[200:, :] = (85, 130, 75)
        pil_img = Image.fromarray(scene)

    t0 = time.perf_counter()
    weights = DeepLabV3_ResNet50_Weights.DEFAULT
    model = deeplabv3_resnet50(weights=weights)
    model.eval()
    preprocess = weights.transforms()
    input_tensor = preprocess(pil_img).unsqueeze(0)

    with torch.no_grad():
        output = model(input_tensor)["out"][0]
    pred_classes = output.argmax(0).byte().cpu().numpy()
    t_sem = (time.perf_counter() - t0) * 1000

    # Resize pred_classes to original scene size
    pred_resized = cv2.resize(pred_classes, (w, h), interpolation=cv2.INTER_NEAREST)
    unique_classes = np.unique(pred_resized)
    categories = weights.meta["categories"]
    detected_names = [categories[c] for c in unique_classes if c < len(categories)]

    # Colorize segmentation map
    rng = np.random.default_rng(123)
    palette = rng.integers(0, 255, size=(len(categories), 3), dtype=np.uint8)
    palette[0] = [0, 0, 0]  # background
    color_mask = palette[pred_resized]
    overlay = cv2.addWeighted(scene, 0.5, color_mask, 0.5, 0)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].imshow(scene)
    axes[0].set_title("Input Scene", fontsize=10)
    axes[1].imshow(color_mask)
    axes[1].set_title(f"DeepLabV3 Semantic Map\nClasses: {', '.join(detected_names)}", fontsize=9)
    axes[2].imshow(overlay)
    axes[2].set_title(f"Overlay ({t_sem:.0f} ms)", fontsize=10)
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "04_semantic_segmentation_deeplabv3.png")
    plt.savefig(out_path, dpi=150)
    plt.close()

    return {
        "semantic_ms": t_sem,
        "detected_classes": detected_names,
        "out_path": out_path,
    }


def main():
    print("=== CSST106 Activity 7: Segmentation Techniques ===")
    img_thresh, gt_thresh = create_thresholding_image()
    res_thresh = run_thresholding(img_thresh, gt_thresh)
    print(f"[1] Thresholding: Otsu IoU={res_thresh['otsu_iou']:.3f} ({res_thresh['otsu_ms']:.2f} ms), "
          f"Adaptive IoU={res_thresh['adaptive_iou']:.3f} ({res_thresh['adaptive_ms']:.2f} ms)")

    img_reg, gt_reg, seeds = create_touching_objects_image()
    res_reg = run_region_based(img_reg, gt_reg, seeds)
    print(f"[2] Region-Based: Region Growing IoU={res_reg['rg_iou']:.3f} ({res_reg['rg_ms']:.2f} ms), "
          f"Watershed IoU={res_reg['ws_iou']:.3f} ({res_reg['ws_ms']:.2f} ms, {res_reg['watershed_objects']} objects)")

    res_edge = run_edge_based(img_reg, gt_reg)
    print(f"[3] Edge-Based: Canny+Contours IoU={res_edge['edge_iou']:.3f} ({res_edge['edge_ms']:.2f} ms, "
          f"{res_edge['num_contours']} contours)")

    res_sem = run_semantic_segmentation()
    print(f"[4] Semantic (DeepLabV3): {res_sem['semantic_ms']:.1f} ms, classes={res_sem['detected_classes']}")
    print("All outputs saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
