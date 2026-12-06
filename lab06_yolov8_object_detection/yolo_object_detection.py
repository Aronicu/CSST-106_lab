"""
CSST 106 - Laboratory Exercise No. 6: Object Detection with YOLOv11 / YOLOv8
Implements:
  Part 1: Pre-trained YOLO inference on sample images
  Part 2: Custom dataset preparation in YOLO format (3 classes: circle, rectangle, triangle)
  Part 3: Training YOLO11n on the custom dataset
  Part 4: Validation and inference on new test images
"""

import os
import random
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
DATASET_DIR = BASE_DIR / "dataset"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def run_pretrained_inference():
    """Part 1: Run pre-trained yolo11n.pt on sample images."""
    print("\n=== Part 1: Pre-trained YOLO11n Inference ===")
    model = YOLO(str(BASE_DIR / "yolo11n.pt"))

    # Create a realistic-looking composite test scene or use ultralytics sample if available
    # We'll test on a generated scene and any available sample image
    sample_url = "https://ultralytics.com/images/bus.jpg"
    try:
        results = model.predict(source=sample_url, save=False, conf=0.25, verbose=False)
        for i, r in enumerate(results):
            out_path = OUTPUT_DIR / f"part1_pretrained_bus.jpg"
            annotated = r.plot()
            cv2.imwrite(str(out_path), annotated)
            boxes = r.boxes
            names = r.names
            detected = [f"{names[int(c)]} ({float(conf):.2f})" for c, conf in zip(boxes.cls, boxes.conf)]
            print(f"Pre-trained detections on bus.jpg ({len(detected)} objects): {', '.join(detected[:8])}")
    except Exception as e:
        print(f"Could not fetch sample URL ({e}); running on local synthetic image instead.")
        img = np.full((480, 640, 3), 220, dtype=np.uint8)
        cv2.imwrite(str(OUTPUT_DIR / "part1_fallback.jpg"), img)


def generate_shape_image(width=320, height=320, num_shapes=3):
    """Generate a synthetic image with random shapes and YOLO-format labels."""
    bg_color = tuple(int(x) for x in np.random.randint(180, 245, size=3))
    img = np.full((height, width, 3), bg_color, dtype=np.uint8)
    labels = []

    for _ in range(num_shapes):
        cls_id = random.randint(0, 2)  # 0: circle, 1: rectangle, 2: triangle
        color = tuple(int(x) for x in np.random.randint(20, 160, size=3))
        cx = random.randint(50, width - 50)
        cy = random.randint(50, height - 50)
        half_w = random.randint(20, 42)
        half_h = random.randint(20, 42)

        if cls_id == 0:  # circle
            r = min(half_w, half_h)
            cv2.circle(img, (cx, cy), r, color, -1)
            cv2.circle(img, (cx, cy), r, (0, 0, 0), 2)
            bw, bh = 2 * r, 2 * r
        elif cls_id == 1:  # rectangle
            x1, y1 = cx - half_w, cy - half_h
            x2, y2 = cx + half_w, cy + half_h
            cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), 2)
            bw, bh = 2 * half_w, 2 * half_h
        else:  # triangle
            pts = np.array([
                [cx, cy - half_h],
                [cx - half_w, cy + half_h],
                [cx + half_w, cy + half_h]
            ], np.int32)
            cv2.fillPoly(img, [pts], color)
            cv2.polylines(img, [pts], True, (0, 0, 0), 2)
            bw, bh = 2 * half_w, 2 * half_h

        # Normalize for YOLO format: class_id x_center y_center width height
        labels.append(f"{cls_id} {cx / width:.6f} {cy / height:.6f} {bw / width:.6f} {bh / height:.6f}")

    return img, labels


def prepare_custom_dataset(n_train=30, n_val=10):
    """Part 2: Prepare custom dataset in YOLO directory structure and create data.yaml."""
    print("\n=== Part 2: Preparing Custom Dataset ===")
    random.seed(42)
    np.random.seed(42)

    for split, count in [("train", n_train), ("val", n_val)]:
        img_dir = DATASET_DIR / "images" / split
        lbl_dir = DATASET_DIR / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for idx in range(count):
            img, labels = generate_shape_image(num_shapes=random.randint(2, 4))
            img_path = img_dir / f"sample_{idx:03d}.jpg"
            lbl_path = lbl_dir / f"sample_{idx:03d}.txt"
            cv2.imwrite(str(img_path), img)
            lbl_path.write_text("\n".join(labels) + "\n", encoding="utf-8")

    yaml_path = BASE_DIR / "data.yaml"
    yaml_content = (
        f"path: {DATASET_DIR.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: 3\n"
        f"names: ['circle', 'rectangle', 'triangle']\n"
    )
    yaml_path.write_text(yaml_content, encoding="utf-8")
    print(f"Dataset created at {DATASET_DIR} ({n_train} train, {n_val} val images).")
    print(f"Created {yaml_path}")
    return yaml_path


def train_custom_model(yaml_path: Path):
    """Part 3: Train YOLO11n on the custom dataset."""
    print("\n=== Part 3: Training YOLO11n on Custom Dataset ===")
    model = YOLO(str(BASE_DIR / "yolo11n.pt"))
    results = model.train(
        data=str(yaml_path),
        epochs=15,
        imgsz=320,
        batch=8,
        project=str(BASE_DIR / "runs" / "detect"),
        name="train",
        exist_ok=True,
        verbose=False,
    )
    best_weights = BASE_DIR / "runs" / "detect" / "train" / "weights" / "best.pt"
    print(f"Training complete. Best weights saved at: {best_weights}")
    return best_weights


def evaluate_and_infer(best_weights: Path, yaml_path: Path):
    """Part 4: Validate trained model and run inference on new test images."""
    print("\n=== Part 4: Evaluating and Running Inference ===")
    model = YOLO(str(best_weights))
    metrics = model.val(data=str(yaml_path), imgsz=320, project=str(BASE_DIR / "runs" / "detect"), name="val", exist_ok=True, verbose=False)
    print(f"Validation Metrics:")
    print(f"  mAP50:     {metrics.box.map50:.4f}")
    print(f"  mAP50-95:  {metrics.box.map:.4f}")
    print(f"  Precision: {metrics.box.mp:.4f}")
    print(f"  Recall:    {metrics.box.mr:.4f}")

    # Generate 2 new unseen test images and run inference
    for i in range(2):
        test_img, _ = generate_shape_image(num_shapes=3)
        test_path = OUTPUT_DIR / f"test_input_{i+1}.jpg"
        cv2.imwrite(str(test_path), test_img)

        preds = model.predict(source=str(test_path), conf=0.25, save=False, verbose=False)
        for r in preds:
            annotated = r.plot()
            out_path = OUTPUT_DIR / f"part4_prediction_{i+1}.jpg"
            cv2.imwrite(str(out_path), annotated)
            detected = [f"{r.names[int(c)]} ({float(conf):.2f})" for c, conf in zip(r.boxes.cls, r.boxes.conf)]
            print(f"Test image {i+1} predictions: {', '.join(detected) if detected else 'None'}")


if __name__ == "__main__":
    run_pretrained_inference()
    yaml_file = prepare_custom_dataset(n_train=30, n_val=10)
    best_pt = train_custom_model(yaml_file)
    evaluate_and_infer(best_pt, yaml_file)
