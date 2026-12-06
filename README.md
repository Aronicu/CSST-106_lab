# CSST106 — Perception and Computer Vision Lab

Laboratory experiments, technical reports, and static web portfolio for **CSST106 (Perception and Computer Vision)**, completed at the College of Computer Studies, Laguna State Polytechnic University (1st Semester, AY 2026–2027).

The repository follows a progressive seven-lab computer vision pipeline—from pixel-level array manipulation, Sobel/Canny edge detection, and contrast equalization to local invariant SURF features and homographies, PCA Eigenfaces facial recognition, custom YOLOv11n object detection, and classical vs. deep semantic segmentation.

---

## Laboratory Experiments

| Lab | Topic | Directory & Entry Point | Report |
| --- | --- | --- | --- |
| **Lab 01** | Introduction to Computer Vision — Image Manipulation | [`lab01_images/`](lab01_images/) (`lab01_image_operations.py`) | [Report 01](reports/CSST106_Lab_Experiment_01_Report.pdf) |
| **Lab 02** | Edge Detection Technique — Sobel & Canny | [`lab02_edge_detection/`](lab02_edge_detection/) (`edge_detection.py`) | [Report 02](reports/CSST106_Lab_Experiment_02_Report.pdf) |
| **Lab 03** | Histogram Equalization and Contrast Adjustment | [`lab03_histogram_equalization/`](lab03_histogram_equalization/) (`histogram_equalization.py`) | [Report 03](reports/CSST106_Lab_Experiment_03_Report.pdf) |
| **Lab 04** | SURF Feature Detection & Homography Matching | [`lab04_surf_feature_detection/`](lab04_surf_feature_detection/) (`surf_feature_detection.py`) | [Report 04](reports/CSST106_Lab_Experiment_04_Report.pdf) |
| **Lab 05** | Facial Recognition using PCA (Eigenfaces) | [`lab05_pca_eigenfaces/`](lab05_pca_eigenfaces/) (`pca_eigenfaces.py`) | [Report 05](reports/CSST106_Lab_Experiment_05_Report.pdf) |
| **Lab 06** | Object Detection with YOLOv11 / YOLOv8 | [`lab06_yolov8_object_detection/`](lab06_yolov8_object_detection/) (`yolo_object_detection.py`) | [Report 06](reports/CSST106_Lab_Experiment_06_Report.pdf) |
| **Lab 07** | Image Segmentation Techniques | [`lab07_segmentation/`](lab07_segmentation/) (`segmentation.py`) | [Report 07](reports/CSST106_Lab_Experiment_07_Report.pdf) |

### Summary of Experiments

1. **Lab 01 — Image Manipulation:** Explores digital images as 2D/3D `uint8` NumPy arrays, BGR/RGB/grayscale conversions, pixel inspection and modification, ROI cropping, interpolation resizing, and 90° clockwise rotation (`generate_samples.py`, `lab01_image_operations.py`).
2. **Lab 02 — Edge Detection (Sobel & Canny):** Applies 3×3 Gaussian smoothing, computes Sobel directional gradients ($G_x$, $G_y$) and gradient magnitude, and benchmarks Canny hysteresis thresholding, noise suppression, and multi-run latency (`generate_input.py`, `edge_detection.py`).
3. **Lab 03 — Histogram Equalization & Contrast Adjustment:** Computes 256-bin histograms and CDFs, compares global HE on grayscale and luminance-only YUV/HSV color spaces against naive per-channel BGR HE, and evaluates linear stretching and CLAHE under uneven illumination (`generate_samples.py`, `histogram_equalization.py`).
4. **Lab 04 — SURF Feature Detection & Homography Matching:** Probes `cv2.xfeatures2d.SURF_create` on OpenCV 5.0.0 and implements vectorized Bay et al. (2006/2008) Fast-Hessian SURF and upright U-SURF in `surf_core.py`, sweeping Hessian thresholds and benchmarking BFMatcher + RANSAC homography matching against SIFT and ORB (`generate_samples.py`, `surf_feature_detection.py`).
5. **Lab 05 — PCA Eigenfaces:** Fits leakage-free train-only randomized PCA (`n_components=150`, `whiten=True`) on the LFW dataset (1,288 portraits across 7 classes, 50×37 px), visualizes Eigenfaces and progressive $k$ reconstructions, and evaluates an RBF-kernel SVM classifier with whitening ablation (`pca_eigenfaces.py`).
6. **Lab 06 — Object Detection (YOLOv11n):** Runs pre-trained `yolo11n.pt` inference, generates a custom 3-class YOLO-format geometric dataset (`circle`, `rectangle`, `triangle`; 40 images at 320×320), and fine-tunes YOLOv11n on CPU (`yolo_object_detection.py`, `data.yaml`).
7. **Lab 07 — Image Segmentation:** Implements and benchmarks Otsu & Adaptive Gaussian thresholding, BFS Region Growing & Watershed, Canny + closed contour edge-based segmentation, and pre-trained DeepLabV3-ResNet50 semantic segmentation by IoU and runtime (`segmentation.py`).

---

## Repository Structure

```text
CSST-106_Lab/
├── docs/Activities/                # Original lab activity sheets (.docx)
├── lab01_images/                   # Lab 01 scripts, generated samples, and outputs
├── lab02_edge_detection/           # Lab 02 scripts, input scene, and outputs
├── lab03_histogram_equalization/   # Lab 03 scripts, assets, and outputs
├── lab04_surf_feature_detection/   # Lab 04 BaySURF core, scripts, assets, and outputs
├── lab05_pca_eigenfaces/           # Lab 05 PCA + SVM script and outputs
├── lab06_yolov8_object_detection/  # Lab 06 YOLO11n script, dataset, runs, and outputs
├── lab07_segmentation/             # Lab 07 segmentation script and outputs
├── portfolio/                      # Static HTML5/CSS portfolio site (zero JavaScript)
│   ├── index.html                  # Portfolio landing page
│   ├── styles.css                  # Catppuccin Mocha stylesheet
│   ├── labs/                       # Individual lab showcase pages (lab01.html–lab07.html)
│   └── assets/                     # Portfolio figures and PDF report copies
├── reports/                        # Final lab reports (.docx and .pdf) for Labs 01–07
├── LICENCE                         # The Unlicense (public domain dedication)
└── README.md                       # Project documentation
```

---

## Tech Stack

- **Runtime:** Python 3.14
- **Core Vision & Visualization:** OpenCV (`opencv-python`), NumPy, Matplotlib, Pillow
- **Machine Learning & Deep Learning:** scikit-learn (Lab 05), Ultralytics, PyTorch, TorchVision (Labs 06–07)
- **Report Generation:** `python-docx` (optional, for `build_report.py` scripts in Labs 06–07)
- **Portfolio:** Static HTML5 & CSS (Catppuccin Mocha palette, zero JavaScript)

---

## Getting Started

### 1. Clone the Repository

Binary assets (`*.docx`, `*.png`, `*.pdf`, `*.jpg`, `*.pt`) are tracked with **Git LFS** (see [`.gitattributes`](.gitattributes)). Ensure Git LFS is installed before cloning or pulling:

```bash
git lfs install
git clone https://github.com/Aronicu/CSST-106_lab.git
cd CSST-106_lab
```

### 2. Install Python Dependencies

```bash
pip install numpy opencv-python matplotlib pillow scikit-learn ultralytics torch torchvision
```

### 3. Run an Experiment

Each lab script writes its outputs (processed images, annotated figures, `results.json`, and `console_output.txt`) into its local `outputs/` directory. For example:

```bash
python lab01_images/lab01_image_operations.py
python lab02_edge_detection/edge_detection.py
python lab03_histogram_equalization/histogram_equalization.py
python lab04_surf_feature_detection/surf_feature_detection.py
python lab05_pca_eigenfaces/pca_eigenfaces.py
python lab06_yolov8_object_detection/yolo_object_detection.py
python lab07_segmentation/segmentation.py
```

*(Note: Labs 01–04 include `generate_samples.py` or `generate_input.py` if you want to regenerate their synthetic input assets, and Lab 05 downloads the LFW dataset via `scikit-learn` on first run.)*

### 4. View the Static Portfolio

Open [`portfolio/index.html`](portfolio/index.html) directly in a browser, or serve it locally:

```bash
python -m http.server 8000 --directory portfolio
```

---

## Licence

This project is released into the public domain under **The Unlicense** — see the [LICENCE](LICENCE) file for details, or visit <https://unlicense.org>.
