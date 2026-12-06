"""CSST106 Lab Exercise 5: Facial Recognition using Principal Component Analysis (Eigenfaces).

Implements the complete PCA + RBF-SVM facial recognition pipeline on the Labeled
Faces in the Wild (LFW) dataset (`min_faces_per_person=70`, `resize=0.4`):
  - Task 1: Acquire LFW dataset, log shape/class distribution, 80/20 train-test split.
  - Task 2: Fit randomized PCA (n_components=150, whiten=True) on X_train only;
            fit auxiliary full-spectrum PCA on X_train for exact variance thresholds
            (80%, 90%, 95%, 99%, and k=150); run whitening & raw-pixel SVM ablation.
  - Task 3: Reshape PCA components into 2D Eigenfaces and mean face; render galleries
            (Top 12 Eigenfaces, Mean Face + First 3 vs. Last 3 Eigenfaces).
  - Task 4: Train RBF-kernel SVM (class_weight='balanced') on whitened PCA projections,
            evaluate classification report, accuracy, macro/weighted-F1, confusion matrix.
  - Post-Lab Analysis:
      * Q1: Cumulative & individual explained variance curve with k_90, k_95, k=150.
      * Q2: Visual comparison of Mean Face, First 3 Eigenfaces (PC 0-2), Last 3 (PC 147-149).
      * Q3: Empirical whitening ablation (whiten=True vs whiten=False vs Raw Pixels).
      * Q4: Programmatic extraction and visualization of misclassified test faces.
      * Follow-up Q3: Reconstruction progression across k=10, 30, 70, 150 + error map.
  - Outputs:
      * Six 200-DPI annotated Matplotlib figures in outputs/
      * Structured quantitative metrics in outputs/results.json
      * Full captured console log in outputs/console_output.txt
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

# Use non-interactive backend for headless figure export
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import sklearn  # noqa: E402
from sklearn.datasets import fetch_lfw_people  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.svm import SVC  # noqa: E402


RANDOM_STATE = 42
N_COMPONENTS = 150
MIN_FACES_PER_PERSON = 70
RESIZE_FACTOR = 0.4
TEST_SIZE = 0.2
RECON_KS = [10, 30, 70, 150]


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


def configure_matplotlib() -> None:
    """Apply clean, publication-grade Matplotlib styling."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Calibri"],
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 200,
        }
    )


def plot_gallery(
    images: np.ndarray,
    titles: list[str],
    h: int,
    w: int,
    n_row: int = 3,
    n_col: int = 4,
    suptitle: str | None = None,
    save_path: Path | None = None,
    show: bool = False,
) -> plt.Figure:
    """Helper function to plot a gallery of 2D portraits or Eigenfaces."""
    fig = plt.figure(figsize=(2.0 * n_col, 2.55 * n_row))
    fig.subplots_adjust(
        bottom=0.03,
        left=0.02,
        right=0.98,
        top=0.87 if suptitle else 0.94,
        hspace=0.38,
        wspace=0.14,
    )
    total_slots = min(n_row * n_col, len(images))
    for i in range(total_slots):
        ax = fig.add_subplot(n_row, n_col, i + 1)
        ax.imshow(images[i].reshape((h, w)), cmap=plt.cm.gray)
        ax.set_title(titles[i], fontsize=9.0, fontweight="bold", pad=5)
        ax.set_xticks(())
        ax.set_yticks(())

    if suptitle:
        fig.suptitle(suptitle, fontsize=12.0, fontweight="bold", y=0.965, color="#1B365D")

    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def short_person_name(full_name: str) -> str:
    """Shorten LFW person names for compact axis labels while keeping surname."""
    parts = full_name.strip().split()
    if len(parts) <= 1:
        return full_name
    return f"{parts[0][0]}. {' '.join(parts[1:])}"


def evaluate_svm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    label: str,
) -> dict[str, Any]:
    """Fit an RBF-kernel SVM with balanced class weights and return timing & metrics."""
    clf = SVC(kernel="rbf", class_weight="balanced", random_state=RANDOM_STATE)
    t0 = time.perf_counter()
    clf.fit(X_tr, y_tr)
    fit_time_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_pred = clf.predict(X_te)
    predict_time_s = time.perf_counter() - t1

    acc = float(accuracy_score(y_te, y_pred))
    macro_f1 = float(f1_score(y_te, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_te, y_pred, average="weighted"))

    print(
        f"  [{label}] fit={fit_time_s:.4f}s | predict={predict_time_s:.4f}s | "
        f"accuracy={acc:.4f} ({acc * 100:.2f}%) | macro_F1={macro_f1:.4f} | "
        f"weighted_F1={weighted_f1:.4f}"
    )

    return {
        "clf": clf,
        "y_pred": y_pred,
        "metrics": {
            "label": label,
            "n_features": int(X_tr.shape[1]),
            "svm_fit_time_s": round(fit_time_s, 6),
            "svm_predict_time_s": round(predict_time_s, 6),
            "accuracy": round(acc, 6),
            "macro_f1": round(macro_f1, 6),
            "weighted_f1": round(weighted_f1, 6),
        },
    }


def save_fig2_first3_vs_last3(
    mean_face: np.ndarray,
    eigenfaces: np.ndarray,
    evr: np.ndarray,
    save_path: Path,
) -> None:
    """Save Fig 2: Mean face alongside First 3 (PC 0-2) vs Last 3 (PC 147-149) Eigenfaces."""
    fig = plt.figure(figsize=(11.2, 6.2))
    gs = gridspec.GridSpec(2, 4, figure=fig, width_ratios=[1.1, 1.0, 1.0, 1.0], hspace=0.35, wspace=0.16)

    # Left column spanning both rows: dataset Mean Face
    ax_mean = fig.add_subplot(gs[:, 0])
    ax_mean.imshow(mean_face, cmap=plt.cm.gray)
    ax_mean.set_title("Mean Face\n(Training Set Average)", fontsize=10.0, fontweight="bold", color="#1B365D", pad=8)
    ax_mean.set_xticks(())
    ax_mean.set_yticks(())
    for spine in ax_mean.spines.values():
        spine.set_edgecolor("#1B365D")
        spine.set_linewidth(1.6)

    # Top row (cols 1-3): First 3 Eigenfaces (PC 0, 1, 2)
    first_indices = [0, 1, 2]
    for col_idx, pc_idx in enumerate(first_indices, start=1):
        ax = fig.add_subplot(gs[0, col_idx])
        ax.imshow(eigenfaces[pc_idx], cmap=plt.cm.gray)
        ax.set_title(
            f"Eigenface {pc_idx} (PC {pc_idx + 1})\nVar: {evr[pc_idx] * 100:.2f}%",
            fontsize=9.2,
            fontweight="bold",
            color="#1B365D",
            pad=6,
        )
        ax.set_xticks(())
        ax.set_yticks(())

    # Bottom row (cols 1-3): Last 3 Eigenfaces (PC 147, 148, 149)
    last_indices = [147, 148, 149]
    for col_idx, pc_idx in enumerate(last_indices, start=1):
        ax = fig.add_subplot(gs[1, col_idx])
        ax.imshow(eigenfaces[pc_idx], cmap=plt.cm.gray)
        ax.set_title(
            f"Eigenface {pc_idx} (PC {pc_idx + 1})\nVar: {evr[pc_idx] * 100:.3f}%",
            fontsize=9.2,
            fontweight="bold",
            color="#8B1E3F",
            pad=6,
        )
        ax.set_xticks(())
        ax.set_yticks(())

    fig.suptitle(
        "Mean Face and Global-to-Fine Feature Hierarchy: First 3 vs. Last 3 Eigenfaces",
        fontsize=12.0,
        fontweight="bold",
        color="#1B365D",
        y=0.97,
    )
    fig.text(
        0.5,
        0.015,
        "Top row captures dominant illumination gradients and gross facial geometry; "
        "bottom row encodes fine high-frequency textures and noise.",
        ha="center",
        fontsize=8.5,
        color="#4B5563",
        style="italic",
    )
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_fig3_cumulative_variance(
    full_evr: np.ndarray,
    full_cumsum: np.ndarray,
    thresholds: dict[str, int],
    var_at_150: float,
    save_path: Path,
) -> None:
    """Save Fig 3: Cumulative Explained Variance and Scree Plot with threshold markers."""
    n_total = len(full_cumsum)
    ks = np.arange(1, n_total + 1)
    k90 = thresholds["k_90"]
    k95 = thresholds["k_95"]
    k80 = thresholds["k_80"]
    k99 = thresholds["k_99"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))
    fig.subplots_adjust(wspace=0.26, top=0.84, bottom=0.14)

    # Subplot 1: Cumulative Explained Variance Curve
    ax1.plot(ks, full_cumsum * 100.0, color="#1B365D", linewidth=2.2, label="Cumulative Variance (%)")
    ax1.fill_between(ks, 0, full_cumsum * 100.0, color="#2C5282", alpha=0.10)

    # Horizontal & vertical threshold markers for 90%, 95%, and k=150
    markers = [
        (k90, full_cumsum[k90 - 1] * 100.0, "#D97706", "--", f"90% Threshold: k = {k90}"),
        (k95, full_cumsum[k95 - 1] * 100.0, "#059669", "-.", f"95% Threshold: k = {k95}"),
        (N_COMPONENTS, var_at_150 * 100.0, "#DC2626", ":", f"Selected k = {N_COMPONENTS} ({var_at_150 * 100:.2f}%)"),
    ]
    for k_val, y_val, color, ls, lbl in markers:
        ax1.axvline(k_val, color=color, linestyle=ls, linewidth=1.4, alpha=0.85)
        ax1.axhline(y_val, color=color, linestyle=ls, linewidth=1.1, alpha=0.65)
        ax1.scatter([k_val], [y_val], color=color, zorder=5, s=48, edgecolors="white", linewidth=1.0, label=lbl)

    # Clean callout annotations positioned to avoid overlaps
    ax1.annotate(
        f"k_90 = {k90}\n({full_cumsum[k90 - 1] * 100:.2f}%)",
        xy=(k90, full_cumsum[k90 - 1] * 100.0),
        xytext=(k90 + 95, 76.0),
        fontsize=8.3,
        fontweight="bold",
        color="#B45309",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFFBEB", ec="#D97706", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.1),
    )
    ax1.annotate(
        f"k = 150\n({var_at_150 * 100:.2f}%)",
        xy=(N_COMPONENTS, var_at_150 * 100.0),
        xytext=(N_COMPONENTS + 130, 88.5),
        fontsize=8.3,
        fontweight="bold",
        color="#B91C1C",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#DC2626", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.1),
    )
    ax1.annotate(
        f"k_95 = {k95}\n({full_cumsum[k95 - 1] * 100:.2f}%)",
        xy=(k95, full_cumsum[k95 - 1] * 100.0),
        xytext=(k95 + 95, 65.0),
        fontsize=8.3,
        fontweight="bold",
        color="#047857",
        bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec="#059669", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1),
    )

    # Summary stats box in lower right
    summary_text = (
        f"Exact Thresholds (Full-Spectrum PCA)\n"
        f"• 80% Variance: k = {k80}\n"
        f"• 90% Variance: k = {k90}\n"
        f"• 95% Variance: k = {k95}\n"
        f"• 99% Variance: k = {k99}\n"
        f"• Total Max PCs: {n_total}"
    )
    ax1.text(
        0.97,
        0.06,
        summary_text,
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.8,
        color="#1F2937",
        bbox=dict(boxstyle="round,pad=0.45", fc="#F8FAFC", ec="#CBD5E1", lw=0.9),
    )

    ax1.set_title("Cumulative Explained Variance vs. Number of Components", color="#1B365D")
    ax1.set_xlabel("Number of Principal Components (k)")
    ax1.set_ylabel("Cumulative Explained Variance (%)")
    ax1.set_xlim(0, n_total + 15)
    ax1.set_ylim(0, 103)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="center right", bbox_to_anchor=(0.98, 0.43), fontsize=7.6, framealpha=0.92)

    # Subplot 2: Scree Plot (Individual Variance per PC, first 150 PCs, log scale)
    k_scree = np.arange(1, N_COMPONENTS + 1)
    ax2.bar(k_scree, full_evr[:N_COMPONENTS] * 100.0, width=0.85, color="#2C5282", alpha=0.78, label="Individual PC Variance (%)")
    ax2.plot(k_scree, full_evr[:N_COMPONENTS] * 100.0, color="#1B365D", linewidth=1.2)
    ax2.axvline(k90, color="#D97706", linestyle="--", linewidth=1.3, label=f"k_90 = {k90}")
    ax2.set_yscale("log")
    ax2.set_ylim(top=float(full_evr[0] * 100.0 * 1.9))
    ax2.set_title("Scree Plot: Individual Explained Variance (PC 1 to 150, Log Scale)", color="#1B365D")
    ax2.set_xlabel("Principal Component Index (1-based)")
    ax2.set_ylabel("Individual Explained Variance Ratio (%, log scale)")
    ax2.set_xlim(0, N_COMPONENTS + 3)
    ax2.grid(True, which="both", linestyle="--", alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    # Annotate top 3 PCs on scree plot cleanly below title
    ax2.annotate(
        f"PC1: {full_evr[0] * 100:.2f}%\nPC2: {full_evr[1] * 100:.2f}%\nPC3: {full_evr[2] * 100:.2f}%",
        xy=(3, full_evr[2] * 100.0),
        xytext=(24, full_evr[0] * 45.0),
        fontsize=8.0,
        fontweight="bold",
        color="#1B365D",
        bbox=dict(boxstyle="round,pad=0.35", fc="#EFF6FF", ec="#2C5282", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#2C5282", lw=1.0),
    )

    fig.suptitle(
        "Dimensionality vs. Information Retention on LFW Training Set (X_train)",
        fontsize=12.5,
        fontweight="bold",
        color="#1B365D",
        y=0.96,
    )
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_fig4_confusion_and_whitening(
    cm: np.ndarray,
    target_names: np.ndarray,
    ablation_records: list[dict[str, Any]],
    save_path: Path,
) -> None:
    """Save Fig 4: Confusion Matrix heatmap alongside Whitening & Raw-Pixel SVM ablation."""
    fig = plt.figure(figsize=(13.2, 5.8))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.15, 1.0], wspace=0.30)

    # Left: Confusion Matrix Heatmap
    ax_cm = fig.add_subplot(gs[0, 0])
    im = ax_cm.imshow(cm, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)
    cbar.set_label("Test Sample Count", fontsize=8.5)

    short_names = [short_person_name(name) for name in target_names]
    tick_marks = np.arange(len(short_names))
    ax_cm.set_xticks(tick_marks)
    ax_cm.set_yticks(tick_marks)
    ax_cm.set_xticklabels(short_names, rotation=35, ha="right", fontsize=8.2)
    ax_cm.set_yticklabels(short_names, fontsize=8.2)

    row_sums = cm.sum(axis=1, keepdims=True)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = cm[i, j]
            pct = (count / row_sums[i, 0] * 100.0) if row_sums[i, 0] > 0 else 0.0
            txt = f"{count}\n({pct:.0f}%)" if count > 0 else "0"
            ax_cm.text(
                j,
                i,
                txt,
                ha="center",
                va="center",
                fontsize=7.3,
                fontweight="bold" if i == j else "normal",
                color="white" if count > thresh else "#1F2937",
            )

    ax_cm.set_title("Confusion Matrix: PCA(150, whiten=True) + RBF SVM", color="#1B365D", pad=10)
    ax_cm.set_xlabel("Predicted Identity")
    ax_cm.set_ylabel("True Identity")

    # Right: Whitening & Dimensionality Ablation (Accuracy, Macro-F1, and SVM Fit Time)
    ax_bar = fig.add_subplot(gs[0, 1])
    labels = ["PCA(150)\nwhiten=True", "PCA(150)\nwhiten=False", "Raw Pixels\n(All Features)"]
    accuracies = [rec["accuracy"] * 100.0 for rec in ablation_records]
    macro_f1s = [rec["macro_f1"] * 100.0 for rec in ablation_records]
    fit_times = [rec["svm_fit_time_s"] for rec in ablation_records]

    x = np.arange(len(labels))
    width = 0.34
    bars_acc = ax_bar.bar(x - width / 2, accuracies, width, label="Accuracy (%)", color="#1B365D", alpha=0.92)
    bars_f1 = ax_bar.bar(x + width / 2, macro_f1s, width, label="Macro-F1 (%)", color="#2C5282", alpha=0.72)

    for bar in bars_acc:
        h_val = bar.get_height()
        ax_bar.text(bar.get_x() + bar.get_width() / 2, h_val + 1.2, f"{h_val:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1B365D")
    for bar in bars_f1:
        h_val = bar.get_height()
        ax_bar.text(bar.get_x() + bar.get_width() / 2, h_val + 1.2, f"{h_val:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#2C5282")

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels, fontsize=8.5, fontweight="bold")
    ax_bar.set_ylabel("Classification Performance (%)")
    ax_bar.set_ylim(0, 108)
    ax_bar.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_bar.set_title("Whitening & Dimensionality Ablation (RBF SVM)", color="#1B365D", pad=10)

    # Secondary axis for SVM Fit Time (seconds)
    ax_time = ax_bar.twinx()
    ax_time.plot(x, fit_times, color="#D97706", marker="D", markersize=7, linewidth=2.0, label="SVM Fit Time (s)")
    for xi, ft in zip(x, fit_times):
        ax_time.annotate(
            f"{ft:.3f}s",
            xy=(xi, ft),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8.0,
            fontweight="bold",
            color="#B45309",
            bbox=dict(boxstyle="round,pad=0.2", fc="#FFFBEB", ec="#D97706", lw=0.7),
        )
    ax_time.set_ylabel("SVM Fit Time (seconds)", color="#B45309")
    ax_time.tick_params(axis="y", labelcolor="#B45309")
    ax_time.set_ylim(0, max(fit_times) * 1.85 + 0.05)

    # Combine legends from primary and secondary axes
    h1, l1 = ax_bar.get_legend_handles_labels()
    h2, l2 = ax_time.get_legend_handles_labels()
    ax_bar.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.8, framealpha=0.93)

    fig.suptitle(
        "Task 4 & Q3 Results: Face Recognition Confusion Matrix and Whitening Ablation",
        fontsize=12.5,
        fontweight="bold",
        color="#1B365D",
        y=0.98,
    )
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def select_representative_failures(
    failures: list[dict[str, Any]],
    max_plots: int = 12,
) -> list[dict[str, Any]]:
    """Select up to `max_plots` representative failures spanning distinct true classes."""
    if len(failures) <= max_plots:
        return failures

    selected: list[dict[str, Any]] = []
    seen_ids: set[int] = set()

    # Pass 1: pick one failure per true class (highest confidence error first)
    by_class: dict[int, list[dict[str, Any]]] = {}
    for item in failures:
        by_class.setdefault(item["true_label_id"], []).append(item)

    for cls_id in sorted(by_class):
        cls_items = sorted(by_class[cls_id], key=lambda d: d["score_gap_pred_minus_true"], reverse=True)
        chosen = cls_items[0]
        selected.append(chosen)
        seen_ids.add(chosen["test_index"])
        if len(selected) == max_plots:
            return selected

    # Pass 2: fill remaining slots alternating highest-margin errors and borderline errors
    remaining = [f for f in failures if f["test_index"] not in seen_ids]
    remaining_sorted = sorted(remaining, key=lambda d: d["score_gap_pred_minus_true"], reverse=True)
    left, right = 0, len(remaining_sorted) - 1
    take_high = True
    while len(selected) < max_plots and left <= right:
        idx = left if take_high else right
        selected.append(remaining_sorted[idx])
        if take_high:
            left += 1
        else:
            right -= 1
        take_high = not take_high

    return selected


def save_fig5_failure_analysis(
    X_test: np.ndarray,
    h: int,
    w: int,
    selected_failures: list[dict[str, Any]],
    total_failures: int,
    n_test: int,
    save_path: Path,
) -> None:
    """Save Fig 5: Grid of programmatically extracted misclassified test portraits."""
    n_show = len(selected_failures)
    if n_show == 0:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "0 Misclassified Samples (100% Accuracy)", ha="center", va="center", fontsize=12)
        ax.axis("off")
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        return

    n_col = min(4, n_show)
    n_row = int(np.ceil(n_show / n_col))
    fig = plt.figure(figsize=(2.45 * n_col, 2.85 * n_row))
    fig.subplots_adjust(bottom=0.03, left=0.02, right=0.98, top=0.86, hspace=0.45, wspace=0.16)

    for i, item in enumerate(selected_failures):
        ax = fig.add_subplot(n_row, n_col, i + 1)
        idx = item["test_index"]
        ax.imshow(X_test[idx].reshape((h, w)), cmap=plt.cm.gray)
        true_short = short_person_name(item["true_name"])
        pred_short = short_person_name(item["pred_name"])
        ax.set_title(
            f"True: {true_short}\nPred: {pred_short} (idx={idx})",
            fontsize=8.6,
            fontweight="bold",
            color="#8B1E3F",
            pad=5,
        )
        ax.set_xticks(())
        ax.set_yticks(())

    err_rate = total_failures / max(n_test, 1) * 100.0
    fig.suptitle(
        f"Programmatic Failure Analysis: {n_show} Representative Misclassified Faces "
        f"({total_failures}/{n_test} Total Errors, {err_rate:.2f}%)",
        fontsize=11.5,
        fontweight="bold",
        color="#1B365D",
        y=0.965,
    )
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_fig6_reconstruction_progression(
    X_test: np.ndarray,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    target_names: np.ndarray,
    pca: PCA,
    full_cumsum: np.ndarray,
    h: int,
    w: int,
    save_path: Path,
) -> dict[str, Any]:
    """Save Fig 6: Face reconstruction across k=10,30,70,150 vs Original + Error Map."""
    # Pick 2 informative test samples: 1 correctly classified and 1 misclassified (if available)
    correct_idx = np.where(y_pred == y_test)[0]
    wrong_idx = np.where(y_pred != y_test)[0]
    sample_indices: list[int] = []
    if len(correct_idx) > 0:
        sample_indices.append(int(correct_idx[0]))
    if len(wrong_idx) > 0:
        sample_indices.append(int(wrong_idx[0]))
    elif len(correct_idx) > 1:
        sample_indices.append(int(correct_idx[1]))

    data_range = 1.0 if float(X_test.max()) <= 1.01 else 255.0
    n_rows = len(sample_indices)
    n_cols = len(RECON_KS) + 2  # k=10, 30, 70, 150, Original, |Orig - Recon_150|

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.25 * n_cols, 2.9 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)
    fig.subplots_adjust(bottom=0.05, left=0.04, right=0.93, top=0.83, hspace=0.38, wspace=0.14)

    recon_summary: list[dict[str, Any]] = []
    last_err_im = None
    # Precompute consistent max error across shown samples for comparable heatmap scale
    all_errors = []
    recons_by_sample: list[dict[int, np.ndarray]] = []
    for idx in sample_indices:
        x_orig = X_test[idx]
        x_centered = x_orig - pca.mean_
        sample_recons: dict[int, np.ndarray] = {}
        for k in RECON_KS:
            # Project onto first k orthonormal eigenvectors and reconstruct in pixel space
            proj_k = x_centered @ pca.components_[:k].T
            recon_k = pca.mean_ + proj_k @ pca.components_[:k]
            sample_recons[k] = recon_k
        recons_by_sample.append(sample_recons)
        all_errors.append(np.abs(x_orig - sample_recons[150]))
    err_vmax = max(float(np.max(e)) for e in all_errors)

    for row_i, idx in enumerate(sample_indices):
        x_orig = X_test[idx]
        true_name = short_person_name(str(target_names[y_test[idx]]))
        pred_name = short_person_name(str(target_names[y_pred[idx]]))
        status_tag = "Correct" if y_pred[idx] == y_test[idx] else f"Misclassified -> {pred_name}"

        per_k_metrics: dict[str, Any] = {}
        for col_i, k in enumerate(RECON_KS):
            ax = axes[row_i, col_i]
            recon_k = recons_by_sample[row_i][k]
            mse = float(np.mean((x_orig - recon_k) ** 2))
            rmse = float(np.sqrt(mse))
            psnr = float(10.0 * np.log10((data_range ** 2) / max(mse, 1e-12)))
            var_pct = float(full_cumsum[k - 1] * 100.0)

            ax.imshow(np.clip(recon_k.reshape((h, w)), 0.0, data_range), cmap=plt.cm.gray, vmin=0.0, vmax=data_range)
            ax.set_title(
                f"k = {k} ({var_pct:.1f}% var)\nPSNR: {psnr:.2f} dB",
                fontsize=8.4,
                fontweight="bold",
                color="#1B365D",
                pad=4,
            )
            ax.set_xticks(())
            ax.set_yticks(())
            if col_i == 0:
                ax.set_ylabel(f"idx={idx}\n{true_name}\n({status_tag})", fontsize=8.0, fontweight="bold", color="#1F2937")

            per_k_metrics[str(k)] = {
                "variance_retained_pct": round(var_pct, 4),
                "mse": round(mse, 6),
                "rmse": round(rmse, 6),
                "psnr_db": round(psnr, 4),
            }

        # Original portrait
        ax_orig = axes[row_i, len(RECON_KS)]
        ax_orig.imshow(x_orig.reshape((h, w)), cmap=plt.cm.gray, vmin=0.0, vmax=data_range)
        ax_orig.set_title(f"Original\n({len(x_orig)} px)", fontsize=8.6, fontweight="bold", color="#047857", pad=4)
        ax_orig.set_xticks(())
        ax_orig.set_yticks(())

        # Absolute reconstruction error map at k=150
        ax_err = axes[row_i, len(RECON_KS) + 1]
        err_map = np.abs(x_orig - recons_by_sample[row_i][150]).reshape((h, w))
        last_err_im = ax_err.imshow(err_map, cmap="inferno", vmin=0.0, vmax=err_vmax)
        ax_err.set_title("|Orig - k=150|\nLost High-Freq Detail", fontsize=8.4, fontweight="bold", color="#B91C1C", pad=4)
        ax_err.set_xticks(())
        ax_err.set_yticks(())

        recon_summary.append(
            {
                "test_index": idx,
                "true_name": str(target_names[y_test[idx]]),
                "pred_name": str(target_names[y_pred[idx]]),
                "correct": bool(y_pred[idx] == y_test[idx]),
                "metrics_by_k": per_k_metrics,
            }
        )

    if last_err_im is not None:
        cbar_ax = fig.add_axes([0.945, 0.12, 0.014, 0.68])
        cbar = fig.colorbar(last_err_im, cax=cbar_ax)
        cbar.set_label("Absolute Pixel Error", fontsize=8.2)

    fig.suptitle(
        "PCA Reconstruction Progression (k = 10, 30, 70, 150) vs. Original & Lost Detail",
        fontsize=12.0,
        fontweight="bold",
        color="#1B365D",
        y=0.955,
    )
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return {"samples": recon_summary, "data_range": data_range}


def run_lab(outputs_dir: Path, show: bool = False) -> dict[str, Any]:
    """Execute the full CSST106 Lab 05 Eigenfaces pipeline and persist all artifacts."""
    configure_matplotlib()
    outputs_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("CSST106 Lab Exercise 5: Facial Recognition using PCA (Eigenfaces)")
    print("=" * 78)
    print(f"Environment: Python {sys.version.split()[0]} | NumPy {np.__version__} | "
          f"scikit-learn {sklearn.__version__} | Matplotlib {matplotlib.__version__}")

    # ------------------------------------------------------------------
    # Task 1: Data Acquisition and Preprocessing
    # ------------------------------------------------------------------
    print("\n[Task 1] Fetching LFW dataset (min_faces_per_person=70, resize=0.4)...")
    t_load0 = time.perf_counter()
    lfw_people = fetch_lfw_people(min_faces_per_person=MIN_FACES_PER_PERSON, resize=RESIZE_FACTOR)
    load_time_s = time.perf_counter() - t_load0

    n_samples, h, w = lfw_people.images.shape
    X = lfw_people.data
    y = lfw_people.target
    target_names = lfw_people.target_names
    n_classes = int(target_names.shape[0])
    n_features = int(X.shape[1])

    print(f"LFW loaded in {load_time_s:.3f}s")
    print(f"Total dataset size:")
    print(f"  n_samples:  {n_samples}")
    print(f"  n_features: {n_features} ({h}x{w} pixels)")
    print(f"  n_classes:  {n_classes}")
    print(f"  dtype / range: {X.dtype} in [{float(X.min()):.4f}, {float(X.max()):.4f}]")

    # Split 80% train / 20% test with fixed random_state=42
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    print(f"Train/Test split (80/20, random_state={RANDOM_STATE}): "
          f"X_train={X_train.shape}, X_test={X_test.shape}")

    class_distribution: list[dict[str, Any]] = []
    print("\nPer-class sample counts (Total / Train / Test):")
    for cls_id, name in enumerate(target_names):
        total_c = int(np.sum(y == cls_id))
        train_c = int(np.sum(y_train == cls_id))
        test_c = int(np.sum(y_test == cls_id))
        class_distribution.append(
            {
                "class_id": int(cls_id),
                "name": str(name),
                "total": total_c,
                "train": train_c,
                "test": test_c,
            }
        )
        print(f"  [{cls_id}] {name:<22s}: total={total_c:3d} | train={train_c:3d} | test={test_c:3d}")

    # ------------------------------------------------------------------
    # Task 2: Computing Principal Components (Fit ONLY on X_train)
    # ------------------------------------------------------------------
    print(f"\n[Task 2] Extracting top {N_COMPONENTS} eigenfaces from {X_train.shape[0]} training faces...")
    t0 = time.perf_counter()
    pca = PCA(
        n_components=N_COMPONENTS,
        svd_solver="randomized",
        whiten=True,
        random_state=RANDOM_STATE,
    ).fit(X_train)
    pca_fit_time_s = time.perf_counter() - t0
    print(f"Randomized PCA(n_components={N_COMPONENTS}, whiten=True) fit in {pca_fit_time_s:.4f}s")

    t_tr0 = time.perf_counter()
    X_train_pca = pca.transform(X_train)
    X_test_pca = pca.transform(X_test)
    pca_transform_time_s = time.perf_counter() - t_tr0
    print(f"Transformed shapes: X_train_pca={X_train_pca.shape}, X_test_pca={X_test_pca.shape} "
          f"(transform={pca_transform_time_s:.4f}s)")

    pca_150_cumsum = np.cumsum(pca.explained_variance_ratio_)
    pca_150_var_total = float(pca_150_cumsum[-1])
    print(f"Cumulative explained variance at k={N_COMPONENTS} (randomized PCA): "
          f"{pca_150_var_total:.6f} ({pca_150_var_total * 100:.2f}%)")

    # Auxiliary full-spectrum PCA on X_train for exact variance curve and thresholds
    n_full = int(min(X_train.shape))
    print(f"\nFitting auxiliary full-spectrum PCA (n_components={n_full}, svd_solver='full') on X_train...")
    t_full0 = time.perf_counter()
    pca_full = PCA(n_components=n_full, svd_solver="full", random_state=RANDOM_STATE).fit(X_train)
    pca_full_fit_time_s = time.perf_counter() - t_full0
    full_evr = pca_full.explained_variance_ratio_
    full_cumsum = np.cumsum(full_evr)

    thresholds: dict[str, int] = {}
    for pct, key in [(0.80, "k_80"), (0.90, "k_90"), (0.95, "k_95"), (0.99, "k_99")]:
        k_req = int(np.searchsorted(full_cumsum, pct, side="left") + 1)
        thresholds[key] = k_req

    full_var_at_150 = float(full_cumsum[N_COMPONENTS - 1])
    compression_ratio_150 = n_features / N_COMPONENTS
    compression_ratio_k90 = n_features / thresholds["k_90"]

    print(f"Full-spectrum PCA fit in {pca_full_fit_time_s:.4f}s")
    print(f"  k_80 (80% variance): {thresholds['k_80']} components ({full_cumsum[thresholds['k_80'] - 1] * 100:.2f}%)")
    print(f"  k_90 (90% variance): {thresholds['k_90']} components ({full_cumsum[thresholds['k_90'] - 1] * 100:.2f}%)")
    print(f"  k_95 (95% variance): {thresholds['k_95']} components ({full_cumsum[thresholds['k_95'] - 1] * 100:.2f}%)")
    print(f"  k_99 (99% variance): {thresholds['k_99']} components ({full_cumsum[thresholds['k_99'] - 1] * 100:.2f}%)")
    print(f"  k=150 (full-spectrum exact): {full_var_at_150:.6f} ({full_var_at_150 * 100:.2f}%)")
    print(f"  Compression ratio at k=150: {compression_ratio_150:.2f}x ({n_features} -> {N_COMPONENTS})")

    # ------------------------------------------------------------------
    # Task 3: Visualizing the Eigenfaces
    # ------------------------------------------------------------------
    print("\n[Task 3] Reshaping eigenfaces and mean face...")
    eigenfaces = pca.components_.reshape((N_COMPONENTS, h, w))
    mean_face = pca.mean_.reshape((h, w))
    print(f"  eigenfaces shape: {eigenfaces.shape}, mean_face shape: {mean_face.shape}")

    # ------------------------------------------------------------------
    # Task 4: Face Recognition in the Reduced Space + Whitening Ablation
    # ------------------------------------------------------------------
    print("\n[Task 4] Fitting RBF SVM on PCA(150, whiten=True) projections & running ablation...")
    res_whiten_true = evaluate_svm(
        X_train_pca, y_train, X_test_pca, y_test, "PCA(150, whiten=True) + RBF SVM"
    )
    clf = res_whiten_true["clf"]
    y_pred = res_whiten_true["y_pred"]

    report_text = classification_report(y_test, y_pred, target_names=target_names)
    report_dict = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    print("\nClassification Report (PCA 150, whiten=True + RBF SVM):")
    print(report_text)
    print("Confusion Matrix (rows=True, cols=Predicted):")
    print(cm)

    # Ablation (b): PCA(150, whiten=False) + RBF SVM
    t_nw0 = time.perf_counter()
    pca_no_whiten = PCA(
        n_components=N_COMPONENTS,
        svd_solver="randomized",
        whiten=False,
        random_state=RANDOM_STATE,
    ).fit(X_train)
    pca_nw_fit_time_s = time.perf_counter() - t_nw0
    X_train_pca_nw = pca_no_whiten.transform(X_train)
    X_test_pca_nw = pca_no_whiten.transform(X_test)
    res_whiten_false = evaluate_svm(
        X_train_pca_nw, y_train, X_test_pca_nw, y_test, "PCA(150, whiten=False) + RBF SVM"
    )

    # Ablation (c): Raw pixels (all 1850 features) + RBF SVM
    res_raw = evaluate_svm(
        X_train, y_train, X_test, y_test, f"Raw Pixels ({n_features} features) + RBF SVM"
    )

    ablation_records = [
        {**res_whiten_true["metrics"], "pca_fit_time_s": round(pca_fit_time_s, 6)},
        {**res_whiten_false["metrics"], "pca_fit_time_s": round(pca_nw_fit_time_s, 6)},
        {**res_raw["metrics"], "pca_fit_time_s": 0.0},
    ]

    # ------------------------------------------------------------------
    # Post-Lab Q4: Programmatic Failure Extraction & Margin Metadata
    # ------------------------------------------------------------------
    misclassified_indices = np.where(y_pred != y_test)[0]
    decision_scores = clf.decision_function(X_test_pca)
    failures_metadata: list[dict[str, Any]] = []
    for idx_np in misclassified_indices:
        idx = int(idx_np)
        true_id = int(y_test[idx])
        pred_id = int(y_pred[idx])
        scores = decision_scores[idx]
        sorted_order = np.argsort(scores)[::-1]
        top1_id = int(sorted_order[0])
        top2_id = int(sorted_order[1])
        top1_score = float(scores[top1_id])
        top2_score = float(scores[top2_id])
        true_score = float(scores[true_id])
        pred_score = float(scores[pred_id])

        failures_metadata.append(
            {
                "test_index": idx,
                "true_label_id": true_id,
                "true_name": str(target_names[true_id]),
                "pred_label_id": pred_id,
                "pred_name": str(target_names[pred_id]),
                "top1_score": round(top1_score, 4),
                "top2_name": str(target_names[top2_id]),
                "top2_score": round(top2_score, 4),
                "top2_margin": round(top1_score - top2_score, 4),
                "true_class_score": round(true_score, 4),
                "score_gap_pred_minus_true": round(pred_score - true_score, 4),
            }
        )

    print(f"\n[Failure Analysis] Extracted {len(failures_metadata)} misclassified samples "
          f"out of {len(y_test)} test faces ({len(failures_metadata) / len(y_test) * 100:.2f}% error):")
    for item in failures_metadata:
        print(
            f"  idx={item['test_index']:3d} | True: {item['true_name']:<20s} | "
            f"Pred: {item['pred_name']:<20s} | top2_margin={item['top2_margin']:.3f} | "
            f"gap(pred-true)={item['score_gap_pred_minus_true']:.3f}"
        )

    selected_failures = select_representative_failures(failures_metadata, max_plots=12)

    # ------------------------------------------------------------------
    # Generate 6 Publication-Quality 200-DPI PNG Figures
    # ------------------------------------------------------------------
    fig_paths = {
        "fig1_eigenfaces_top12": outputs_dir / "fig1_eigenfaces_top12.png",
        "fig2_eigenfaces_first3_vs_last3": outputs_dir / "fig2_eigenfaces_first3_vs_last3.png",
        "fig3_cumulative_variance": outputs_dir / "fig3_cumulative_variance.png",
        "fig4_confusion_and_whitening": outputs_dir / "fig4_confusion_and_whitening.png",
        "fig5_failure_analysis": outputs_dir / "fig5_failure_analysis.png",
        "fig6_reconstruction_progression": outputs_dir / "fig6_reconstruction_progression.png",
    }

    # Figure 1: Top 12 Eigenfaces (using plot_gallery helper)
    top12_titles = [
        f"Eigenface {i} (PC {i + 1})\nVar: {pca.explained_variance_ratio_[i] * 100:.2f}%"
        for i in range(12)
    ]
    plot_gallery(
        eigenfaces[:12],
        top12_titles,
        h,
        w,
        n_row=3,
        n_col=4,
        suptitle="Top 12 Eigenfaces Extracted from LFW Training Set (X_train)",
        save_path=fig_paths["fig1_eigenfaces_top12"],
        show=show,
    )

    # Figure 2: Mean Face + First 3 vs Last 3 Eigenfaces
    save_fig2_first3_vs_last3(
        mean_face,
        eigenfaces,
        pca.explained_variance_ratio_,
        fig_paths["fig2_eigenfaces_first3_vs_last3"],
    )

    # Figure 3: Cumulative Explained Variance + Scree Plot
    save_fig3_cumulative_variance(
        full_evr,
        full_cumsum,
        thresholds,
        full_var_at_150,
        fig_paths["fig3_cumulative_variance"],
    )

    # Figure 4: Confusion Matrix + Whitening Ablation
    save_fig4_confusion_and_whitening(
        cm,
        target_names,
        ablation_records,
        fig_paths["fig4_confusion_and_whitening"],
    )

    # Figure 5: Programmatic Failure Analysis
    save_fig5_failure_analysis(
        X_test,
        h,
        w,
        selected_failures,
        len(failures_metadata),
        len(y_test),
        fig_paths["fig5_failure_analysis"],
    )

    # Figure 6: Reconstruction Progression (k = 10, 30, 70, 150) + Error Map
    recon_info = save_fig6_reconstruction_progression(
        X_test,
        y_test,
        y_pred,
        target_names,
        pca,
        full_cumsum,
        h,
        w,
        fig_paths["fig6_reconstruction_progression"],
    )

    # ------------------------------------------------------------------
    # Save Structured Results JSON
    # ------------------------------------------------------------------
    results: dict[str, Any] = {
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "dataset": {
            "name": "Labeled Faces in the Wild (LFW)",
            "min_faces_per_person": MIN_FACES_PER_PERSON,
            "resize": RESIZE_FACTOR,
            "load_time_s": round(load_time_s, 4),
            "n_samples": int(n_samples),
            "image_height": int(h),
            "image_width": int(w),
            "n_features": n_features,
            "n_classes": n_classes,
            "target_names": [str(name) for name in target_names],
            "dtype": str(X.dtype),
            "pixel_min": round(float(X.min()), 6),
            "pixel_max": round(float(X.max()), 6),
            "split": {
                "test_size": TEST_SIZE,
                "random_state": RANDOM_STATE,
                "n_train": int(X_train.shape[0]),
                "n_test": int(X_test.shape[0]),
            },
            "class_distribution": class_distribution,
        },
        "pca": {
            "n_components": N_COMPONENTS,
            "svd_solver": "randomized",
            "whiten": True,
            "random_state": RANDOM_STATE,
            "fit_time_s": round(pca_fit_time_s, 6),
            "transform_time_s": round(pca_transform_time_s, 6),
            "X_train_pca_shape": list(X_train_pca.shape),
            "X_test_pca_shape": list(X_test_pca.shape),
            "top12_explained_variance_ratio": [round(float(v), 6) for v in pca.explained_variance_ratio_[:12]],
            "first3_explained_variance_ratio": [round(float(v), 6) for v in pca.explained_variance_ratio_[:3]],
            "last3_explained_variance_ratio": [round(float(v), 6) for v in pca.explained_variance_ratio_[-3:]],
            "cumulative_variance_at_150_randomized": round(pca_150_var_total, 6),
            "full_spectrum_pca": {
                "n_components": n_full,
                "svd_solver": "full",
                "fit_time_s": round(pca_full_fit_time_s, 6),
                "thresholds": thresholds,
                "exact_cumulative_variance_at_thresholds": {
                    key: round(float(full_cumsum[val - 1]), 6) for key, val in thresholds.items()
                },
                "cumulative_variance_at_150_full": round(full_var_at_150, 6),
                "compression_ratio_at_150": round(compression_ratio_150, 4),
                "compression_ratio_at_k90": round(compression_ratio_k90, 4),
            },
        },
        "svm_primary": {
            "model": "SVC(kernel='rbf', class_weight='balanced', random_state=42)",
            "metrics": res_whiten_true["metrics"],
            "classification_report": report_dict,
            "classification_report_text": report_text,
            "confusion_matrix": cm.tolist(),
        },
        "whitening_ablation": ablation_records,
        "failure_analysis": {
            "n_test": int(len(y_test)),
            "n_misclassified": len(failures_metadata),
            "error_rate": round(len(failures_metadata) / len(y_test), 6),
            "plotted_test_indices": [f["test_index"] for f in selected_failures],
            "failures": failures_metadata,
        },
        "reconstruction_progression": recon_info,
        "outputs": {
            "figures": {k: str(v) for k, v in fig_paths.items()},
            "results_json": str(outputs_dir / "results.json"),
            "console_output_txt": str(outputs_dir / "console_output.txt"),
        },
    }

    results_path = outputs_dir / "results.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\nGenerated 6 figures (200 DPI):")
    for key, p in fig_paths.items():
        print(f"  - {key}: {p}")
    print(f"Saved structured metrics JSON to: {results_path}")
    return results


def parse_args() -> argparse.Namespace:
    lab_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="CSST106 Lab 05: Facial Recognition using PCA (Eigenfaces)"
    )
    parser.add_argument(
        "--outputs",
        type=Path,
        default=lab_dir / "outputs",
        help="Directory for output figures, results.json, and console_output.txt",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        default=False,
        help="Display interactive Matplotlib figures",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.outputs.mkdir(parents=True, exist_ok=True)
    tee = TeeLogger(sys.stdout)
    old_stdout = sys.stdout
    sys.stdout = tee
    try:
        run_lab(args.outputs, show=args.show)
    finally:
        sys.stdout = old_stdout

    console_path = args.outputs / "console_output.txt"
    console_path.write_text(tee.getvalue(), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
