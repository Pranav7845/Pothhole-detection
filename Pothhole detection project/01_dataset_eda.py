"""
01_dataset_eda.py — Dataset Download & Exploratory Data Analysis
================================================================
Downloads the Roboflow pothole dataset and performs a thorough EDA:
  - Directory structure verification
  - YOLO annotation format parsing & validation
  - Bounding-box size / aspect-ratio distributions
  - Per-split statistics
  - Annotated sample grid visualisation
  - Class imbalance check (background vs annotated images)
  - Correlation heatmap: box area vs image brightness

Run:
    python src/01_dataset_eda.py
    python src/01_dataset_eda.py --skip-download   # if dataset already present
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import yaml

# ──────────────────────────────────────────────────────────────────────────────
DATASET_ROOT = Path("dataset")
OUT_EDA      = Path("outputs/eda")
OUT_EDA.mkdir(parents=True, exist_ok=True)

ROBOFLOW_WORKSPACE = "aegis"
ROBOFLOW_PROJECT   = "pothole-detection-i00zy"
ROBOFLOW_VERSION   = 1
CLASS_NAMES        = ["pothole"]
# ──────────────────────────────────────────────────────────────────────────────


# ──────── helpers ─────────────────────────────────────────────────────────────

def yolo_to_pixel(cx, cy, w, h, img_w, img_h):
    x1 = int((cx - w / 2) * img_w)
    y1 = int((cy - h / 2) * img_h)
    x2 = int((cx + w / 2) * img_w)
    y2 = int((cy + h / 2) * img_h)
    return max(0, x1), max(0, y1), min(img_w, x2), min(img_h, y2)


def read_labels(label_path: Path):
    """Return list of (cls, cx, cy, w, h) tuples from a YOLO .txt file."""
    annotations = []
    if not label_path.exists():
        return annotations
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                cls = int(parts[0])
                cx, cy, bw, bh = map(float, parts[1:])
                annotations.append((cls, cx, cy, bw, bh))
    return annotations


# ──────── download ────────────────────────────────────────────────────────────

def download_dataset(api_key: str):
    if DATASET_ROOT.exists() and any(DATASET_ROOT.iterdir()):
        print("[INFO] Dataset already present — skipping download.")
        return
    try:
        from roboflow import Roboflow
        rf = Roboflow(api_key=api_key)
        project = rf.workspace(ROBOFLOW_WORKSPACE).project(ROBOFLOW_PROJECT)
        project.version(ROBOFLOW_VERSION).download("yolov8", location=str(DATASET_ROOT))
        print(f"[OK]  Dataset downloaded → {DATASET_ROOT}")
    except ImportError:
        sys.exit("[ERROR] pip install roboflow")
    except Exception as e:
        sys.exit(f"[ERROR] Download failed: {e}")


# ──────── structure & integrity ───────────────────────────────────────────────

def verify_structure():
    """Check all three splits, report counts and mismatches."""
    print("\n" + "═" * 62)
    print("  DATASET STRUCTURE & INTEGRITY")
    print("═" * 62)

    summary = {}
    for split in ["train", "valid", "test"]:
        img_dir   = DATASET_ROOT / split / "images"
        lbl_dir   = DATASET_ROOT / split / "labels"
        if not img_dir.exists():
            print(f"  {split:6s} — directory not found, skipping")
            continue

        imgs = set(p.stem for p in img_dir.glob("*") if p.suffix in (".jpg", ".jpeg", ".png"))
        lbls = set(p.stem for p in lbl_dir.glob("*.txt")) if lbl_dir.exists() else set()

        missing_lbl  = imgs - lbls
        orphan_lbl   = lbls - imgs
        empty_labels = sum(
            1 for p in lbl_dir.glob("*.txt") if p.stat().st_size == 0
        ) if lbl_dir.exists() else 0

        print(f"\n  {split.upper()}")
        print(f"    Images              : {len(imgs)}")
        print(f"    Label files         : {len(lbls)}")
        print(f"    Images w/o labels   : {len(missing_lbl)}")
        print(f"    Orphan label files  : {len(orphan_lbl)}")
        print(f"    Empty label files   : {empty_labels}  "
              f"(background-only — valid)")

        summary[split] = {
            "images": len(imgs), "labels": len(lbls),
            "missing_lbl": len(missing_lbl),
            "empty_labels": empty_labels,
        }

    return summary


# ──────── annotation statistics ───────────────────────────────────────────────

def annotation_stats():
    """
    Collect per-box width, height, area, aspect-ratio across all splits.
    Also counts boxes per image to measure density.
    """
    widths, heights, areas, aspect_ratios = [], [], [], []
    boxes_per_image = []
    class_counts = {}

    for split in ["train", "valid"]:
        lbl_dir = DATASET_ROOT / split / "labels"
        if not lbl_dir.exists():
            continue
        for lf in lbl_dir.glob("*.txt"):
            anns = read_labels(lf)
            boxes_per_image.append(len(anns))
            for cls, cx, cy, bw, bh in anns:
                widths.append(bw)
                heights.append(bh)
                areas.append(bw * bh)
                aspect_ratios.append(bw / (bh + 1e-9))
                class_counts[cls] = class_counts.get(cls, 0) + 1

    print("\n" + "═" * 62)
    print("  BOUNDING-BOX STATISTICS  (normalised coords)")
    print("═" * 62)

    def row(name, arr):
        a = np.array(arr)
        print(f"  {name:14s}  mean={a.mean():.3f}  std={a.std():.3f}  "
              f"min={a.min():.3f}  max={a.max():.3f}  "
              f"p25={np.percentile(a,25):.3f}  p75={np.percentile(a,75):.3f}")

    row("Width",        widths)
    row("Height",       heights)
    row("Area",         areas)
    row("Aspect Ratio", aspect_ratios)

    n_small  = sum(1 for a in areas if a < 0.010)
    n_medium = sum(1 for a in areas if 0.010 <= a < 0.100)
    n_large  = sum(1 for a in areas if a >= 0.100)
    total    = len(areas)
    print(f"\n  Size breakdown (by normalised area):")
    print(f"    Small  (< 1%)   : {n_small}/{total}  ({100*n_small/max(total,1):.1f}%)")
    print(f"    Medium (1–10%)  : {n_medium}/{total}  ({100*n_medium/max(total,1):.1f}%)")
    print(f"    Large  (> 10%)  : {n_large}/{total}  ({100*n_large/max(total,1):.1f}%)")
    print(f"\n  Class distribution: { {CLASS_NAMES[k]: v for k,v in class_counts.items()} }")
    print(f"  Boxes per image   : mean={np.mean(boxes_per_image):.2f}  "
          f"max={max(boxes_per_image)}  "
          f"images w/ >3 boxes: "
          f"{sum(1 for b in boxes_per_image if b > 3)}")

    return {
        "widths": widths, "heights": heights,
        "areas": areas, "aspect_ratios": aspect_ratios,
        "boxes_per_image": boxes_per_image,
    }


# ──────── visualisations ──────────────────────────────────────────────────────

def plot_bbox_distributions(stats: dict):
    """4-panel distribution plot for bbox properties."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Bounding-Box Distributions (Normalised)", fontsize=14, fontweight="bold")

    panels = [
        (axes[0, 0], stats["widths"],        "Box Width",        "#4e79a7"),
        (axes[0, 1], stats["heights"],       "Box Height",       "#f28e2b"),
        (axes[1, 0], stats["areas"],         "Box Area",         "#59a14f"),
        (axes[1, 1], stats["aspect_ratios"], "Aspect Ratio W/H", "#e15759"),
    ]
    for ax, data, title, color in panels:
        ax.hist(data, bins=45, color=color, edgecolor="white", linewidth=0.4)
        ax.axvline(np.mean(data), color="black", linestyle="--",
                   linewidth=1.5, label=f"mean={np.mean(data):.3f}")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Value"); ax.set_ylabel("Count")
        ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = OUT_EDA / "bbox_distributions.png"
    plt.savefig(out, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"\n[Saved] {out}")


def plot_boxes_per_image(stats: dict):
    bpi = np.array(stats["boxes_per_image"])
    counts = {v: int(np.sum(bpi == v)) for v in sorted(set(bpi))}

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(counts.keys(), counts.values(), color="#76b7b2", edgecolor="white")
    ax.set_title("Potholes per Image", fontsize=13, fontweight="bold")
    ax.set_xlabel("Number of potholes"); ax.set_ylabel("Image count")
    ax.grid(axis="y", alpha=0.3)

    total = sum(counts.values())
    multi = sum(v for k, v in counts.items() if k > 1)
    ax.text(0.97, 0.95,
            f"Multi-pothole images: {multi}/{total} ({100*multi/max(total,1):.0f}%)",
            ha="right", va="top", transform=ax.transAxes,
            fontsize=9, bbox=dict(facecolor="white", alpha=0.7, boxstyle="round"))
    plt.tight_layout()
    out = OUT_EDA / "potholes_per_image.png"
    plt.savefig(out, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"[Saved] {out}")


def plot_annotated_samples(split: str = "train", n: int = 12):
    """Draw GT boxes on a grid of sample images."""
    img_dir = DATASET_ROOT / split / "images"
    lbl_dir = DATASET_ROOT / split / "labels"

    images = sorted(
        p for p in img_dir.glob("*") if p.suffix in (".jpg", ".jpeg", ".png")
    )
    if not images:
        print(f"[WARN] No images in {img_dir}"); return

    random.seed(7)
    sample = random.sample(images, min(n, len(images)))
    cols   = 4
    rows   = (len(sample) + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3.4))
    axes_flat = np.array(axes).flatten()

    for ax, img_path in zip(axes_flat, sample):
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            ax.axis("off"); continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]
        ax.imshow(rgb)

        anns  = read_labels(lbl_dir / (img_path.stem + ".txt"))
        areas = []
        for _, cx, cy, bw, bh in anns:
            x1, y1, x2, y2 = yolo_to_pixel(cx, cy, bw, bh, W, H)
            rect = mpatches.FancyBboxPatch(
                (x1, y1), x2 - x1, y2 - y1,
                boxstyle="square,pad=0",
                linewidth=2, edgecolor="#39FF14", facecolor="none",
            )
            ax.add_patch(rect)
            ax.text(x1 + 2, y1 + 10, "pothole",
                    color="black", fontsize=6, fontweight="bold",
                    bbox=dict(facecolor="#39FF14", alpha=0.75, pad=1, boxstyle="round"))
            areas.append(bw * bh)

        size_tag = ""
        if areas:
            mean_a = np.mean(areas)
            size_tag = " [S]" if mean_a < 0.01 else " [M]" if mean_a < 0.1 else " [L]"

        ax.set_title(f"{img_path.name}\n{len(anns)} box(es){size_tag}  {W}×{H}",
                     fontsize=6.5)
        ax.axis("off")

    for ax in axes_flat[len(sample):]:
        ax.axis("off")

    legend = [mpatches.Patch(color="#39FF14", label="GT box"),
              mpatches.Patch(color="white", label="[S]<1%  [M]1–10%  [L]>10% area")]
    fig.legend(handles=legend, loc="lower center", ncol=2, fontsize=8)
    fig.suptitle(f"Annotated Samples — {split.upper()} split",
                 fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    out = OUT_EDA / f"annotated_samples_{split}.png"
    plt.savefig(out, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"[Saved] {out}")


def plot_brightness_vs_area():
    """Scatter: mean image brightness vs mean box area per image."""
    img_dir = DATASET_ROOT / "train" / "images"
    lbl_dir = DATASET_ROOT / "train" / "labels"
    if not img_dir.exists():
        return

    brightness_vals, area_vals = [], []
    for img_path in list(img_dir.glob("*.jpg"))[:300]:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        brightness_vals.append(float(gray.mean()))

        anns = read_labels(lbl_dir / (img_path.stem + ".txt"))
        mean_area = np.mean([bw * bh for _, cx, cy, bw, bh in anns]) if anns else 0
        area_vals.append(mean_area)

    if not brightness_vals:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    sc = ax.scatter(brightness_vals, area_vals,
                    c=brightness_vals, cmap="YlOrRd",
                    s=25, alpha=0.7, edgecolors="none")
    plt.colorbar(sc, ax=ax, label="Mean brightness")

    corr = float(np.corrcoef(brightness_vals, area_vals)[0, 1])
    ax.set_title(f"Image Brightness vs Mean Box Area  (r = {corr:.3f})",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Mean pixel brightness (0–255)")
    ax.set_ylabel("Mean normalised box area")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    out = OUT_EDA / "brightness_vs_area.png"
    plt.savefig(out, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"[Saved] {out}")


# ──────── main ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--api-key", default=os.getenv("ROBOFLOW_API_KEY", ""))
    args = parser.parse_args()

    print("╔══════════════════════════════════════════════════════╗")
    print("║      POTHOLE DETECTION  —  STEP 1: EDA               ║")
    print("╚══════════════════════════════════════════════════════╝")

    if not args.skip_download:
        if not args.api_key:
            print("[WARN] No API key. Set ROBOFLOW_API_KEY or use --api-key KEY")
            print("       Download dataset manually from:")
            print("       https://universe.roboflow.com/aegis/pothole-detection-i00zy")
            print("       Extract to: ./dataset/  then re-run with --skip-download")
        else:
            download_dataset(args.api_key)

    if not DATASET_ROOT.exists():
        sys.exit("[ERROR] Dataset not found. Download it first.")

    verify_structure()
    stats = annotation_stats()
    plot_bbox_distributions(stats)
    plot_boxes_per_image(stats)
    plot_annotated_samples("train", n=12)
    plot_brightness_vs_area()

    print("\n[DONE] EDA complete. Visualisations saved to:", OUT_EDA)


if __name__ == "__main__":
    main()
