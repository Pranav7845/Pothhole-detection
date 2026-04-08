"""
02_prepare.py — Data Preparation & Configuration
=================================================
  1. Patches data.yaml with absolute paths (YOLO requirement)
  2. Runs integrity checks (corrupt images, malformed labels)
  3. Computes class-frequency weights (useful if dataset is imbalanced)
  4. Generates augmentation config tuned specifically for road/pothole imagery
  5. Prints a full justified hyperparameter table

Run:
    python src/02_prepare.py
"""

import os
import sys
import yaml
import json
import cv2
import numpy as np
from pathlib import Path

DATASET_ROOT = Path("dataset")
OUT_CFG      = Path("configs")
OUT_CFG.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1. PATCH data.yaml
# ─────────────────────────────────────────────────────────────────────────────

def patch_data_yaml() -> Path:
    """
    YOLO trainers resolve all dataset paths relative to the 'path' key.
    If you run from a different working directory, relative paths break.
    We always write an absolute path to ensure portability.
    """
    yaml_path = DATASET_ROOT / "data.yaml"

    if yaml_path.exists():
        with open(yaml_path) as f:
            cfg = yaml.safe_load(f) or {}
    else:
        cfg = {}

    cfg["path"]  = str(DATASET_ROOT.resolve())
    cfg["train"] = "train/images"
    cfg["val"]   = "valid/images"
    cfg.setdefault("nc",    1)
    cfg.setdefault("names", ["pothole"])

    with open(yaml_path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)

    print(f"[OK] data.yaml updated")
    print(f"     path  = {cfg['path']}")
    print(f"     nc    = {cfg['nc']}  names = {cfg['names']}")
    return yaml_path


# ─────────────────────────────────────────────────────────────────────────────
# 2. INTEGRITY CHECKS
# ─────────────────────────────────────────────────────────────────────────────

def check_images(split: str) -> list[Path]:
    """Return list of corrupt image paths."""
    img_dir  = DATASET_ROOT / split / "images"
    if not img_dir.exists():
        return []
    corrupt = []
    total   = 0
    for p in img_dir.glob("*"):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        total += 1
        img = cv2.imread(str(p))
        if img is None:
            corrupt.append(p)

    status = "✓" if not corrupt else "✗"
    print(f"  {status} {split:6s}  {total - len(corrupt)}/{total} images readable"
          + (f"  ⚠ {len(corrupt)} corrupt" if corrupt else ""))
    return corrupt


def check_labels(split: str):
    """Detect malformed label lines and out-of-range values."""
    lbl_dir = DATASET_ROOT / split / "labels"
    if not lbl_dir.exists():
        return
    bad = 0
    for lf in lbl_dir.glob("*.txt"):
        for line in open(lf):
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) != 5:
                bad += 1; continue
            try:
                vals = list(map(float, parts[1:]))
                if any(v < 0 or v > 1 for v in vals):
                    bad += 1
            except ValueError:
                bad += 1
    print(f"  {'✓' if bad==0 else '✗'} {split:6s}  "
          f"label format {'OK' if bad==0 else f'{bad} malformed lines'}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. CLASS-FREQUENCY WEIGHT
# ─────────────────────────────────────────────────────────────────────────────

def compute_class_weights() -> dict:
    """
    For single-class detection the only relevant imbalance is
    background (no pothole) vs foreground (has pothole).
    This informs whether we need copy_paste / oversampling.
    """
    empty = 0; annotated = 0
    for split in ["train", "valid"]:
        lbl_dir = DATASET_ROOT / split / "labels"
        if not lbl_dir.exists():
            continue
        for lf in lbl_dir.glob("*.txt"):
            if lf.stat().st_size == 0 or not open(lf).read().strip():
                empty += 1
            else:
                annotated += 1

    total     = empty + annotated
    fg_ratio  = annotated / max(total, 1)
    bg_ratio  = empty     / max(total, 1)

    print(f"\n  Class balance (train+valid)")
    print(f"    Annotated images : {annotated} ({fg_ratio*100:.1f}%)")
    print(f"    Background-only  : {empty}     ({bg_ratio*100:.1f}%)")

    if fg_ratio < 0.7:
        print("  ⚠  Significant background proportion — "
              "copy_paste augmentation is recommended.")

    return {"annotated": annotated, "empty": empty, "fg_ratio": fg_ratio}


# ─────────────────────────────────────────────────────────────────────────────
# 4. GENERATE TRAINING CONFIG
# ─────────────────────────────────────────────────────────────────────────────

# ── Full hyperparameter table with justification ──────────────────────────────
HYPERPARAM_RATIONALE = {
    # ── Architecture ─────────────────────────────────────────────────────────
    "model": (
        "yolov8s.pt",
        "YOLOv8s (11M params). Anchor-free decoupled head handles the wide variety"
        " of pothole shapes and aspect-ratios better than the anchor-based YOLOv5."
        " 's' size chosen over 'n' (too small) and 'm' (risk of overfit on ~780"
        " images). COCO pretraining provides road/edge texture features for free."
    ),
    "imgsz": (
        640,
        "Standard YOLO resolution. Balances detail vs training speed."
        " 1280 would help tiny potholes but doubles VRAM. Use as follow-up experiment."
    ),
    "epochs": (
        100,
        "100 epochs with early-stopping (patience=25). Small dataset needs careful"
        " stopping — we let the model converge fully but abort if val mAP plateaus."
    ),
    "batch": (
        16,
        "16 is a good default for 6–8 GB GPU. Larger batch → more stable gradients"
        " but needs more VRAM. Reduce to 8 for ≤4 GB cards."
    ),
    # ── Optimiser ────────────────────────────────────────────────────────────
    "optimizer": (
        "AdamW",
        "AdamW decouples weight-decay from the adaptive LR update."
        " Converges faster than SGD on small datasets and avoids the need for"
        " careful momentum tuning. SGD is a valid alternative at 50k+ images."
    ),
    "lr0": (
        0.001,
        "Standard AdamW initial LR. Cosine schedule will anneal it to lr0*lrf."
    ),
    "lrf": (
        0.01,
        "Final LR = lr0 × lrf = 1e-5. Conservative final LR prevents overshooting"
        " the loss minimum at the end of training."
    ),
    "warmup_epochs": (
        3,
        "3 warmup epochs gradually ramp up the LR, preventing large gradient"
        " spikes in the first iterations before the model is 'warmed up'."
    ),
    "weight_decay": (
        0.0005,
        "L2 regularisation on weights. Standard value; helps prevent overfitting"
        " on the relatively small pothole dataset."
    ),
    # ── Augmentation ─────────────────────────────────────────────────────────
    "mosaic": (
        1.0,
        "Combines 4 images into one training sample. Creates dense multi-pothole"
        " scenes and varied backgrounds — critical for this dataset where road"
        " texture varies widely across geographical locations."
    ),
    "mixup": (
        0.15,
        "Blends two images and their labels. Improves model calibration and"
        " prevents overconfidence on easy examples."
    ),
    "copy_paste": (
        0.2,
        "Copies pothole instances and pastes them into other images. Effectively"
        " multiplies small and medium pothole examples — compensates for their"
        " underrepresentation in the dataset (see EDA size breakdown)."
    ),
    "flipud": (
        0.3,
        "Vertical flip simulates a vehicle cresting a hill or camera tilt."
        " Higher probability than typical because road orientation varies in"
        " dashcam / aerial footage."
    ),
    "fliplr": (
        0.5,
        "Horizontal flip is safe — roads look the same mirrored left-right."
        " Standard 50% probability."
    ),
    "hsv_h": (
        0.015,
        "Small hue jitter accounts for different camera white-balance settings"
        " and asphalt colour variation (grey, brown, black)."
    ),
    "hsv_s": (
        0.7,
        "Saturation variation simulates overcast vs bright-sun conditions. High"
        " value justified by the wide lighting range in road imagery."
    ),
    "hsv_v": (
        0.5,
        "Brightness variation handles shadows, tunnels, and low-light scenarios."
        " Key augmentation for the low-light failure mode identified in EDA."
    ),
    "degrees": (
        8.0,
        "Rotation ±8° accounts for camera mounting angle variations. Larger"
        " rotation would distort the road plane unrealistically."
    ),
    "translate": (
        0.15,
        "Random translation shifts the scene in frame — simulates different"
        " camera positions without distorting road geometry."
    ),
    "scale": (
        0.6,
        "Zoom in/out is the single most important augmentation for small-pothole"
        " detection. Scaling down (zoom out) creates tiny instances; scaling up"
        " (zoom in) provides detail for large ones."
    ),
    "shear": (
        3.0,
        "Slight perspective shear simulates viewing angle differences between"
        " cameras mounted at different heights/angles on vehicles."
    ),
    "perspective": (
        0.0005,
        "Subtle perspective warp mimics fisheye / wide-angle lens distortion"
        " common in dashcams without being unrealistically extreme."
    ),
    # ── Loss weights ─────────────────────────────────────────────────────────
    "box": (
        8.0,
        "Box-regression loss weight raised from default 7.5 → 8.0 because"
        " accurate localisation (tight boxes) matters more than classification"
        " confidence in this single-class scenario."
    ),
    "cls": (
        0.4,
        "Classification loss reduced slightly (single class — trivial)."
        " Budget allocated to box precision instead."
    ),
    "dfl": (
        1.5,
        "Distribution Focal Loss governs box boundary precision. Default kept;"
        " pothole edges are irregular so we don't push this too high."
    ),
    # ── Training control ─────────────────────────────────────────────────────
    "patience": (
        25,
        "Early-stopping patience raised to 25 epochs. Pothole mAP can plateau"
        " briefly then improve again when augmentation diversity kicks in."
    ),
    "cos_lr": (
        True,
        "Cosine learning rate schedule provides smooth annealing from lr0 to"
        " lr0×lrf. Preferred over step-decay for object detection tasks."
    ),
    "close_mosaic": (
        15,
        "Disable mosaic in the final 15 epochs. This 'fine-tuning phase' lets"
        " the model see clean, unaugmented images and stabilise predictions."
    ),
    "label_smoothing": (
        0.05,
        "Smooths hard 0/1 classification targets to 0.05/0.95. Reduces"
        " overconfidence caused by annotation inconsistencies in the dataset."
    ),
}


def write_training_config(stats: dict) -> Path:
    """Save training config YAML with every decision documented."""
    config = {k: v for k, (v, _) in HYPERPARAM_RATIONALE.items()}
    # Override copy_paste if dataset is heavily imbalanced
    if stats.get("fg_ratio", 1.0) < 0.75:
        config["copy_paste"] = 0.3
        print("  [Auto] Raised copy_paste → 0.3 due to background imbalance")

    cfg_path = OUT_CFG / "train_config.yaml"
    with open(cfg_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)

    # Also write a human-readable rationale JSON
    rationale = {k: {"value": v, "reason": r}
                 for k, (v, r) in HYPERPARAM_RATIONALE.items()}
    rat_path = OUT_CFG / "hyperparameter_rationale.json"
    with open(rat_path, "w") as f:
        json.dump(rationale, f, indent=2)

    print(f"\n[Saved] Training config  → {cfg_path}")
    print(f"[Saved] Rationale JSON   → {rat_path}")
    return cfg_path


def print_config_table():
    print("\n" + "═" * 62)
    print("  HYPERPARAMETER DECISIONS (Summary)")
    print("═" * 62)
    categories = {
        "Architecture": ["model", "imgsz", "epochs", "batch"],
        "Optimiser":    ["optimizer", "lr0", "lrf", "warmup_epochs", "weight_decay"],
        "Augmentation": ["mosaic", "mixup", "copy_paste", "flipud", "fliplr",
                         "hsv_h", "hsv_s", "hsv_v", "degrees", "translate",
                         "scale", "shear", "perspective"],
        "Loss":         ["box", "cls", "dfl"],
        "Control":      ["patience", "cos_lr", "close_mosaic", "label_smoothing"],
    }
    for cat, keys in categories.items():
        print(f"\n  [{cat}]")
        for k in keys:
            v, r = HYPERPARAM_RATIONALE[k]
            short_r = r.split(".")[0][:72]
            print(f"    {k:20s}: {str(v):8s}  # {short_r}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("╔══════════════════════════════════════════════════════╗")
    print("║    POTHOLE DETECTION  —  STEP 2: PREPARATION         ║")
    print("╚══════════════════════════════════════════════════════╝")

    if not DATASET_ROOT.exists():
        sys.exit("[ERROR] Run 01_dataset_eda.py first.")

    yaml_path = patch_data_yaml()

    print("\n" + "═" * 62)
    print("  IMAGE INTEGRITY CHECKS")
    print("═" * 62)
    for split in ["train", "valid", "test"]:
        check_images(split)
        check_labels(split)

    print("\n" + "═" * 62)
    print("  CLASS BALANCE")
    print("═" * 62)
    stats = compute_class_weights()

    print_config_table()
    write_training_config(stats)

    print("\n[DONE] Preparation complete.")
    print(f"       Use for training: data={yaml_path.resolve()}")


if __name__ == "__main__":
    main()
