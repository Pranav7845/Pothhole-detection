"""
03_train.py — YOLOv8 Training Pipeline
=======================================
Trains a YOLOv8s model on the pothole dataset.
Supports:
  - Full training  (default)
  - Quick smoke-test (--smoke)
  - Multi-model comparison (--compare)  → trains nano + small side-by-side

MODEL SELECTION RATIONALE
--------------------------
YOLOv8 was chosen over YOLOv5 because:
  1. Anchor-free head → no need to tune anchors for irregular pothole shapes.
  2. Decoupled head (separate cls + reg) → better single-class precision.
  3. DFL loss → more accurate boundary prediction for non-rectangular objects.
  4. ~15% higher COCO mAP at equivalent parameter count.

YOLOv8s was chosen over other sizes because:
  - YOLOv8n  → risks underfitting complex asphalt textures (3M params)
  - YOLOv8s  → best capacity/overfitting tradeoff for ~780 images  ✓
  - YOLOv8m  → overkill; risk of overfitting without more data
  - YOLOv8l/x → definitively overkill

TRANSFER LEARNING RATIONALE
----------------------------
Pretrained COCO weights give us:
  • Edge detectors in early layers (immediately useful for pothole rims)
  • Object co-occurrence priors (roads → relevant visual context)
  • Stable gradient flow from day 1 → faster convergence

Training from scratch would need ~5× more data to reach equivalent accuracy.

Run:
    python src/03_train.py                   # full training
    python src/03_train.py --smoke           # 3-epoch test
    python src/03_train.py --compare         # yolov8n vs yolov8s
"""

import argparse
import json
import sys
import time
import yaml
from pathlib import Path

DATASET_ROOT = Path("dataset")
CONFIGS_DIR  = Path("configs")
RUNS_DIR     = Path("runs")

# ─────────────────────────────────────────────────────────────────────────────
# Training parameters (loaded from configs/train_config.yaml if present)
# ─────────────────────────────────────────────────────────────────────────────

DEFAULTS = {
    "model":           "yolov8s.pt",
    "imgsz":           640,
    "epochs":          100,
    "batch":           16,
    "optimizer":       "AdamW",
    "lr0":             0.001,
    "lrf":             0.01,
    "warmup_epochs":   3,
    "weight_decay":    0.0005,
    "mosaic":          1.0,
    "mixup":           0.15,
    "copy_paste":      0.2,
    "flipud":          0.3,
    "fliplr":          0.5,
    "hsv_h":           0.015,
    "hsv_s":           0.7,
    "hsv_v":           0.5,
    "degrees":         8.0,
    "translate":       0.15,
    "scale":           0.6,
    "shear":           3.0,
    "perspective":     0.0005,
    "box":             8.0,
    "cls":             0.4,
    "dfl":             1.5,
    "patience":        25,
    "cos_lr":          True,
    "close_mosaic":    15,
    "label_smoothing": 0.05,
    "save_period":     10,
}


def load_config() -> dict:
    cfg_path = CONFIGS_DIR / "train_config.yaml"
    if cfg_path.exists():
        with open(cfg_path) as f:
            loaded = yaml.safe_load(f) or {}
        merged = {**DEFAULTS, **loaded}
        print(f"[OK] Loaded training config from {cfg_path}")
        return merged
    print("[INFO] No train_config.yaml found — using built-in defaults")
    return dict(DEFAULTS)


# ─────────────────────────────────────────────────────────────────────────────
# Core train function
# ─────────────────────────────────────────────────────────────────────────────

def train_model(cfg: dict, run_name: str, data_yaml: Path) -> dict:
    """
    Launch YOLOv8 training. Returns a dict with metrics and paths.
    """
    from ultralytics import YOLO

    print(f"\n{'─'*62}")
    print(f"  Training: {run_name}")
    print(f"  Model   : {cfg['model']}")
    print(f"  Epochs  : {cfg['epochs']}  (patience={cfg.get('patience', 25)})")
    print(f"  Batch   : {cfg['batch']}  imgsz={cfg['imgsz']}")
    print(f"  Optimizer: {cfg['optimizer']}  lr0={cfg['lr0']}")
    print(f"{'─'*62}\n")

    model = YOLO(cfg["model"])

    # Build kwargs — drop non-YOLO keys
    train_keys = {
        "data", "imgsz", "epochs", "batch", "optimizer",
        "lr0", "lrf", "warmup_epochs", "weight_decay",
        "mosaic", "mixup", "copy_paste", "flipud", "fliplr",
        "hsv_h", "hsv_s", "hsv_v", "degrees", "translate",
        "scale", "shear", "perspective",
        "box", "cls", "dfl",
        "patience", "cos_lr", "close_mosaic", "label_smoothing",
        "save_period", "project", "name", "exist_ok", "verbose",
    }
    kwargs = {k: v for k, v in cfg.items() if k in train_keys}
    kwargs["data"]     = str(data_yaml.resolve())
    kwargs["project"]  = str(RUNS_DIR)
    kwargs["name"]     = run_name
    kwargs["exist_ok"] = True
    kwargs["verbose"]  = True

    t0 = time.time()
    results = model.train(**kwargs)
    elapsed = time.time() - t0

    run_dir      = RUNS_DIR / run_name
    best_weights = run_dir / "weights" / "best.pt"
    last_weights = run_dir / "weights" / "last.pt"

    print(f"\n{'─'*62}")
    print(f"  Training complete in {elapsed/60:.1f} min")
    print(f"  Best weights : {best_weights}")
    print(f"  Run dir      : {run_dir}")

    # Extract final metrics
    metrics = {}
    try:
        metrics = results.results_dict
        print(f"\n  Final Metrics:")
        for k, v in metrics.items():
            if isinstance(v, float):
                print(f"    {k:35s}: {v:.4f}")
    except Exception:
        pass

    # Save run summary
    summary = {
        "run_name":    run_name,
        "model":       cfg["model"],
        "best_weights": str(best_weights),
        "elapsed_min": round(elapsed / 60, 1),
        "metrics":     {k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)},
    }
    summary_path = run_dir / "run_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    return summary


# ─────────────────────────────────────────────────────────────────────────────
# Multi-model comparison
# ─────────────────────────────────────────────────────────────────────────────

def compare_models(data_yaml: Path):
    """
    Train YOLOv8n and YOLOv8s side-by-side with identical hyperparameters.
    This gives empirical evidence for the model-size decision.

    Decision expected outcome:
      - YOLOv8n: faster training, lower mAP
      - YOLOv8s: slightly slower, measurably higher mAP
    If mAP difference < 2pp, nano is the better engineering choice.
    """
    base_cfg = load_config()
    # Use fewer epochs for comparison (smoke-level)
    base_cfg["epochs"]  = 30
    base_cfg["patience"] = 10

    summaries = {}
    for model_name in ["yolov8n.pt", "yolov8s.pt"]:
        cfg = {**base_cfg, "model": model_name}
        tag = model_name.replace(".pt", "")
        summaries[tag] = train_model(cfg, f"compare_{tag}", data_yaml)

    print("\n" + "═" * 62)
    print("  MODEL COMPARISON RESULTS")
    print("═" * 62)
    for tag, s in summaries.items():
        mAP50 = s["metrics"].get("metrics/mAP50(B)", "N/A")
        t     = s["elapsed_min"]
        print(f"  {tag:12s}  mAP@50={mAP50}  time={t} min")


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────────────────────────────────────────

def smoke_test(data_yaml: Path):
    """3-epoch run to verify the pipeline works end-to-end."""
    cfg = {
        **DEFAULTS,
        "epochs":  3,
        "batch":   8,
        "imgsz":   320,
        "patience":3,
        "mosaic":  0.5,  # lighter aug for smoke test
    }
    train_model(cfg, "smoke_test", data_yaml)
    print("\n[PASS] Smoke test complete — pipeline is functional.")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke",   action="store_true",
                        help="Quick 3-epoch pipeline check")
    parser.add_argument("--compare", action="store_true",
                        help="Train yolov8n vs yolov8s for comparison")
    args = parser.parse_args()

    data_yaml = DATASET_ROOT / "data.yaml"
    if not data_yaml.exists():
        sys.exit("[ERROR] data.yaml not found. Run 02_prepare.py first.")

    print("╔══════════════════════════════════════════════════════╗")
    print("║      POTHOLE DETECTION  —  STEP 3: TRAINING          ║")
    print("╚══════════════════════════════════════════════════════╝")

    if args.smoke:
        smoke_test(data_yaml)
    elif args.compare:
        compare_models(data_yaml)
    else:
        cfg      = load_config()
        import datetime
        run_name = f"pothole_yolov8s_{datetime.datetime.now().strftime('%m%d_%H%M')}"
        summary  = train_model(cfg, run_name, data_yaml)
        print(f"\n[DONE] Best weights → {summary['best_weights']}")


if __name__ == "__main__":
    main()
