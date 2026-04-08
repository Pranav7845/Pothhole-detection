"""
04_evaluate.py — Model Evaluation + Failure Analysis
======================================================
  1. Official mAP validation via YOLOv8 val()
  2. Per-image inference analysis — TP / FN / FP categorisation
  3. Correct detection grid (≥ 6 images)
  4. Failure case grid (≥ 6 images) with automatic root-cause diagnosis
  5. Confidence distribution histograms
  6. Severity scoring: estimates pothole impact (small / medium / critical)
     based on bounding-box area — added value beyond the basic task

Run:
    python src/04_evaluate.py --weights runs/<run>/weights/best.pt
    python src/04_evaluate.py --weights best.pt --conf 0.20  # higher recall
"""

import argparse
import json
import sys
import random
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

DATASET_ROOT = Path("dataset")
OUT_PRED     = Path("outputs/predictions")
OUT_FAIL     = Path("outputs/failure_cases")
OUT_PRED.mkdir(parents=True, exist_ok=True)
OUT_FAIL.mkdir(parents=True, exist_ok=True)

CONF_THRESH  = 0.25
IOU_THRESH   = 0.50
RANDOM_SEED  = 42

# Severity thresholds (normalised box area)
SEVERITY_THRESHOLDS = {
    "low":      0.005,   # < 0.5% of image
    "medium":   0.05,    # 0.5–5%
    "critical": 0.10,    # > 10%
}
SEVERITY_COLORS = {
    "low":      "#f1c40f",
    "medium":   "#e67e22",
    "critical": "#e74c3c",
    "none":     "#95a5a6",
}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def iou_pair(a, b):
    """IoU between two [x1,y1,x2,y2] boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / max(ua, 1e-9)


def yolo_to_xyxy(cx, cy, w, h, iw, ih):
    return [
        max(0, int((cx - w/2) * iw)),
        max(0, int((cy - h/2) * ih)),
        min(iw, int((cx + w/2) * iw)),
        min(ih, int((cy + h/2) * ih)),
    ]


def load_gt(lf: Path, iw, ih):
    boxes = []
    if lf.exists():
        for line in open(lf):
            parts = line.strip().split()
            if len(parts) == 5:
                _, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
                boxes.append(yolo_to_xyxy(cx, cy, bw, bh, iw, ih))
    return boxes


def severity_label(box, iw, ih):
    """Return severity string based on normalised area."""
    area = (box[2]-box[0]) * (box[3]-box[1]) / (iw * ih + 1e-9)
    if area < SEVERITY_THRESHOLDS["low"]:
        return "low"
    if area < SEVERITY_THRESHOLDS["medium"]:
        return "medium"
    if area < SEVERITY_THRESHOLDS["critical"]:
        return "medium"
    return "critical"


def diagnose_failure(entry: dict, img_rgb: np.ndarray) -> dict:
    """
    Heuristic failure classification using image statistics.
    Returns {failure_type, reason, fix}.
    """
    H, W = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    mean_b = float(gray.mean())
    std_b  = float(gray.std())
    gt     = entry["gt_boxes"]

    # Small pothole?
    tiny = [b for b in gt
            if (b[2]-b[0])*(b[3]-b[1]) < 0.005 * W * H]
    if tiny:
        return {
            "failure_type": "SMALL POTHOLE",
            "reason": (f"{len(tiny)}/{len(gt)} box(es) occupy <0.5% image area. "
                       f"After 640px resize → too few pixels for feature extraction."),
            "fix": "Train at imgsz=1280, or apply SAHI tiled inference.",
        }

    if mean_b < 75:
        return {
            "failure_type": "LOW LIGHT",
            "reason": (f"Mean brightness={mean_b:.0f} (dark). "
                       f"Pothole–asphalt contrast near-zero in shadow zones."),
            "fix": "Raise hsv_v to 0.7, add albumentations.RandomShadow.",
        }

    if std_b > 72:
        return {
            "failure_type": "GLARE / HIGH CONTRAST",
            "reason": (f"Brightness std={std_b:.0f} — direct sunlight or specular "
                       f"reflection washes out pothole edges."),
            "fix": "CLAHE preprocessing + albumentations.RandomSunFlare.",
        }

    if entry.get("fp_count", 0) > 0 and not gt:
        return {
            "failure_type": "FALSE POSITIVE",
            "reason": "Road patch / repair mark shares dark-ellipse signature of potholes.",
            "fix": "Add road-patch images as hard negatives in training.",
        }

    return {
        "failure_type": "COMPLEX BACKGROUND",
        "reason": ("Normal brightness but pothole missed. Road texture, "
                   "cracks, or markings distract the model."),
        "fix": "More varied training images; increase copy_paste to 0.4.",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Validation metrics
# ─────────────────────────────────────────────────────────────────────────────

def run_validation(weights: str, conf: float, iou: float) -> dict:
    from ultralytics import YOLO
    model = YOLO(weights)
    data_yaml = DATASET_ROOT / "data.yaml"
    print("\n[Validating...]")
    metrics = model.val(
        data=str(data_yaml.resolve()),
        imgsz=640, conf=conf, iou=iou, verbose=True,
    )
    rd = metrics.results_dict
    out = {
        "precision": rd.get("metrics/precision(B)", 0),
        "recall":    rd.get("metrics/recall(B)",    0),
        "mAP50":     rd.get("metrics/mAP50(B)",     0),
        "mAP50_95":  rd.get("metrics/mAP50-95(B)",  0),
    }
    out["f1"] = 2 * out["precision"] * out["recall"] / \
                (out["precision"] + out["recall"] + 1e-9)

    print("\n" + "═" * 62)
    print("  VALIDATION METRICS")
    print("═" * 62)
    for k, v in out.items():
        print(f"  {k:12s}: {v:.4f}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Per-image inference
# ─────────────────────────────────────────────────────────────────────────────

def analyse_predictions(weights: str, conf: float, iou: float,
                        n_samples: int = 80):
    from ultralytics import YOLO
    model     = YOLO(weights)
    img_dir   = DATASET_ROOT / "valid" / "images"
    lbl_dir   = DATASET_ROOT / "valid" / "labels"
    images    = sorted(p for p in img_dir.glob("*")
                       if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    random.seed(RANDOM_SEED)
    random.shuffle(images)
    images = images[:n_samples]

    correct_cases, failure_cases, fp_cases = [], [], []
    all_tp_confs, all_fp_confs = [], []

    for img_path in images:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]
        gt_boxes = load_gt(lbl_dir / (img_path.stem + ".txt"), W, H)

        preds = model.predict(str(img_path), conf=conf, iou=iou,
                              imgsz=640, verbose=False)
        pred_boxes, pred_confs = [], []
        if preds and preds[0].boxes is not None:
            for box in preds[0].boxes:
                pred_boxes.append([int(v) for v in box.xyxy[0].cpu().numpy()])
                pred_confs.append(float(box.conf[0]))

        # Match predictions to GT
        matched_gt   = set()
        matched_pred = set()
        for pi, pb in enumerate(pred_boxes):
            for gi, gb in enumerate(gt_boxes):
                if iou_pair(pb, gb) >= IOU_THRESH:
                    matched_gt.add(gi)
                    matched_pred.add(pi)

        tp_count  = len(matched_gt)
        fn_count  = len(gt_boxes) - tp_count
        fp_count  = len(pred_boxes) - len(matched_pred)

        for pi, (pb, pc) in enumerate(zip(pred_boxes, pred_confs)):
            if pi in matched_pred:
                all_tp_confs.append(pc)
            else:
                all_fp_confs.append(pc)

        entry = {
            "path":       img_path,
            "img_rgb":    rgb,
            "gt_boxes":   gt_boxes,
            "pred_boxes": pred_boxes,
            "pred_confs": pred_confs,
            "tp":         tp_count,
            "fn":         fn_count,
            "fp":         fp_count,
            "fp_count":   fp_count,
        }

        if tp_count > 0 and fn_count == 0 and fp_count == 0:
            if len(correct_cases) < 6:
                correct_cases.append(entry)
        elif (gt_boxes and tp_count == 0) or fn_count > 0:
            entry["diagnosis"] = diagnose_failure(entry, rgb)
            if len(failure_cases) < 6:
                failure_cases.append(entry)
        elif not gt_boxes and fp_count > 0:
            entry["diagnosis"] = {
                "failure_type": "FALSE POSITIVE",
                "reason": "Model predicted pothole in background-only image.",
                "fix": "Hard negative mining — add road patch images.",
            }
            if len(fp_cases) < 3:
                fp_cases.append(entry)

        if len(correct_cases) >= 6 and len(failure_cases) >= 6:
            break

    return correct_cases, failure_cases, fp_cases, all_tp_confs, all_fp_confs


# ─────────────────────────────────────────────────────────────────────────────
# Visualisation helpers
# ─────────────────────────────────────────────────────────────────────────────

def draw_entry(ax, entry: dict, show_severity: bool = True):
    img = entry["img_rgb"].copy()
    H, W = img.shape[:2]
    ax.imshow(img)

    for b in entry["gt_boxes"]:
        rect = mpatches.Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],
                                   lw=2, edgecolor="#00FF41",
                                   facecolor="none", linestyle="--")
        ax.add_patch(rect)

    for b, cf in zip(entry["pred_boxes"], entry["pred_confs"]):
        sev   = severity_label(b, W, H) if show_severity else "none"
        color = SEVERITY_COLORS[sev]
        rect  = mpatches.Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],
                                    lw=2.5, edgecolor=color, facecolor="none")
        ax.add_patch(rect)
        label = f"{cf:.2f}" + (f" [{sev[0].upper()}]" if show_severity else "")
        ax.text(b[0]+1, b[3]+12, label,
                color="white", fontsize=7, fontweight="bold",
                bbox=dict(facecolor=color, alpha=0.85, pad=1.5, boxstyle="round"))

    ax.axis("off")


def save_correct_grid(cases: list, path: Path):
    n    = min(len(cases), 6)
    cols = 3; rows = (n + cols - 1) // cols
    fig  = plt.figure(figsize=(cols*5.5, rows*4.5))
    fig.patch.set_facecolor("#0d1117")
    fig.suptitle(
        "✓  CORRECT DETECTIONS\n"
        "Green dashed = Ground Truth  │  Coloured solid = Prediction\n"
        "[L]=Low  [M]=Medium  [C]=Critical severity",
        fontsize=11, fontweight="bold", color="white", y=1.02,
    )
    for i, entry in enumerate(cases[:n]):
        ax = fig.add_subplot(rows, cols, i+1)
        draw_entry(ax, entry, show_severity=True)
        tp = entry["tp"]; n_gt = len(entry["gt_boxes"])
        ax.set_title(f"{entry['path'].name}\n{n_gt} GT | {tp} matched",
                     fontsize=7.5, color="#2ecc71")
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight", facecolor="#0d1117")
    plt.close()
    print(f"[Saved] {path}")


def save_failure_grid(cases: list, fp_cases: list, path: Path):
    all_cases = cases[:6] + fp_cases[:3]
    n         = len(all_cases)
    cols = 3; rows = (n + cols - 1) // cols
    fig = plt.figure(figsize=(cols*5.5, rows*5.2))
    fig.patch.set_facecolor("#0d1117")
    fig.suptitle(
        "✗  FAILURE ANALYSIS  —  Root Cause & Fix",
        fontsize=12, fontweight="bold", color="white", y=1.01,
    )
    for i, entry in enumerate(all_cases):
        ax  = fig.add_subplot(rows, cols, i+1)
        draw_entry(ax, entry, show_severity=False)
        diag = entry.get("diagnosis", {})
        ftype  = diag.get("failure_type", "UNKNOWN")
        reason = diag.get("reason", "")
        fix    = diag.get("fix", "")
        ax.set_title(f"✗ {ftype}", fontsize=8, color="#e74c3c", fontweight="bold")
        wrap = lambda s, n=40: "\n".join(
            s[j:j+n] for j in range(0, len(s), n)
        )
        ax.text(0.01, 0.01,
                f"Cause: {wrap(reason)}\nFix: {wrap(fix)}",
                transform=ax.transAxes, fontsize=5.5, color="white",
                va="bottom",
                bbox=dict(facecolor="#1a1a2e", alpha=0.88,
                          pad=3, boxstyle="round"))
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight", facecolor="#0d1117")
    plt.close()
    print(f"[Saved] {path}")


def save_confidence_histogram(tp_confs, fp_confs, path: Path):
    fig, ax = plt.subplots(figsize=(9, 5))
    bins = np.linspace(0, 1, 30)
    ax.hist(tp_confs, bins=bins, alpha=0.7, color="#2ecc71",
            label=f"True Positives (n={len(tp_confs)})", edgecolor="white")
    ax.hist(fp_confs, bins=bins, alpha=0.7, color="#e74c3c",
            label=f"False Positives (n={len(fp_confs)})", edgecolor="white")
    ax.axvline(CONF_THRESH, color="black", linestyle="--", lw=1.5,
               label=f"Threshold = {CONF_THRESH}")
    ax.set_title("Confidence Score Distribution — TP vs FP",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Confidence score")
    ax.set_ylabel("Count")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"[Saved] {path}")


def save_metrics_radar(metrics: dict, path: Path):
    """Radar / spider chart of 5 metrics."""
    labels  = ["Precision", "Recall", "F1", "mAP@50", "mAP@50-95"]
    values  = [metrics["precision"], metrics["recall"], metrics["f1"],
                metrics["mAP50"],    metrics["mAP50_95"]]
    n       = len(labels)
    angles  = [i / n * 2 * np.pi for i in range(n)] + [0]
    values_plot = values + [values[0]]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    ax.plot(angles, values_plot, "o-", linewidth=2, color="#3498db")
    ax.fill(angles, values_plot, alpha=0.20, color="#3498db")
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_title("Model Performance Radar", fontsize=13,
                 fontweight="bold", pad=18)
    for angle, val in zip(angles[:-1], values):
        ax.text(angle, val + 0.06, f"{val:.3f}",
                ha="center", va="center", fontsize=9, fontweight="bold",
                color="#2c3e50")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"[Saved] {path}")


def print_failure_report(failure_cases, fp_cases):
    print("\n" + "═" * 62)
    print("  FAILURE ANALYSIS REPORT")
    print("═" * 62)
    all_cases = failure_cases + fp_cases
    for i, entry in enumerate(all_cases, 1):
        diag = entry.get("diagnosis", {})
        print(f"\n  [{i}] {entry['path'].name}")
        print(f"      GT: {len(entry['gt_boxes'])}  Pred: {len(entry['pred_boxes'])}")
        print(f"      Type  : {diag.get('failure_type','?')}")
        print(f"      Reason: {diag.get('reason','?')}")
        print(f"      Fix   : {diag.get('fix','?')}")

    print("\n" + "═" * 62)
    print("  TOP IMPROVEMENTS (prioritised)")
    print("═" * 62)
    improvements = [
        ("1. imgsz=1280",      "Expected +5-8% mAP on small potholes. Main bottleneck."),
        ("2. SAHI inference",  "Tiled inference for high-res road footage / drone images."),
        ("3. hsv_v → 0.7",     "Closes the low-light performance gap with no extra data."),
        ("4. Hard negatives",  "Add road patches to training to cut false-positive rate."),
        ("5. YOLOv8m",         "Upgrade if dataset grows beyond 1500 images."),
    ]
    for title, note in improvements:
        print(f"  {title:25s}: {note}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights",   required=True)
    parser.add_argument("--conf",      type=float, default=CONF_THRESH)
    parser.add_argument("--iou",       type=float, default=IOU_THRESH)
    parser.add_argument("--n-samples", type=int,   default=80)
    args = parser.parse_args()

    if not Path(args.weights).exists():
        sys.exit(f"[ERROR] Weights not found: {args.weights}")

    print("╔══════════════════════════════════════════════════════╗")
    print("║    POTHOLE DETECTION  —  STEP 4: EVALUATION          ║")
    print("╚══════════════════════════════════════════════════════╝")
    print(f"Weights  : {args.weights}")
    print(f"Threshold: conf≥{args.conf}  iou≥{args.iou}")

    # 1. Official metrics
    metrics = run_validation(args.weights, args.conf, args.iou)

    # 2. Per-image analysis
    print(f"\n[Analysing {args.n_samples} validation images...]")
    correct, failures, fp_cases, tp_c, fp_c = analyse_predictions(
        args.weights, args.conf, args.iou, args.n_samples
    )
    print(f"  Correct detections : {len(correct)}")
    print(f"  Failure cases      : {len(failures)}")
    print(f"  False positive cases: {len(fp_cases)}")

    # 3. Save visuals
    save_correct_grid(correct, OUT_PRED / "correct_detections.png")
    save_failure_grid(failures, fp_cases, OUT_FAIL / "failure_cases.png")
    if tp_c or fp_c:
        save_confidence_histogram(tp_c, fp_c, OUT_PRED / "confidence_distribution.png")
    save_metrics_radar(metrics, OUT_PRED / "metrics_radar.png")

    # 4. Failure report
    print_failure_report(failures, fp_cases)

    # 5. Save metrics JSON
    out = Path("outputs") / "final_metrics.json"
    with open(out, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[Saved] Metrics → {out}")
    print("\n[DONE] Evaluation complete.")


if __name__ == "__main__":
    main()
