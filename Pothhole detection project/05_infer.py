"""
05_infer.py — Inference on Images or Video
===========================================
Detects potholes in:
  - A single image
  - A directory of images
  - A video file (frame-by-frame)

Unique feature: **Severity scoring**
  Each detected pothole is assigned LOW / MEDIUM / CRITICAL based on
  its normalised bounding-box area. This goes beyond the basic task and
  provides actionable priority information for road maintenance teams.

Usage:
    python src/05_infer.py --weights best.pt --source image.jpg
    python src/05_infer.py --weights best.pt --source dataset/valid/images
    python src/05_infer.py --weights best.pt --source road_footage.mp4
    python src/05_infer.py --weights best.pt --source image.jpg --conf 0.15
"""

import argparse
import sys
import json
import time
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

OUT_DIR = Path("outputs/inference")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONF_DEFAULT = 0.25
IOU_DEFAULT  = 0.50

SEVERITY = {
    "low":      (0.000, 0.005),   # tiny, barely affects driving
    "medium":   (0.005, 0.100),   # noticeable, inspect soon
    "critical": (0.100, 1.000),   # major, immediate repair needed
}
SEV_COLORS = {
    "low":      (241, 196, 15),   # yellow
    "medium":   (230, 126, 34),   # orange
    "critical": (231, 76,  60),   # red
}
SEV_THRESHOLDS_DISPLAY = {
    "low":      "< 0.5% image area",
    "medium":   "0.5–10% image area",
    "critical": "> 10% image area",
}


def get_severity(box, iw, ih) -> str:
    area = (box[2]-box[0]) * (box[3]-box[1]) / (iw * ih + 1e-9)
    for sev, (lo, hi) in SEVERITY.items():
        if lo <= area < hi:
            return sev
    return "critical"


def annotate_frame(frame_bgr, boxes, confs, sevs):
    """Draw severity-coloured boxes + legend on a BGR frame (in-place copy)."""
    out = frame_bgr.copy()
    H, W = out.shape[:2]

    for (b, cf, sev) in zip(boxes, confs, sevs):
        color = SEV_COLORS[sev]
        cv2.rectangle(out, (b[0], b[1]), (b[2], b[3]), color, 2)
        label = f"{sev.upper()} {cf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (b[0], b[1]-th-6), (b[0]+tw+4, b[1]), color, -1)
        cv2.putText(out, label, (b[0]+2, b[1]-4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)

    # Severity legend (top-left corner)
    ly = 18
    for sev, color in SEV_COLORS.items():
        legend_text = f"{sev.capitalize()}: {SEV_THRESHOLDS_DISPLAY[sev]}"
        cv2.rectangle(out, (8, ly-12), (20, ly), color, -1)
        cv2.putText(out, legend_text, (24, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255,255,255), 1, cv2.LINE_AA)
        ly += 18

    # Summary line
    sev_counts = Counter(sevs)
    summary = "  ".join(f"{s}: {sev_counts.get(s,0)}" for s in ["critical","medium","low"])
    cv2.putText(out, summary, (W-300, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)

    return out


def run_image(model, img_path: Path, conf: float, iou: float,
              save: bool = True) -> dict:
    """Infer on a single image and optionally save annotated result."""
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        print(f"  [SKIP] Cannot read: {img_path}")
        return {}
    H, W = bgr.shape[:2]

    preds = model.predict(str(img_path), conf=conf, iou=iou,
                          imgsz=640, verbose=False)
    boxes, confs, sevs = [], [], []
    if preds and preds[0].boxes is not None:
        for box in preds[0].boxes:
            b = [int(v) for v in box.xyxy[0].cpu().numpy()]
            c = float(box.conf[0])
            boxes.append(b)
            confs.append(c)
            sevs.append(get_severity(b, W, H))

    annotated = annotate_frame(bgr, boxes, confs, sevs)
    out_path  = None
    if save:
        out_path = OUT_DIR / f"pred_{img_path.stem}.jpg"
        cv2.imwrite(str(out_path), annotated)

    result = {
        "file":     str(img_path),
        "n_det":    len(boxes),
        "severity": dict(Counter(sevs)),
        "output":   str(out_path) if out_path else None,
    }
    print(f"  {img_path.name:40s}  detections={len(boxes)}  {dict(Counter(sevs))}")
    return result


def run_video(model, video_path: Path, conf: float, iou: float) -> dict:
    """Process each frame of a video and write annotated output."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open video: {video_path}")

    fps   = cap.get(cv2.CAP_PROP_FPS) or 25
    W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_path = OUT_DIR / f"pred_{video_path.stem}.mp4"
    fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
    writer   = cv2.VideoWriter(str(out_path), fourcc, fps, (W, H))

    frame_idx = 0; det_frames = 0
    t0 = time.time()

    print(f"  Processing {total} frames at {fps:.1f} fps …")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        if frame_idx % 100 == 0:
            elapsed = time.time() - t0
            print(f"  Frame {frame_idx}/{total}  ({elapsed:.0f}s elapsed)")

        preds = model.predict(frame, conf=conf, iou=iou,
                              imgsz=640, verbose=False)
        boxes, confs, sevs = [], [], []
        if preds and preds[0].boxes is not None:
            for box in preds[0].boxes:
                b = [int(v) for v in box.xyxy[0].cpu().numpy()]
                c = float(box.conf[0])
                boxes.append(b)
                confs.append(c)
                sevs.append(get_severity(b, W, H))
        if boxes:
            det_frames += 1

        annotated = annotate_frame(frame, boxes, confs, sevs)
        writer.write(annotated)

    cap.release(); writer.release()
    print(f"  Pothole frames: {det_frames}/{frame_idx}")
    print(f"  Output video  : {out_path}")
    return {"frames": frame_idx, "pothole_frames": det_frames,
            "output": str(out_path)}


def run_batch(model, img_dir: Path, conf: float, iou: float,
              n: int = 0) -> list[dict]:
    """Infer on all images in a directory."""
    images = sorted(p for p in img_dir.glob("*")
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if n:
        images = images[:n]
    print(f"  Processing {len(images)} images from {img_dir} …")
    return [run_image(model, p, conf, iou) for p in images]


# ─────────────────────────────────────────────────────────────────────────────
# Summary chart
# ─────────────────────────────────────────────────────────────────────────────

def save_severity_summary(results: list[dict], path: Path):
    all_sev = Counter()
    for r in results:
        all_sev.update(r.get("severity", {}))
    if not all_sev:
        return
    labels = ["critical", "medium", "low"]
    values = [all_sev.get(s, 0) for s in labels]
    colors = [tuple(c/255 for c in SEV_COLORS[s]) for s in labels]

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(labels, values, color=colors, edgecolor="white", width=0.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                str(val), ha="center", fontsize=12, fontweight="bold")
    ax.set_title("Pothole Severity Distribution Across Batch",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("Count")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"[Saved] {path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True,
                        help="Path to trained .pt weights file")
    parser.add_argument("--source",  required=True,
                        help="Image file, image directory, or video file")
    parser.add_argument("--conf",    type=float, default=CONF_DEFAULT,
                        help="Confidence threshold (default: 0.25)")
    parser.add_argument("--iou",     type=float, default=IOU_DEFAULT,
                        help="NMS IoU threshold (default: 0.50)")
    parser.add_argument("--max",     type=int,   default=0,
                        help="Max images from a directory (0=all)")
    args = parser.parse_args()

    if not Path(args.weights).exists():
        sys.exit(f"[ERROR] Weights not found: {args.weights}")

    print("╔══════════════════════════════════════════════════════╗")
    print("║   POTHOLE DETECTION  —  STEP 5: INFERENCE            ║")
    print("╚══════════════════════════════════════════════════════╝")
    print(f"  Weights  : {args.weights}")
    print(f"  Source   : {args.source}")
    print(f"  Threshold: conf≥{args.conf}  iou≥{args.iou}\n")

    from ultralytics import YOLO
    model  = YOLO(args.weights)
    source = Path(args.source)

    if source.is_file() and source.suffix.lower() in (".mp4", ".avi", ".mov"):
        run_video(model, source, args.conf, args.iou)

    elif source.is_file():
        result = run_image(model, source, args.conf, args.iou)
        print(json.dumps(result, indent=2))

    elif source.is_dir():
        results = run_batch(model, source, args.conf, args.iou, args.max)
        save_severity_summary(results, OUT_DIR / "severity_summary.png")
        out_json = OUT_DIR / "batch_results.json"
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n[Saved] Batch results → {out_json}")
        total_det = sum(r.get("n_det", 0) for r in results)
        print(f"  Total detections: {total_det} across {len(results)} images")

    else:
        sys.exit(f"[ERROR] Source not found or unsupported: {source}")

    print("\n[DONE] Inference complete. Outputs in:", OUT_DIR)


if __name__ == "__main__":
    main()
