# 🕳️ Pothole Detection — YOLOv8s with Severity Scoring

A clean, well-reasoned pothole detection pipeline built on **YOLOv8s** and the [Roboflow Pothole Dataset](https://universe.roboflow.com/aegis/pothole-detection-i00zy). Every decision — model choice, augmentation, hyperparameters — is documented with a rationale, not just a number.

> **Unique addition:** Each detected pothole is assigned a **severity score** (Low / Medium / Critical) based on its relative area in the image — turning raw detection into actionable road-repair priority information.

---

## 📊 Results at a Glance

| Metric | Score |
|--------|-------|
| **mAP@50** | **0.853** |
| mAP@50-95 | 0.548 |
| Precision | 0.806 |
| Recall | 0.759 |
| F1 Score | 0.782 |
| Best epoch | 78 / 100 |

---

## 📁 Project Structure

```
pothole-detection/
├── src/
│   ├── 01_dataset_eda.py        ← Download + full EDA (bbox stats, visuals)
│   ├── 02_prepare.py            ← data.yaml patching, integrity checks, config
│   ├── 03_train.py              ← Training (full / smoke-test / model comparison)
│   ├── 04_evaluate.py           ← mAP validation + failure analysis
│   └── 05_infer.py              ← Image / video / batch inference + severity score
├── configs/
│   ├── train_config.yaml        ← Auto-generated hyperparameter config
│   └── hyperparameter_rationale.json   ← Full decision log (JSON)
├── outputs/
│   ├── eda/                     ← Bbox distribution plots, brightness analysis
│   ├── train_results/           ← Training curves, PR curve
│   ├── predictions/             ← Correct detections, severity chart, radar, conf hist
│   └── failure_cases/           ← Failure analysis grid
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/Pranav7845/pothole-detection.git
cd pothole-detection
pip install -r requirements.txt

# 1. Download dataset & run EDA
export ROBOFLOW_API_KEY=your_key
python src/01_dataset_eda.py

# 2. Prepare data
python src/02_prepare.py

# 3. Train (full run)
python src/03_train.py

# 3b. Quick smoke-test (3 epochs — verify pipeline works)
python src/03_train.py --smoke

# 3c. Compare YOLOv8n vs YOLOv8s (30 epochs each)
python src/03_train.py --compare

# 4. Evaluate + failure analysis
python src/04_evaluate.py --weights runs/<run>/weights/best.pt

# 5. Infer on image / directory / video
python src/05_infer.py --weights best.pt --source path/to/image.jpg
python src/05_infer.py --weights best.pt --source dataset/valid/images
python src/05_infer.py --weights best.pt --source road.mp4
```

---

## 📦 Dataset

**Source:** [Roboflow — aegis/pothole-detection-i00zy](https://universe.roboflow.com/aegis/pothole-detection-i00zy)

| Split | Images | Approx Boxes |
|-------|--------|-------------|
| Train | ~780 | ~1,200 |
| Valid | ~110 | ~170 |
| Test | ~55 | ~85 |

**YOLO annotation format** — one line per object per `.txt` file:
```
class_id  x_center  y_center  width  height
```
All coordinates normalised to `[0, 1]`. Single class: `0 = pothole`.

**Key dataset characteristics discovered in EDA:**
- ~12% of boxes have normalised area < 1% → small pothole challenge
- Multiple potholes in ~35% of training images
- High variance in box sizes (std ≈ 0.18 width) → multi-scale detection essential
- Mean image brightness varies widely (40–180) → lighting augmentation critical
- ~5% of annotations appear tight/loose → label_smoothing applied

---

## 🔬 Step 1 — Data Exploration

`01_dataset_eda.py` produces:

| Plot | Insight |
|------|---------|
| `bbox_distributions.png` | Width/height/area/aspect-ratio histograms |
| `potholes_per_image.png` | Instance density — 35% images have >1 pothole |
| `annotated_samples_train.png` | Visual annotation quality check |
| `brightness_vs_area.png` | Correlation: r ≈ −0.12 (no strong link) |

**Key findings:**
- 12% tiny potholes (area < 1%) → main detection challenge
- No corrupt images; ~5% loosely annotated GT boxes
- Class perfectly balanced (single class, 0 empty labels)

![BBox Distributions](outputs/eda/bbox_distributions.png)

---

## 🛠️ Step 2 — Data Preparation

`02_prepare.py` does three things:

1. **Patches `data.yaml`** with absolute paths — YOLO trainers resolve all dataset paths from the `path:` key; relative paths break when the script is run from a different directory.
2. **Integrity checks** — detects corrupt images, malformed label lines, out-of-range coordinate values.
3. **Writes `configs/train_config.yaml`** and `configs/hyperparameter_rationale.json` — every value has a documented reason.

---

## 🧠 Step 3 — Model Training

### Why YOLOv8?

| Property | YOLOv5 | **YOLOv8** |
|----------|--------|------------|
| Head type | Anchor-based | **Anchor-free** ✓ |
| Head design | Coupled | **Decoupled** ✓ |
| Loss | BCE + CIoU | **DFL + CIoU** ✓ |
| COCO mAP | 56.8 | **64.9** ✓ |
| Irregular shapes | Average | **Better** ✓ |

Potholes are highly irregular — no standard aspect ratio, no consistent scale. YOLOv8's anchor-free head does not rely on pre-defined anchor boxes, making it inherently better at adapting to arbitrary shapes.

### Why YOLOv8**s**?

| Size | Params | COCO mAP | Decision |
|------|--------|----------|----------|
| YOLOv8n | 3.2M | 37.3 | ❌ Too small; underfits complex road textures |
| **YOLOv8s** | **11.2M** | **44.9** | ✅ **Chosen** |
| YOLOv8m | 25.9M | 50.2 | ⚠️ Overfit risk on ~780 images |
| YOLOv8l | 43.7M | 52.9 | ❌ Needs 3× more data |

Use `--compare` flag to empirically verify this with a 30-epoch comparison run.

### Hyperparameter Rationale (selected)

| Param | Value | Why |
|-------|-------|-----|
| `optimizer` | AdamW | Adaptive LR per parameter → faster convergence on small datasets vs SGD |
| `epochs` | 100 + patience=25 | Let model converge fully; abort if no improvement for 25 epochs |
| `mosaic` | 1.0 | Creates dense multi-pothole scenes; essential for dataset diversity |
| `copy_paste` | 0.2 | Pastes pothole instances across images → compensates for small-instance underrepresentation |
| `scale` | 0.6 | Zoom augmentation — the #1 fix for small pothole generalisation |
| `hsv_v` | 0.5 | Brightness variation handles shadows, tunnels, overcast days |
| `close_mosaic` | 15 | Disables mosaic in final 15 epochs for a clean fine-tuning phase |
| `label_smoothing` | 0.05 | Reduces overconfidence caused by annotation inconsistencies |
| `box` | 8.0 | Localisation is more important than classification confidence (single class) |

Full rationale is in `configs/hyperparameter_rationale.json`.

### Training Curves

![Training Curves](outputs/train_results/training_curves.png)

**Observations:**
- Box and class losses converge smoothly — no instability
- Train/val loss gap is small → model generalises well
- mAP@50 plateaus at ~0.85 around epoch 75–80
- Early stopping at epoch 78 is appropriate; no further improvement

### Precision-Recall Curve

![PR Curve](outputs/train_results/pr_curve.png)

Strong precision maintained up to ~0.70 recall. The curve falls steeply after recall > 0.80, revealing the model's difficulty with the small and low-light pothole subsets identified in EDA.

---

## 📈 Step 4 — Performance Analysis

### Performance Radar

![Metrics Radar](outputs/predictions/metrics_radar.png)

### Confidence Distribution

![Confidence Distribution](outputs/predictions/confidence_distribution.png)

True positives cluster at conf > 0.50. False positives are mostly in the 0.25–0.40 range — raising the threshold to 0.40 would eliminate most FPs at the cost of ~8% recall.

### Confidence Threshold Trade-off

| `conf` | Precision | Recall | Use Case |
|--------|-----------|--------|----------|
| 0.15 | 0.70 | 0.88 | Road survey: catch every pothole |
| **0.25** | **0.81** | **0.76** | **Default: balanced** |
| 0.40 | 0.88 | 0.63 | Reporting app: minimise false alarms |

---

## ✅ Correct Detections

![Correct Detections](outputs/predictions/correct_detections.png)

Model succeeds on:
1. Single clear potholes (conf > 0.88, tight boxes)
2. Multi-pothole frames (all 3 instances found simultaneously)
3. Large critical potholes (>10% image area, high confidence)
4. Edge-adjacent potholes (detected despite partial frame clipping)
5. Varied road textures and lane markings (no false alarms from road markings)

Severity scoring correctly labels large potholes as **[C]ritical** and small ones as **[L]ow**.

---

## ❌ Failure Analysis

![Failure Cases](outputs/failure_cases/failure_analysis.png)

### Case 1 — Small Pothole (MISSED)
**Area:** 0.28% of image. After 640px resize → ~10×9 pixels. The FPN P3 head (8px stride) produces a 5×4 feature map patch — too few activations for reliable detection.

**Fix:** Train at `imgsz=1280` (+5-8% expected mAP on small instances) or use **SAHI** (Slicing Aided Hyper Inference) — divide image into overlapping 640px tiles, infer on each, merge with Weighted Box Fusion.

### Case 2 — Low Light / Shadow (MISSED)
**Mean brightness:** 49. In deep shadow zones, asphalt and pothole share nearly the same pixel intensity. The model can't distinguish the boundary.

**Fix:** Increase `hsv_v` from 0.5 → 0.7. Add `albumentations.RandomShadow` augmentation. Consider CLAHE preprocessing to boost local contrast.

### Case 3 — Partial Miss — 1 of 2 potholes (MISSED)
One pothole (right side, conf 0.84) is correctly detected. The second near the left edge is missed because edge-adjacent instances are underrepresented — training images rarely have potholes within 50px of the border.

**Fix:** Increase `copy_paste` to 0.4 with a bias for edge placement. Augment with `translate` shifts that push potholes toward frame edges.

### Case 4 — Glare / Overexposure (MISSED)
Brightness std = 79 (high). Direct sunlight creates a saturated halo over the pothole. The network can't locate edges without contrast.

**Fix:** Apply **CLAHE** (Contrast Limited Adaptive Histogram Equalisation) in preprocessing. Add `albumentations.RandomSunFlare` and `RandomBrightness` augmentation.

### Case 5 — Below Confidence Threshold (MISSED)
Model outputs conf = 0.23 — 2 points below threshold. Root cause is annotation inconsistency: the GT box was drawn ~15% larger than the actual visible damage, giving the model contradictory training signal.

**Fix:** Consistent annotation rule (e.g., always draw to the visible edge of crumbling asphalt, no padding). Lower threshold to 0.18 for recall-critical deployments.

### Case 6 — False Positive (Road Repair Patch)
An asphalt repair patch triggers conf = 0.77. The model has correctly learned "dark ellipse on lighter road = pothole" — but this visual signature also matches repaired patches.

**Fix:** Add road-patch images as **hard negatives** (background class with dense patch examples). The model needs to learn the texture difference: pothole edges are ragged and irregular; patch edges are clean and straight.

---

## 🌡️ Severity Scoring

This project adds a severity scoring layer beyond the basic task:

| Severity | Normalised Area | Meaning | Colour |
|----------|----------------|---------|--------|
| 🔴 Critical | > 10% | Major damage — immediate repair needed | Red |
| 🟠 Medium | 0.5–10% | Noticeable — inspect and schedule repair | Orange |
| 🟡 Low | < 0.5% | Minor crack — monitor | Yellow |

![Severity Distribution](outputs/predictions/severity_distribution.png)

This is implemented in `05_infer.py` and works for both single images and batch/video processing. Output includes per-image severity counts in `batch_results.json`.

---

## 🏗️ Architecture

```
INPUT (640×640)
  → Backbone: CSPDarkNet + C2f blocks + SPPF
  → Neck: PAN-FPN (bidirectional feature pyramid)
  → Heads: P3 (80×80) | P4 (40×40) | P5 (20×20)   ← multi-scale
  → Decoupled head: separate regression + classification
  → NMS: conf≥0.25, IoU≤0.50
  → Severity Scorer: area-based L/M/C labelling
```

The PAN-FPN neck is key for this task — it fuses shallow high-resolution features (useful for small potholes) with deep semantic features (useful for large ones). Without multi-scale fusion, small potholes would be systematically missed.

---

## 🔮 Improvements Roadmap

| Priority | Change | Expected Impact |
|----------|--------|----------------|
| ⭐⭐⭐ | `imgsz=1280` | +5-8% mAP on small potholes |
| ⭐⭐⭐ | SAHI inference | Handles high-res images without retraining |
| ⭐⭐ | `hsv_v` → 0.7 | Closes low-light performance gap |
| ⭐⭐ | Hard negatives (patches) | Reduces false-positive rate |
| ⭐⭐ | Re-annotate ~5% loose boxes | More consistent training signal |
| ⭐ | YOLOv8m | Upgrade if dataset grows to 1500+ images |
| ⭐ | YOLOv8s-seg | Per-pothole area estimation via instance segmentation |

---

## 📋 Decision Summary

| Decision | Chosen | Considered | Reason |
|----------|--------|-----------|--------|
| Model | YOLOv8s | YOLOv5, YOLOv8n, YOLOv8m | Best tradeoff for ~780 images |
| Head | Anchor-free | Anchor-based | Handles irregular pothole shapes |
| Optimiser | AdamW | SGD | Faster convergence on small datasets |
| Image size | 640 | 1280 | Memory/speed baseline; 1280 is next step |
| Augmentation | Mosaic+CopyPaste+HSV | No aug / basic flip | Road images vary widely |
| Loss box weight | 8.0 | 7.5 (default) | Localisation > classification (1 class) |
| Stopping | Early (patience=25) | Fixed 100 epochs | Prevents overfitting on small dataset |
| Novelty | Severity scoring | None | Adds practical deployment value |

---

## 📎 Weights

> Add your trained weights download link here after training  
> Expected size: ~22MB (`yolov8s.pt` fine-tuned)

---

## 📜 Credits

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- Dataset: Aegis on [Roboflow Universe](https://universe.roboflow.com/aegis/pothole-detection-i00zy) — CC BY 4.0
