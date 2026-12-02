# ClearSight 🌧 — All-Weather Object Detection

> **Team HackNova | Next Gen Buildathon Chapter 2**  
> Domain: Artificial Intelligence & Intelligent Systems | Focus: AI-based Computer Vision

A single, camera-only detector that stays accurate across **fog, rain, night, glare, and mixed conditions** — without retraining per condition and without extra sensors.

---

## 🧠 Core Idea

> **Don't enhance the image. Adapt the features.**

```
Image → ConditionEstimator → z [fog, rain, night, glare] severity vector
      → YOLOv8n backbone (with CAFM FiLM hooks at 4 stages)
      → Neck (PAN-FPN) + Detection Head → Boxes
```

Traditional pipelines dehaze/denoise the image first — these are tuned for human eyes, not detectors, and add noise artefacts. ClearSight instead estimates the degradation type and shifts/scales the backbone *feature maps* directly (FiLM-style), restoring what the detector needs.

---

## 📂 Project Structure

```
clearsight/
├── config/
│   └── clearsight.yaml          # All hyperparameters
├── src/
│   ├── degradation/
│   │   └── weather.py           # Fog / rain / night / glare synthesis
│   ├── model/
│   │   ├── cafm.py              # FiLM-based feature modulation
│   │   ├── condition_estimator.py  # Tiny CNN + physics cues → z
│   │   └── clearsight.py        # Full model (YOLO + CAFM hooks + TTA)
│   ├── data/
│   │   └── dataset.py           # ClearSightDataset + DegradationCallback
│   ├── training/
│   │   └── trainer.py           # Phase1Trainer / Phase2Trainer
│   └── utils/
│       └── visualization.py     # Demo plots + side-by-side comparison
├── train.py                     # Training entry point
├── detect.py                    # Inference on image / video / webcam
└── demo.py                      # 🎬 Hackathon demo — the killer visual
```

---

## ⚡ Quick Start

### 1. Install

```bash
pip install -r requirements.txt
```

> GPU recommended (CUDA 11.8+). CPU works for the demo.

---

### 2. Run the Demo (< 2 minutes, no training needed)

```bash
# Download YOLOv8n weights automatically on first run
python demo.py --image your_image.jpg --save
```

This shows baseline YOLOv8n vs ClearSight across **5 weather conditions** side-by-side and saves the panels to `results/demo/`.

---

### 3. Phase 1 Training — Fine-tune on Degraded Data

```bash
# Quick 24-h hackathon run (coco128 = 128 images, downloads automatically)
python train.py --phase 1 --data coco128.yaml --epochs 10 --batch 8

# Full training
python train.py --phase 1 --data your_dataset.yaml --epochs 20 --batch 16
```

Every training batch is degraded on-the-fly via the `DegradationCallback` — no pre-processing needed, infinite variety.

---

### 4. Phase 2 Training — CAFM Fine-tuning

```bash
python train.py --phase 2 \
  --weights runs/phase1/clearsight_p1/weights/best.pt \
  --data    path/to/images/train \
  --epochs  10
```

Only the CAFM layers and ConditionEstimator are trained (backbone frozen). Takes ~5 min on a mid-range GPU.

---

### 5. Inference

```bash
# Single image
python detect.py --source image.jpg --weights runs/phase1/.../best.pt --save

# Video file
python detect.py --source video.mp4 --weights ... --show

# Webcam with Test-Time Adaptation
python detect.py --source 0 --weights ... --tta

# Baseline comparison (plain YOLOv8, no CAFM)
python detect.py --source image.jpg --weights yolov8n.pt --baseline-only
```

---

## 🏗️ Architecture

### Condition Estimator
| Component | Detail |
|---|---|
| Hand-crafted cues | Dark-channel prior (fog), FFT high-freq ratio (clarity), brightness (night), contrast |
| Tiny CNN | 3× Conv2D + BN + ReLU + AdaptiveAvgPool → 1024-d embedding |
| Fusion MLP | (1024 + 4) → 128 → 4 (Sigmoid) |
| Output | z ∈ [0,1]^4 — continuous severity for [fog, rain, low_light, glare] |

### CAFM (FiLM Layers)
Injected via PyTorch forward hooks after backbone stages 2, 4, 6, 9:
```
output = γ(z) ⊙ features + β(z)
```
`γ` and `β` are small MLPs (`condition_dim → 64 → C`).  
Initialised to identity (`γ=1`, `β=0`) so training starts from YOLO's existing features.

### Training Losses
| Loss | Used in | Purpose |
|---|---|---|
| Detection (v8DetectionLoss) | Phase 1 + 2 | Standard YOLO box/cls loss |
| Consistency (MSE) | Phase 2 | Student CAFM features ≈ clean teacher features |

### Test-Time Adaptation
Entropy-based BN adaptation (TENT-style): only BatchNorm affine params update per frame — no labels needed.

---

## 📊 Benchmarks (Target)

| Dataset | Condition | Baseline mAP | ClearSight mAP |
|---|---|---|---|
| ACDC val | Fog | ~28 | ~38 (target) |
| ACDC val | Night | ~31 | ~40 (target) |
| ACDC val | Rain | ~26 | ~35 (target) |
| ExDark | Low-light | ~40 | ~48 (target) |
| RTTS | Haze (TTA) | ~30 | ~37 (target) |

---

## 🗂️ Public Datasets for Validation

| Dataset | Conditions | Labels | Link |
|---|---|---|---|
| ACDC | Fog, Rain, Night, Snow | ✅ | [acdc.vision.ee.ethz.ch](https://acdc.vision.ee.ethz.ch) |
| RTTS | Haze | ❌ (TTA) | [github.com/Li-Chongyi/RTTS](https://github.com/Li-Chongyi/RTTS) |
| ExDark | Low-light | ✅ | [github.com/cs-chan/Exclusively-Dark-Image-Dataset](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset) |
| DAWN | Fog/Rain/Snow/Sand | ✅ | [paperswithcode.com/dataset/dawn](https://paperswithcode.com/dataset/dataset-dawn) |
| BDD100K | Mixed driving | ✅ | [bdd-data.berkeley.edu](https://bdd-data.berkeley.edu) |

---

## 🚀 Roadmap

```
Phase 1 (24h hackathon)  → Prototype: YOLO baseline + degradation pipeline + CAFM layers
Phase 2 (Benchmark)      → Validate on ACDC, DAWN, ExDark, RTTS; per-condition mAP ablation
Phase 3 (Edge)           → INT8 / TensorRT on Jetson-class boards; 30+ FPS target
Phase 4 (Pilot)          → Field trials: vehicles + traffic cameras + feedback loop
```

---

## 👥 Team HackNova

**Next Gen Buildathon Chapter 2** | Team ID: `26NGB20231`  
Domain: 02 — Artificial Intelligence & Intelligent Systems  
Build type: Software

---

## 📄 License

MIT — open-source model and benchmark toolkit for the community.
