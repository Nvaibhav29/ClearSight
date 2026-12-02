"""
ClearSight Demo v2 — Honest fair comparison.

Baseline  : yolov8n.pt (original, trained on clean COCO images only)
ClearSight: clearsight_weather.pt (same 80 classes, trained with weather augmentation)

Both models run on the SAME degraded test image.
Same classes. Same architecture. Different training data.
ClearSight should detect MORE because it learned to see through bad weather.

Usage:
    python demo_v2.py --image your_road_image.jpg --clearsight runs/option_a/clearsight_weather/weights/best.pt
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.degradation.weather import degrade_image

DEMO_CONDITIONS = [
    ("fog",       0.65),
    ("rain",      0.65),
    ("low_light", 0.70),
    ("glare",     0.60),
    ("mixed",     0.60),
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--image",      type=str, required=True, help="Input road image")
    p.add_argument("--clearsight", type=str, required=True, help="Path to clearsight_weather.pt")
    p.add_argument("--baseline",   type=str, default="yolov8n.pt")
    p.add_argument("--conf",       type=float, default=0.25)
    p.add_argument("--iou",        type=float, default=0.45)
    p.add_argument("--imgsz",      type=int,   default=640)
    p.add_argument("--out",        type=str,   default=r"C:\build a thon\clearsight\results\demo_v2")
    return p.parse_args()


def run_model(model, img_bgr, conf, iou, imgsz):
    results = model.predict(img_bgr, conf=conf, iou=iou, imgsz=imgsz, verbose=False)
    r = results[0]
    n = len(r.boxes) if r.boxes else 0
    annotated = cv2.cvtColor(r.plot(), cv2.COLOR_BGR2RGB)
    return annotated, n


def make_panel(clean_rgb, degraded_rgb, base_ann, cs_ann,
               base_n, cs_n, condition, severity, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.patch.set_facecolor("#111111")

    titles = [
        ("Original (clean)", clean_rgb),
        (f"Degraded ({condition}, sev={severity:.2f})", degraded_rgb),
        (f"Baseline yolov8n — {base_n} detections", base_ann),
        (f"ClearSight (weather-trained) — {cs_n} detections", cs_ann),
    ]

    colors = ["#aaaaaa", "#ff9933", "#ff4444", "#33cc55"]
    for ax, (title, img), color in zip(axes.flat, titles, colors):
        ax.imshow(img)
        ax.set_title(title, color=color, fontsize=11, fontweight="bold", pad=6)
        ax.axis("off")

    # Result banner
    if cs_n > base_n:
        banner = f"✅ ClearSight detects {cs_n - base_n} MORE objects in {condition}"
        bcolor = "#33cc55"
    elif cs_n == base_n:
        banner = f"= Equal detections in {condition} ({cs_n} each)"
        bcolor = "#ffcc00"
    else:
        banner = f"⚠ Baseline detects more in {condition} ({base_n} vs {cs_n})"
        bcolor = "#ff4444"

    fig.suptitle(
        f"ClearSight All-Weather Detection  |  {banner}",
        color=bcolor, fontsize=13, fontweight="bold", y=0.02
    )

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_path), dpi=120, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  💾 Saved → {out_path}")


def main():
    args = parse_args()
    from ultralytics import YOLO

    print("\n" + "=" * 60)
    print("  ClearSight Demo v2 — Fair Comparison")
    print("=" * 60)
    print(f"  Baseline  : {args.baseline}")
    print(f"  ClearSight: {args.clearsight}")
    print(f"  Image     : {args.image}")
    print("=" * 60 + "\n")

    baseline   = YOLO(args.baseline)
    clearsight = YOLO(args.clearsight)

    img_bgr = cv2.imread(args.image)
    if img_bgr is None:
        print(f"ERROR: cannot read {args.image}")
        sys.exit(1)
    img_bgr   = cv2.resize(img_bgr, (args.imgsz, args.imgsz))
    img_rgb   = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_float = img_rgb.astype(np.float32) / 255.0

    # Baseline on clean image for reference
    base_clean, base_clean_n = run_model(baseline, img_bgr, args.conf, args.iou, args.imgsz)
    cs_clean, cs_clean_n     = run_model(clearsight, img_bgr, args.conf, args.iou, args.imgsz)
    print(f"On CLEAN image:")
    print(f"  Baseline  : {base_clean_n} detections")
    print(f"  ClearSight: {cs_clean_n} detections\n")

    summary = []

    for condition, severity in DEMO_CONDITIONS:
        print(f"🌦  {condition.upper()} (severity={severity:.2f})")

        deg_float, _, _ = degrade_image(img_float, condition=condition,
                                        severity=severity, p=1.0)
        deg_uint8 = (deg_float * 255).clip(0, 255).astype(np.uint8)
        deg_bgr   = cv2.cvtColor(deg_uint8, cv2.COLOR_RGB2BGR)

        base_ann, base_n = run_model(baseline,   deg_bgr, args.conf, args.iou, args.imgsz)
        cs_ann,   cs_n   = run_model(clearsight, deg_bgr, args.conf, args.iou, args.imgsz)

        print(f"  Baseline  : {base_n} detections")
        print(f"  ClearSight: {cs_n} detections")
        diff = cs_n - base_n
        print(f"  Difference: {'+' if diff >= 0 else ''}{diff}\n")

        summary.append((condition, severity, base_n, cs_n))

        out_path = Path(args.out) / f"{condition}.png"
        make_panel(img_rgb, deg_uint8, base_ann, cs_ann,
                   base_n, cs_n, condition, severity, out_path)

    # Summary table
    print("=" * 60)
    print(f"{'Condition':<14} {'Severity':<10} {'Baseline':<12} {'ClearSight':<12} {'Diff'}")
    print("-" * 60)
    total_base = total_cs = 0
    for cond, sev, bn, cn in summary:
        diff = cn - bn
        total_base += bn
        total_cs   += cn
        sign = "+" if diff >= 0 else ""
        print(f"{cond:<14} {sev:<10.2f} {bn:<12} {cn:<12} {sign}{diff}")
    print("-" * 60)
    print(f"{'TOTAL':<14} {'':<10} {total_base:<12} {total_cs:<12} {'+' if total_cs >= total_base else ''}{total_cs - total_base}")
    print("=" * 60)
    print(f"\n📁 Results saved to: {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
