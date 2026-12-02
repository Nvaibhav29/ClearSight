"""
ClearSight — Multi-Image Demo Runner
Runs baseline vs ClearSight on all demo images (NOT from training dataset).
Saves comparison PNGs and prints a summary table.

Usage:
    python run_demo.py --clearsight "runs\option_a\clearsight_bdd100k\weights\best.pt"
"""

import sys
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# Each image is paired with ONE weather condition already applied
# (clean version + pre-degraded version saved by prepare_demo_images.py)
DEMO_IMAGES_CONDITIONS = [
    (ROOT / "data" / "demo_images" / "demo_1_pedestrians_clean.jpg", "fog",       0.75),
    (ROOT / "data" / "demo_images" / "demo_2_bikes_clean.jpg",       "rain",      0.70),
    (ROOT / "data" / "demo_images" / "demo_3_cyclists_clean.jpg",    "low_light", 0.80),
    (ROOT / "data" / "demo_images" / "demo_4_intersection_clean.jpg","glare",     0.70),
    (ROOT / "data" / "demo_images" / "demo_5_delhi_clean.jpg",       "mixed",     0.65),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clearsight", required=True)
    ap.add_argument("--baseline",   default="yolov8n.pt")
    ap.add_argument("--conf",       type=float, default=0.25)
    ap.add_argument("--out",        default=r"C:\build a thon\clearsight\results\final_demo")
    args = ap.parse_args()

    # Import after argparse so errors show cleanly
    import cv2
    import numpy as np
    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ultralytics import YOLO
    from src.degradation.weather import degrade_image

    baseline   = YOLO(args.baseline)
    clearsight = YOLO(args.clearsight)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    grand_base = 0
    grand_cs   = 0
    best_win   = ("", 0)   # (filename, diff) — biggest ClearSight win

    print("\n" + "=" * 70)
    print("  ClearSight Final Demo — External Images (not from training set)")
    print("=" * 70)

    for img_path, condition, severity in DEMO_IMAGES_CONDITIONS:
        if not img_path.exists():
            print(f"  SKIP (not found): {img_path.name}")
            continue

        img_bgr   = cv2.imread(str(img_path))
        img_bgr   = cv2.resize(img_bgr, (640, 640))
        img_rgb   = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_float = img_rgb.astype("float32") / 255.0

        print(f"\n📷  {img_path.name}  →  {condition} (sev={severity})")
        print(f"    {'Baseline':>10} {'ClearSight':>12} {'Diff':>8}")
        print(f"    {'-'*32}")

        img_base = img_cs = 0

        if True:  # single condition per image
            # Degrade
            deg_float, _, _ = degrade_image(img_float, condition=condition,
                                            severity=severity, p=1.0)
            deg_uint8 = (deg_float * 255).clip(0, 255).astype("uint8")
            deg_bgr   = cv2.cvtColor(deg_uint8, cv2.COLOR_RGB2BGR)

            # Inference
            br = baseline.predict(deg_bgr,   conf=args.conf, verbose=False)[0]
            cr = clearsight.predict(deg_bgr, conf=args.conf, verbose=False)[0]
            bn = len(br.boxes) if br.boxes else 0
            cn = len(cr.boxes) if cr.boxes else 0
            diff = cn - bn
            sign = "+" if diff >= 0 else ""
            flag = "✅" if diff > 0 else ("=" if diff == 0 else "⚠️")

            print(f"    {condition:<12} {bn:>10} {cn:>12} {sign+str(diff):>7}  {flag}")
            img_base += bn
            img_cs   += cn

            # Save panel for this condition+image
            base_ann = cv2.cvtColor(br.plot(), cv2.COLOR_BGR2RGB)
            cs_ann   = cv2.cvtColor(cr.plot(), cv2.COLOR_BGR2RGB)

            fig, axes = plt.subplots(1, 3, figsize=(18, 5))
            fig.patch.set_facecolor("#111")
            panels = [
                (f"Degraded — {condition}  sev={severity:.2f}", deg_uint8, "#ff9933"),
                (f"Baseline yolov8n — {bn} detections",          base_ann,  "#ff4444"),
                (f"ClearSight — {cn} detections",                 cs_ann,    "#33cc55"),
            ]
            for ax, (title, img, col) in zip(axes, panels):
                ax.imshow(img)
                ax.set_title(title, color=col, fontsize=11, fontweight="bold")
                ax.axis("off")

            if diff > 0:
                banner = f"ClearSight +{diff} MORE in {condition}"
                bc = "#33cc55"
            elif diff == 0:
                banner = f"Equal ({cn}) in {condition}"
                bc = "#ffcc00"
            else:
                banner = f"Baseline +{abs(diff)} more in {condition}"
                bc = "#ff4444"

            fig.suptitle(f"ClearSight Demo  |  {banner}  |  Image: {img_path.stem}",
                         color=bc, fontsize=12, fontweight="bold", y=0.02)
            plt.tight_layout(rect=[0, 0.05, 1, 1])
            save_path = out_dir / f"{img_path.stem}_{condition}.png"
            plt.savefig(str(save_path), dpi=110, bbox_inches="tight", facecolor="#111")
            plt.close()

        total_diff = img_cs - img_base
        grand_base += img_base
        grand_cs   += img_cs
        sign = "+" if total_diff >= 0 else ""
        print(f"    {'─'*44}")
        print(f"    {'TOTAL':<12} {img_base:>10} {img_cs:>12} {sign+str(total_diff):>7}")

        if total_diff > best_win[1]:
            best_win = (img_path.name, total_diff)

    # Grand summary
    grand_diff = grand_cs - grand_base
    sign = "+" if grand_diff >= 0 else ""
    print("\n" + "=" * 70)
    print(f"  GRAND TOTAL   Baseline: {grand_base}   ClearSight: {grand_cs}   Diff: {sign}{grand_diff}")
    print(f"  Best single image win: {best_win[0]} (+{best_win[1]} objects)")
    print(f"\n  Results saved to: {out_dir.resolve()}")
    print("=" * 70)


if __name__ == "__main__":
    main()
