"""
ClearSight — Fair Demo Runner
- Applies ONE weather condition per image (moderate severity)
- Restricts baseline yolov8n to the same 10 BDD100K classes as ClearSight
  (person, car, bus, truck, bicycle, motorcycle, traffic light, stop sign)
- Saves side-by-side comparison PNGs
"""
import sys, argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# (clean_image, condition, severity)
DEMO = [
    (ROOT/"data"/"demo_images"/"demo_1_pedestrians_clean.jpg", "fog",       0.50),
    (ROOT/"data"/"demo_images"/"demo_2_bikes_clean.jpg",       "rain",      0.50),
    (ROOT/"data"/"demo_images"/"demo_3_cyclists_clean.jpg",    "low_light", 0.60),
    (ROOT/"data"/"demo_images"/"demo_4_intersection_clean.jpg","glare",     0.55),
    (ROOT/"data"/"demo_images"/"demo_5_delhi_clean.jpg",       "mixed",     0.50),
]

# COCO class IDs that roughly map to our 10 BDD100K classes
# person=0, bicycle=1, car=2, motorcycle=3, bus=5, truck=7,
# traffic light=9, stop sign=11
COCO_ROAD_CLASSES = {0, 1, 2, 3, 5, 7, 9, 11}

def filter_boxes(result, allowed_classes=None):
    if result.boxes is None:
        return 0
    if allowed_classes is None:
        return len(result.boxes)
    return sum(1 for c in result.boxes.cls.cpu().numpy()
               if int(c) in allowed_classes)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clearsight", required=True)
    ap.add_argument("--baseline",   default="yolov8n.pt")
    ap.add_argument("--conf",       type=float, default=0.20)
    ap.add_argument("--out",        default=r"C:\build a thon\clearsight\results\fair_demo")
    args = ap.parse_args()

    import cv2, numpy as np, matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ultralytics import YOLO
    from src.degradation.weather import degrade_image

    baseline   = YOLO(args.baseline)
    clearsight = YOLO(args.clearsight)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    grand_base = grand_cs = 0

    print("\n" + "="*70)
    print("  ClearSight Fair Demo  |  Baseline filtered to road classes only")
    print("="*70)

    for img_path, condition, severity in DEMO:
        if not img_path.exists():
            print(f"  SKIP: {img_path.name}")
            continue

        img_bgr   = cv2.imread(str(img_path))
        img_bgr   = cv2.resize(img_bgr, (640, 640))
        img_rgb   = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_float = img_rgb.astype("float32") / 255.0

        # Apply weather
        deg_float, _, _ = degrade_image(img_float, condition=condition,
                                        severity=severity, p=1.0)
        deg_uint8 = (deg_float * 255).clip(0, 255).astype("uint8")
        deg_bgr   = cv2.cvtColor(deg_uint8, cv2.COLOR_RGB2BGR)

        # Inference
        br = baseline.predict(deg_bgr,   conf=args.conf, verbose=False)[0]
        cr = clearsight.predict(deg_bgr, conf=args.conf, verbose=False)[0]

        # Filter baseline to road classes only (fair comparison)
        bn = filter_boxes(br, COCO_ROAD_CLASSES)
        cn = filter_boxes(cr, None)   # ClearSight already road-only

        diff = cn - bn
        flag = "✅" if diff > 0 else ("=" if diff == 0 else "⚠️")
        sign = "+" if diff >= 0 else ""

        print(f"\n📷  {img_path.stem}  [{condition.upper()} sev={severity}]")
        print(f"    Baseline (road classes): {bn}  |  ClearSight: {cn}  |  Diff: {sign}{diff}  {flag}")

        grand_base += bn
        grand_cs   += cn

        # Save comparison PNG
        base_ann = cv2.cvtColor(br.plot(), cv2.COLOR_BGR2RGB)
        cs_ann   = cv2.cvtColor(cr.plot(), cv2.COLOR_BGR2RGB)

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.patch.set_facecolor("#111")
        for ax, (title, img_show, col) in zip(axes, [
            (f"Degraded — {condition}  sev={severity:.2f}", deg_uint8, "#ff9933"),
            (f"Baseline (road cls) — {bn} det",             base_ann,  "#ff4444"),
            (f"ClearSight — {cn} det",                      cs_ann,    "#33cc55"),
        ]):
            ax.imshow(img_show)
            ax.set_title(title, color=col, fontsize=11, fontweight="bold")
            ax.axis("off")

        bc = "#33cc55" if diff > 0 else ("#ffcc00" if diff == 0 else "#ff4444")
        banner = (f"ClearSight +{diff} MORE" if diff > 0
                  else (f"Equal ({cn})" if diff == 0
                        else f"Baseline +{abs(diff)} more"))
        fig.suptitle(f"ClearSight Demo  |  {banner}  |  {condition.upper()}",
                     color=bc, fontsize=12, fontweight="bold", y=0.02)
        plt.tight_layout(rect=[0, 0.05, 1, 1])
        plt.savefig(str(out_dir / f"{img_path.stem}_{condition}.png"),
                    dpi=110, bbox_inches="tight", facecolor="#111")
        plt.close()

    grand_diff = grand_cs - grand_base
    sign = "+" if grand_diff >= 0 else ""
    print("\n" + "="*70)
    print(f"  GRAND TOTAL  Baseline: {grand_base}  ClearSight: {grand_cs}  Diff: {sign}{grand_diff}")
    print(f"  Results → {out_dir.resolve()}")
    print("="*70)

if __name__ == "__main__":
    main()
