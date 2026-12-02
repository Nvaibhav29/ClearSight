"""
ClearSight — 01 · Condition Estimator ("Weather Inspector") CLI
================================================================
Inspects images, folders, video files, or a live webcam stream and predicts
the continuous weather severity vector without weather labels:

    z = [fog, rain, low_light, glare]  in [0, 1]^4

Usage:
    # Single image
    python estimate_condition.py --source data/demo_images/foggy_road.jpg --save

    # Directory of images
    python estimate_condition.py --source data/demo_images --save

    # Live webcam weather inspector
    python estimate_condition.py --source 0
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model.condition_estimator import CONDITION_NAMES, ConditionEstimator

SUPPORTED_IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SUPPORTED_VID_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
DEFAULT_CE_CKPT = ROOT / "runs" / "condition_estimator" / "best_ce.pt"


def parse_args():
    p = argparse.ArgumentParser(description="ClearSight Weather Inspector (Condition Estimator)")
    p.add_argument("--source", type=str, default=None,
                   help="Image path, folder, video file, or webcam index (e.g. 0). If omitted, opens file picker.")
    p.add_argument("--pick", action="store_true",
                   help="Open a file picker dialog to select an image")
    p.add_argument("--weights", type=str, default=str(DEFAULT_CE_CKPT),
                   help="Path to trained ConditionEstimator checkpoint (.pt)")
    p.add_argument("--threshold", type=float, default=0.35,
                   help="Activation threshold for reporting active conditions")
    p.add_argument("--device", type=str, default="", help="cuda / cpu (auto if empty)")
    p.add_argument("--save", action="store_true", help="Save visual inspector panels")
    p.add_argument("--out-dir", type=str, default=str(ROOT / "results" / "condition_estimator"))
    p.add_argument("--show", action="store_true", help="Display OpenCV window")
    return p.parse_args()


def load_estimator(weights_path: str, device: str) -> ConditionEstimator:
    wp = Path(weights_path)
    if wp.exists():
        model = ConditionEstimator.load(wp, map_location=device).to(device)
        print(f"[ConditionEstimator] Loaded trained checkpoint: {wp}")
    else:
        model = ConditionEstimator().to(device)
        model.eval()
        print(
            f"[ConditionEstimator] WARNING: Checkpoint not found at {wp}.\n"
            "  Using untrained weights — run `python train_condition_estimator.py` first "
            "for calibrated severity predictions."
        )
    return model


def render_inspector_panel(img_bgr: np.ndarray, report: dict, title: str = "") -> np.ndarray:
    """Create a dark-theme Weather Inspector panel (image + severity bars + physics cues)."""
    h, w = 360, 480
    img_resized = cv2.resize(img_bgr, (w, h))

    panel_w = 420
    panel = np.full((h, panel_w, 3), 24, dtype=np.uint8)

    def put(text, pos, color=(235, 235, 235), scale=0.55, thick=1):
        cv2.putText(panel, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)

    put("01 . CONDITION ESTIMATOR", (18, 32), (80, 210, 255), 0.65, 2)
    put(f"Detected: {report['label'].upper()}", (18, 60), (100, 240, 140), 0.55, 1)
    if title:
        put(title[:42], (18, 82), (160, 160, 160), 0.42, 1)

    bar_colors = {
        "fog": (230, 210, 160),
        "rain": (235, 160, 80),
        "low_light": (80, 165, 255),
        "glare": (70, 245, 245),
    }

    y0 = 112
    for i, name in enumerate(CONDITION_NAMES):
        val = report["scores"][name]
        y = y0 + i * 44
        label = name.replace("_", " ").title()
        put(f"{label:<10}", (18, y), (220, 220, 220), 0.52, 1)

        bx, by, bw, bh = 135, y - 14, 210, 18
        cv2.rectangle(panel, (bx, by), (bx + bw, by + bh), (55, 55, 65), -1)
        fill_w = int(bw * np.clip(val, 0.0, 1.0))
        cv2.rectangle(panel, (bx, by), (bx + fill_w, by + bh), bar_colors[name], -1)
        cv2.rectangle(panel, (bx, by), (bx + bw, by + bh), (110, 110, 125), 1)
        put(f"{val:.2f}", (bx + bw + 12, y), (255, 255, 255), 0.52, 1)

    z_str = ", ".join(f"{v:.2f}" for v in report["z"])
    put(f"z = [{z_str}]", (18, 294), (255, 220, 120), 0.50, 1)

    cues = report["cues"]
    put(
        f"DCP:{cues['dark_channel_prior']:.2f}  "
        f"FFT-def:{cues['fft_hf_deficit']:.2f}  "
        f"Dark:{cues['brightness_deficit']:.2f}  "
        f"Ctr:{cues['local_contrast']:.2f}",
        (18, 330),
        (170, 175, 185),
        0.40,
        1,
    )

    return np.hstack([img_resized, panel])


def print_report(name: str, report: dict, elapsed_ms: float) -> None:
    z_fmt = ", ".join(f"{v:.2f}" for v in report["z"])
    print(f"\n[{name}] ({elapsed_ms:.1f} ms)")
    print(f"  {'Condition':<12} {'Severity':>8}")
    print(f"  {'-' * 22}")
    for cond in CONDITION_NAMES:
        print(f"  {cond.replace('_', ' ').title():<12} {report['scores'][cond]:>8.2f}")
    print(f"  z = [{z_fmt}]  |  Active: {report['label']}")


def inspect_image(path: Path, model: ConditionEstimator, args, out_dir: Path) -> None:
    img_bgr = cv2.imread(str(path))
    if img_bgr is None:
        print(f"[ConditionEstimator] Could not read image: {path}")
        return

    t0 = time.perf_counter()
    report = model.inspect(img_bgr, is_bgr=True, threshold=args.threshold)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print_report(path.name, report, dt_ms)

    if args.save or args.show:
        vis = render_inspector_panel(img_bgr, report, title=path.name)
        if args.save:
            out_dir.mkdir(parents=True, exist_ok=True)
            save_path = out_dir / f"{path.stem}_condition.png"
            cv2.imwrite(str(save_path), vis)
            print(f"  Saved panel -> {save_path}")
        if args.show:
            cv2.imshow("ClearSight — Condition Estimator", vis)
            cv2.waitKey(0)


def inspect_stream(source, model: ConditionEstimator, args, out_dir: Path) -> None:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ConditionEstimator] Could not open video/camera source: {source}")
        return

    writer = None
    if args.save:
        out_dir.mkdir(parents=True, exist_ok=True)
        name = Path(source).stem if isinstance(source, str) else "webcam"
        out_path = out_dir / f"{name}_condition.mp4"
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
        writer = cv2.VideoWriter(
            str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (900, 360)
        )
        print(f"[ConditionEstimator] Saving annotated stream -> {out_path}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        report = model.inspect(frame, is_bgr=True, threshold=args.threshold)
        vis = render_inspector_panel(frame, report)
        if writer is not None:
            writer.write(vis)
        if args.show or isinstance(source, int):
            cv2.imshow("ClearSight — Condition Estimator", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


def pick_image_file() -> str | None:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    file_path = filedialog.askopenfilename(
        title="Select an image to inspect weather condition",
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All files", "*.*")],
    )
    root.destroy()
    return file_path or None


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_estimator(args.weights, device)
    out_dir = Path(args.out_dir)

    src = args.source
    if args.pick or src is None:
        src = pick_image_file()
        if not src:
            print("[ConditionEstimator] No image selected.")
            return
        args.show = True if not args.save else args.show
    if src.isdigit():
        inspect_stream(int(src), model, args, out_dir)
        return

    sp = Path(src)
    if sp.is_dir():
        imgs = [p for p in sorted(sp.rglob("*")) if p.suffix.lower() in SUPPORTED_IMG_EXT]
        print(f"[ConditionEstimator] Inspecting {len(imgs)} images in {sp}")
        for img_path in imgs:
            inspect_image(img_path, model, args, out_dir)
        if args.show:
            cv2.destroyAllWindows()
    elif sp.suffix.lower() in SUPPORTED_VID_EXT:
        inspect_stream(str(sp), model, args, out_dir)
    elif sp.suffix.lower() in SUPPORTED_IMG_EXT:
        inspect_image(sp, model, args, out_dir)
        if args.show:
            cv2.destroyAllWindows()
    else:
        print(f"[ConditionEstimator] Unsupported source: {src}")


if __name__ == "__main__":
    main()
