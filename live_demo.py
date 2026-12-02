"""
ClearSight — Live Webcam Demo
Team HackNova | Next Gen Buildathon Chapter 2 | Team ID: 26NGB20231

Side-by-side: Baseline YOLOv8n vs ClearSight (weather-trained)
Both run on the SAME weather-degraded webcam frame in real-time.

Controls:
  1  →  Fog
  2  →  Rain
  3  →  Low Light
  4  →  Glare
  5  →  Mixed (fog + rain)
  0  →  No weather (clean)
  +  →  Increase severity
  -  →  Decrease severity
  q  →  Quit
"""

import sys
import time
import random
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO

# ── GPU setup ─────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_HALF = False  # TF32 fused FP32 is faster at batch=1 on Ampere/Blackwell and avoids deprecation spam
if DEVICE == "cuda":
    torch.set_float32_matmul_precision("high")

# Match COCO road classes to BDD100K road classes for a fair side-by-side comparison
COCO_ROAD_MAP = {
    0: "person",
    1: "bike",          # COCO: bicycle
    2: "car",
    3: "motor",         # COCO: motorcycle
    5: "bus",
    6: "train",
    7: "truck",
    9: "traffic light",
    11: "traffic sign", # COCO: stop sign
}
COCO_ROAD_IDS = list(COCO_ROAD_MAP.keys())

# Symmetric confidence cutoffs for small noisy background classes
CLASS_MIN_CONF = {
    "traffic light": 0.45,
    "traffic sign": 0.35,
}

print(f"Device : {DEVICE}")
if DEVICE == "cuda":
    print(f"GPU    : {torch.cuda.get_device_name(0)}")

# ── Weather engine (GPU-native) ───────────────────────────────────────────────

def apply_fog(x: torch.Tensor, sev: float) -> torch.Tensor:
    B, C, H, W = x.shape
    dev = x.device
    rows = torch.linspace(1.0, 0.1, H, device=dev).view(1, 1, H, 1).expand(B, 1, H, W)
    beta = sev * 3.5 + 0.3
    t = torch.exp(-beta * rows)
    A = torch.tensor([0.88, 0.90, 0.92], device=dev).view(1, 3, 1, 1)
    return (x * t + A * (1 - t)).clamp(0, 1)


def apply_rain(x: torch.Tensor, sev: float) -> torch.Tensor:
    B, C, H, W = x.shape
    dev = x.device

    # Desaturate + darken overall (wet look)
    veil = sev * 0.20
    x = x * (1 - veil) + veil * 0.4

    # Heavy streak density — clearly visible
    density = 0.004 + sev * 0.008   # was 0.0003+0.001, now 10-15x more
    seeds = (torch.rand(B, 1, H, W, device=dev) < density).float()

    # Longer vertical streaks
    ksize = max(15, int(sev * 40) | 1)
    kernel = torch.zeros(1, 1, ksize, 1, device=dev)
    kernel[0, 0, :, 0] = 1.0
    kernel /= kernel.sum()

    streaks = F.conv2d(seeds, kernel, padding=(ksize // 2, 0))[..., :H, :W]
    streaks = streaks.clamp(0, 1) * (0.5 + sev * 0.5)   # bright streaks

    # Blue-white rain colour
    rain_col = torch.tensor([0.70, 0.80, 0.95], device=dev).view(1, 3, 1, 1)
    streak_rgb = streaks.expand(B, 3, H, W) * rain_col
    alpha = (streaks * 0.8).expand(B, 3, H, W)

    return (x * (1 - alpha) + streak_rgb * alpha).clamp(0, 1)


def apply_lowlight(x: torch.Tensor, sev: float) -> torch.Tensor:
    dev = x.device
    gamma = 2.2
    linear = x.clamp(1e-6, 1.0) ** gamma
    exposure = 1.0 - sev * 0.75
    linear = linear * exposure
    k = sev * 0.08 + 0.005
    noise = torch.randn_like(linear) * torch.sqrt(torch.tensor(k, device=dev) * linear + 1e-6)
    linear = (linear + noise).clamp(0, 1)
    gain = min(1.0 / max(exposure, 0.1), 4.0)
    linear = (linear * gain * 0.6).clamp(0, 1)
    out = linear ** (1.0 / gamma)
    cool = torch.tensor([0.92, 0.95, 1.0], device=dev).view(1, 3, 1, 1)
    out = out * cool
    gray = out.mean(dim=1, keepdim=True)
    return (out * (1 - sev * 0.3) + gray * sev * 0.3).clamp(0, 1)


def apply_glare(x: torch.Tensor, sev: float) -> torch.Tensor:
    B, C, H, W = x.shape
    dev = x.device
    out = x.clone()
    cx, cy = W // 2 + random.randint(-W // 4, W // 4), H // 3
    yy = torch.arange(H, device=dev).float().view(H, 1)
    xx = torch.arange(W, device=dev).float().view(1, W)
    d2 = (yy - cy) ** 2 + (xx - cx) ** 2
    radius = H * (0.1 + sev * 0.15)
    halo = torch.exp(-d2 / (2 * radius ** 2)).view(1, 1, H, W).expand(B, 3, H, W)
    out = (out + halo * sev * 0.85).clamp(0, 1)
    veil = sev * 0.12
    return (out + veil).clamp(0, 1)


def apply_mixed(x: torch.Tensor, sev: float) -> torch.Tensor:
    x = apply_fog(x, sev * 0.6)
    x = apply_rain(x, sev * 0.5)
    return x


WEATHER_FNS = {
    "fog":       apply_fog,
    "rain":      apply_rain,
    "low_light": apply_lowlight,
    "glare":     apply_glare,
    "mixed":     apply_mixed,
    "clean":     None,
}

CONDITION_NAMES = ["clean", "fog", "rain", "low_light", "glare", "mixed"]


def degrade_frame(frame_bgr: np.ndarray, condition: str, severity: float) -> np.ndarray:
    """Apply weather to a BGR uint8 frame. Returns BGR uint8."""
    if condition == "clean" or WEATHER_FNS[condition] is None:
        return frame_bgr
    # BGR → RGB float tensor [1,3,H,W]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out = WEATHER_FNS[condition](t, severity)
    out_np = (out[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    return cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)


# ── Inference ─────────────────────────────────────────────────────────────────

def run_inference(
    model,
    frame_bgr: np.ndarray,
    conf: float = 0.25,
    is_baseline: bool = False,
    box_color=(60, 200, 60),
):
    """Run model on BGR frame with fair road-class filtering. Returns annotated BGR + count."""
    cls_filter = COCO_ROAD_IDS if is_baseline else None
    results = model.predict(
        frame_bgr,
        conf=conf,
        classes=cls_filter,
        device=DEVICE,
        verbose=False,
    )
    r = results[0]
    annotated = frame_bgr.copy()
    kept = 0
    if r.boxes is not None and len(r.boxes) > 0:
        xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy()
        names = r.names
        for (x1, y1, x2, y2), sc, cid in zip(xyxy, confs, clss):
            cls_id = int(cid)
            if is_baseline:
                if cls_id not in COCO_ROAD_MAP:
                    continue
                label = COCO_ROAD_MAP[cls_id]
            else:
                label = str(names.get(cls_id, cls_id))
            if float(sc) < CLASS_MIN_CONF.get(label, 0.0):
                continue
            kept += 1
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            cv2.rectangle(annotated, p1, p2, box_color, 2)
            txt = f"{label} {float(sc):.2f}"
            cv2.putText(annotated, txt, (p1[0], max(14, p1[1] - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, box_color, 1, cv2.LINE_AA)
    return annotated, kept


# ── UI helpers ────────────────────────────────────────────────────────────────

COLORS = {
    "baseline":   (60,  60,  220),   # red-ish
    "clearsight": (60,  200, 60),    # green
    "condition":  (40,  200, 220),   # yellow
    "fps":        (200, 200, 200),   # grey
}

def put_label(img, text, pos, color, scale=0.6, thickness=2):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


def build_display(clean_frame, deg_frame, base_ann, cs_ann,
                  base_n, cs_n, condition, severity, fps):
    H, W = clean_frame.shape[:2]

    # Header bar per panel
    def add_header(panel, title, n_det, color):
        bar = np.zeros((40, W, 3), dtype=np.uint8)
        bar[:] = (30, 30, 30)
        put_label(bar, title, (8, 28), color, scale=0.65, thickness=2)
        det_text = f"{n_det} objects"
        put_label(bar, det_text, (W - 120, 28), color, scale=0.65, thickness=2)
        return np.vstack([bar, panel])

    clean_panel = add_header(clean_frame.copy(),   "LIVE FEED (clean)",          0,      COLORS["fps"])
    deg_panel   = add_header(deg_frame.copy(),     f"{condition.upper()} sev={severity:.2f}", 0, COLORS["condition"])
    base_panel  = add_header(base_ann.copy(),      "BASELINE yolov8n",           base_n, COLORS["baseline"])
    cs_panel    = add_header(cs_ann.copy(),        "CLEARSIGHT (weather-trained)",cs_n,  COLORS["clearsight"])

    top_row    = np.hstack([clean_panel, deg_panel])
    bottom_row = np.hstack([base_panel,  cs_panel])
    grid       = np.vstack([top_row, bottom_row])

    # Footer
    diff = cs_n - base_n
    if condition == "clean":
        footer_text = f"[CLEAN]  Baseline: {base_n}  |  ClearSight: {cs_n}  |  FPS: {fps:.1f}"
        footer_col  = COLORS["fps"]
    elif diff > 0:
        footer_text = f"ClearSight detects {diff} MORE in {condition}!  |  FPS: {fps:.1f}"
        footer_col  = COLORS["clearsight"]
    elif diff == 0:
        footer_text = f"Equal ({cs_n} each) in {condition}  |  FPS: {fps:.1f}"
        footer_col  = (100, 200, 255)
    else:
        footer_text = f"Baseline detects more in {condition} ({base_n} vs {cs_n})  |  FPS: {fps:.1f}"
        footer_col  = COLORS["baseline"]

    footer = np.zeros((50, grid.shape[1], 3), dtype=np.uint8)
    footer[:] = (20, 20, 20)
    text_x = grid.shape[1] // 2 - len(footer_text) * 7
    put_label(footer, footer_text, (max(10, text_x), 33), footer_col, scale=0.75, thickness=2)

    # Controls hint
    ctrl = np.zeros((30, grid.shape[1], 3), dtype=np.uint8)
    ctrl[:] = (10, 10, 10)
    hint = "1=Fog  2=Rain  3=LowLight  4=Glare  5=Mixed  0=Clean  +/-=Severity  Q=Quit"
    put_label(ctrl, hint, (10, 20), (120, 120, 120), scale=0.45, thickness=1)

    return np.vstack([grid, footer, ctrl])


# ── Main loop ─────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clearsight", type=str,
                    default=str(ROOT / "runs" / "option_a" / "clearsight_bdd100k_v2" / "weights" / "best.pt"),
                    help="Path to ClearSight best.pt")
    ap.add_argument("--baseline",   type=str, default="yolov8n.pt")
    ap.add_argument("--cam",        type=int, default=0, help="Camera index")
    ap.add_argument("--conf",       type=float, default=0.25)
    ap.add_argument("--width",      type=int, default=640)
    ap.add_argument("--height",     type=int, default=360)
    args = ap.parse_args()

    cs_path = Path(args.clearsight)
    if not cs_path.exists():
        print(f"ERROR: ClearSight model not found at {cs_path}")
        print("Download best.pt from Kaggle and place it there.")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("  ClearSight Live Demo (Road-Class Matched Baseline vs ClearSight v2)")
    print(f"  Baseline  : {args.baseline} (COCO -> 9 BDD100K road classes)")
    print(f"  ClearSight: {cs_path}")
    print("=" * 60)

    # Load models
    print("Loading models...")
    baseline   = YOLO(args.baseline)
    clearsight = YOLO(str(cs_path))
    # Active warmup across target frame dimensions (triggers NMS + CUDA buffers)
    dummy = np.random.default_rng(42).integers(0, 256, (args.height, args.width, 3), dtype=np.uint8)
    for _ in range(3):
        baseline.predict(dummy,   conf=0.001, classes=COCO_ROAD_IDS, verbose=False, device=DEVICE)
        clearsight.predict(dummy, conf=0.001, verbose=False, device=DEVICE)
    print("Models loaded and warmed up ✅\n")

    # Open webcam
    cap = cv2.VideoCapture(args.cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, 60)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        print("ERROR: Cannot open camera")
        sys.exit(1)

    condition = "fog"
    severity  = 0.65
    fps_avg   = 0.0
    alpha_fps = 0.1   # EMA smoothing

    print("Camera open! Controls:")
    print("  1=Fog  2=Rain  3=Low Light  4=Glare  5=Mixed  0=Clean")
    print("  +/-  = severity   Q = quit\n")

    cv2.namedWindow("ClearSight Live Demo", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("ClearSight Live Demo", args.width * 2, args.height * 2 + 120)

    while True:
        t0 = time.perf_counter()

        ret, frame = cap.read()
        if not ret:
            print("Camera read failed")
            break

        frame = cv2.resize(frame, (args.width, args.height))

        # Degrade
        deg_frame = degrade_frame(frame, condition, severity)

        # Inference on DEGRADED frame (fair road-class matched baseline vs ClearSight)
        base_ann, base_n = run_inference(baseline,   deg_frame, args.conf, is_baseline=True,  box_color=COLORS["baseline"])
        cs_ann,   cs_n   = run_inference(clearsight, deg_frame, args.conf, is_baseline=False, box_color=COLORS["clearsight"])

        # FPS
        elapsed = time.perf_counter() - t0
        inst_fps = 1.0 / max(elapsed, 1e-6)
        fps_avg  = alpha_fps * inst_fps + (1 - alpha_fps) * fps_avg

        # Build display
        display = build_display(frame, deg_frame, base_ann, cs_ann,
                                base_n, cs_n, condition, severity, fps_avg)

        cv2.imshow("ClearSight Live Demo", display)

        key = cv2.waitKey(1) & 0xFF
        if   key == ord('q'): break
        elif key == ord('1'): condition = "fog";       print("→ Fog")
        elif key == ord('2'): condition = "rain";      print("→ Rain")
        elif key == ord('3'): condition = "low_light"; print("→ Low Light")
        elif key == ord('4'): condition = "glare";     print("→ Glare")
        elif key == ord('5'): condition = "mixed";     print("→ Mixed")
        elif key == ord('0'): condition = "clean";     print("→ Clean")
        elif key in (ord('+'), ord('=')): severity = min(1.0, severity + 0.05); print(f"Severity: {severity:.2f}")
        elif key == ord('-'):             severity = max(0.1, severity - 0.05); print(f"Severity: {severity:.2f}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nDone. Avg FPS: {fps_avg:.1f}")


if __name__ == "__main__":
    main()
