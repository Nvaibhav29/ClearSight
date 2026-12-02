"""
compare_switching_vs_clearsight.py
==================================
Compares TWO real pipelines end-to-end (Detection Count + Execution Time + Model Footprint):

Pipeline A — Weather Estimator + Per-Weather Model Switching:
  1. ConditionEstimator (best_ce.pt) estimates weather [fog, rain, low_light, glare]
  2. Routes to a dedicated public model matched as closely as possible to YOLOv8n / BDD100K:
       - fog       -> fog_umer.pt (umeraziz1002 fog vehicle YOLO)
       - low_light -> night_exdark.pt (dronefreak/exdark-yolov8n, 3.01M params)
       - rain      -> clearview_derain_unet.pth (ClearView UNet derainer) + bdd100k_yolov8n.pt (3.01M)
       - glare / clean / fallback -> bdd100k_yolov8n.pt (dronefreak/bdd100k-yolov8n, 3.01M)

Pipeline B — ClearSight Unified Model (Ours):
  - Single unified weather-trained YOLOv8n (runs/option_a/clearsight_bdd100k_v2/weights/best.pt, 3.01M params)
  - Zero weather estimation step, zero deraining preprocessing, zero model switching.

Measures:
  - Accurate CUDA-synchronized execution time (ms):
      * Switching Preloaded time: T_estimator + T_derain(if rain) + T_detector
      * Switching Dynamic-Load time: real single-GPU disk reload time when weather switches
      * ClearSight Single-Pass time: T_clearsight
  - Road-object detection counts (filtered to matched road classes)
  - Side-by-side comparison PNGs + runtime/detection summary chart
"""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.degradation.weather import degrade_image
from src.model.condition_estimator import CONDITION_NAMES, ConditionEstimator

# ── Paths ────────────────────────────────────────────────────────────────────
PER_WEATHER_DIR = ROOT / "models" / "per_weather"
CE_CKPT         = ROOT / "runs" / "condition_estimator" / "best_ce.pt"
CLEARSIGHT_CKPT = ROOT / "runs" / "option_a" / "clearsight_bdd100k_v2" / "weights" / "best.pt"
OUT_DIR         = ROOT / "results" / "switching_vs_clearsight"

MODEL_PATHS = {
    "fog":       PER_WEATHER_DIR / "fog_umer.pt",
    "low_light": PER_WEATHER_DIR / "night_exdark.pt",
    "bdd":       PER_WEATHER_DIR / "bdd100k_yolov8n.pt",
    "derain":    PER_WEATHER_DIR / "clearview_derain_unet.pth",
}

# Normalize road-object labels across ExDark / Fog-Umer / BDD100K so comparison is strictly fair
ROAD_LABEL_MAP = {
    "person": "person",
    "people": "person",
    "rider": "rider",
    "car": "car",
    "bus": "bus",
    "truck": "truck",
    "bicycle": "bike",
    "bike": "bike",
    "motorcycle": "motor",
    "motorbike": "motor",
    "motor": "motor",
    "traffic light": "traffic light",
    "traffic sign": "traffic sign",
    "train": "train",
}


# ── Exact ClearView UNet (dronefreak/clearview-derain-unet) ──────────────────
class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, padding: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=1, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.double_conv = nn.Sequential(_ConvBlock(in_ch, out_ch), _ConvBlock(out_ch, out_ch))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class _DownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.maxpool_conv = nn.Sequential(nn.MaxPool2d(2), _DoubleConv(in_ch, out_ch))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.maxpool_conv(x)


class _UpBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            _ConvBlock(in_ch, out_ch, kernel_size=1, padding=0),
        )
        self.conv = _DoubleConv(out_ch * 2, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        dh = skip.size(2) - x.size(2)
        dw = skip.size(3) - x.size(3)
        if dh > 0 or dw > 0:
            x = F.pad(x, [dw // 2, dw - dw // 2, dh // 2, dh - dh // 2])
        return self.conv(torch.cat([skip, x], dim=1))


class ClearViewUNet(nn.Module):
    def __init__(self, features=(64, 128, 256, 512)):
        super().__init__()
        self.encoder = nn.ModuleList([_DoubleConv(3, features[0])])
        for i in range(len(features) - 1):
            self.encoder.append(_DownBlock(features[i], features[i + 1]))
        self.bottleneck = _DoubleConv(features[-1], features[-1] * 2)
        self.decoder = nn.ModuleList()
        for i in reversed(range(len(features) - 1)):
            in_ch = features[i + 1] * 2 if i == len(features) - 2 else features[i + 1]
            self.decoder.append(_UpBlock(in_ch, features[i]))
        self.output = nn.Conv2d(features[0], 3, kernel_size=1)
        self.final_activation = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, down in enumerate(self.encoder):
            x = down(x)
            if i < len(self.encoder) - 1:
                skips.append(x)
        x = self.bottleneck(x)
        for up, skip in zip(self.decoder, reversed(skips)):
            x = up(x, skip)
        return self.final_activation(self.output(x))


def sync_gpu():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def extract_road_boxes(res, conf_thr: float = 0.20) -> List[Tuple[str, float, np.ndarray]]:
    """Filter YOLO predictions to road-relevant classes with standardized names."""
    out = []
    if res.boxes is None or len(res.boxes) == 0:
        return out
    xyxy = res.boxes.xyxy.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()
    clss = res.boxes.cls.cpu().numpy()
    for box, sc, cid in zip(xyxy, confs, clss):
        if sc < conf_thr:
            continue
        raw_name = str(res.names.get(int(cid), cid)).strip().lower()
        std_name = ROAD_LABEL_MAP.get(raw_name)
        if std_name is not None:
            out.append((std_name, float(sc), box))
    return out


def draw_boxes(img_bgr: np.ndarray, boxes: List[Tuple[str, float, np.ndarray]], color: Tuple[int, int, int]) -> np.ndarray:
    canvas = img_bgr.copy()
    for label, sc, (x1, y1, x2, y2) in boxes:
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(canvas, p1, p2, color, 2)
        txt = f"{label} {sc:.2f}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(canvas, (p1[0], max(0, p1[1] - th - 6)), (p1[0] + tw + 6, p1[1]), color, -1)
        cv2.putText(canvas, txt, (p1[0] + 3, max(th, p1[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (15, 15, 15), 1, cv2.LINE_AA)
    return canvas


def load_derainer(ckpt_path: Path, device: str) -> ClearViewUNet:
    net = ClearViewUNet()
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    net.load_state_dict(ckpt["model_state_dict"], strict=True)
    net.to(device).eval()
    return net


def run_derain(derainer: ClearViewUNet, img_bgr: np.ndarray, device: str) -> np.ndarray:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        out = derainer(t)
    out_np = (out[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    return cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR)


def pick_route(scores: Dict[str, float], threshold: float = 0.35) -> Tuple[str, str]:
    """Select dominant weather route from ConditionEstimator scores."""
    top_cond = max(CONDITION_NAMES, key=lambda c: scores[c])
    top_val = scores[top_cond]
    if top_val < threshold:
        return "clean", "bdd"
    if top_cond == "fog":
        return "fog", "fog"
    if top_cond == "low_light":
        return "low_light", "low_light"
    if top_cond == "rain":
        return "rain", "rain_derain+bdd"
    return "glare", "bdd"


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")

    # ── 1. Load all models & measure disk-load time for dynamic switching benchmark ──
    t_load = {}
    t0 = time.perf_counter()
    ce = ConditionEstimator.load(CE_CKPT, map_location=device).to(device).eval()
    sync_gpu()
    t_load["estimator"] = (time.perf_counter() - t0) * 1000.0

    models: Dict[str, YOLO] = {}
    for key in ["fog", "low_light", "bdd"]:
        t0 = time.perf_counter()
        models[key] = YOLO(str(MODEL_PATHS[key]))
        # Run 1 dummy pass inside load timing if measuring cold switch? Keep load separate from warmup:
        t_load[key] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    derainer = load_derainer(MODEL_PATHS["derain"], device)
    sync_gpu()
    t_load["derain"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    clearsight = YOLO(str(CLEARSIGHT_CKPT))
    sync_gpu()
    t_load["clearsight"] = (time.perf_counter() - t0) * 1000.0

    # ── Warm up every model on 640x640 dummy frame so inference timings are steady-state ──
    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    _ = ce.inspect(dummy, is_bgr=True)
    _ = run_derain(derainer, dummy, device)
    for m in list(models.values()) + [clearsight]:
        _ = m.predict(dummy, conf=0.20, device=device, verbose=False)
    sync_gpu()

    # ── Print model inventory & param counts ──
    print("\n=== Model Inventory & Footprint ===")
    total_switch_mb = CE_CKPT.stat().st_size / 1e6 + sum(p.stat().st_size / 1e6 for p in MODEL_PATHS.values())
    total_switch_params = (
        sum(p.numel() for p in ce.parameters())
        + sum(p.numel() for p in derainer.parameters())
        + sum(sum(p.numel() for p in m.model.parameters()) for m in models.values())
    ) / 1e6
    cs_mb = CLEARSIGHT_CKPT.stat().st_size / 1e6
    cs_params = sum(p.numel() for p in clearsight.model.parameters()) / 1e6

    print(f"  Switching Pipeline (5 models total): {total_switch_mb:.2f} MB weights | {total_switch_params:.2f}M total params")
    print(f"    - ConditionEstimator : {CE_CKPT.stat().st_size/1e6:.2f} MB (load={t_load['estimator']:.0f} ms)")
    print(f"    - Fog (fog_umer.pt)  : {MODEL_PATHS['fog'].stat().st_size/1e6:.2f} MB (load={t_load['fog']:.0f} ms)")
    print(f"    - Low-Light (exdark) : {MODEL_PATHS['low_light'].stat().st_size/1e6:.2f} MB (load={t_load['low_light']:.0f} ms)")
    print(f"    - Rain Derain UNet   : {MODEL_PATHS['derain'].stat().st_size/1e6:.2f} MB (load={t_load['derain']:.0f} ms)")
    print(f"    - BDD100K YOLOv8n    : {MODEL_PATHS['bdd'].stat().st_size/1e6:.2f} MB (load={t_load['bdd']:.0f} ms)")
    print(f"  ClearSight v2 (1 unified model)   : {cs_mb:.2f} MB weights | {cs_params:.2f}M params (load={t_load['clearsight']:.0f} ms)")

    # ── Build Benchmark Image Suite ──
    # Set A: 5 Demo Images (user-provided external images already degraded)
    # Set B: 10 BDD100K Val images (2 per condition: fog, rain, low_light, glare, mixed)
    # Set C: User's US City-Street image across 5 conditions
    suite: List[Tuple[str, str, np.ndarray]] = []

    demo_dir = ROOT / "data" / "demo_images"
    for fname, tag in [
        ("demo_1_pedestrians_fog.jpg", "Ext:Fog"),
        ("demo_2_bikes_rain.jpg", "Ext:Rain"),
        ("demo_3_cyclists_low_light.jpg", "Ext:LowLight"),
        ("demo_4_intersection_glare.jpg", "Ext:Glare"),
        ("demo_5_delhi_mixed.jpg", "Ext:Mixed"),
    ]:
        p = demo_dir / fname
        if p.exists():
            suite.append((fname, tag, cv2.resize(cv2.imread(str(p)), (640, 640))))

    random.seed(99)
    np.random.seed(99)
    val_imgs = sorted((ROOT / "data" / "bdd100k" / "images" / "val").glob("*.jpg"))
    picks = random.sample(val_imgs, 10)
    conds_bdd = ["fog", "fog", "rain", "rain", "low_light", "low_light", "glare", "glare", "mixed", "mixed"]
    for p, cond in zip(picks, conds_bdd):
        img = cv2.resize(cv2.imread(str(p)), (640, 640))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        deg, _, _ = degrade_image(rgb, condition=cond, severity=0.60, p=1.0)
        dbgr = cv2.cvtColor((deg * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        suite.append((f"bdd_{cond}_{p.stem[:8]}", f"BDD:{cond}", dbgr))

    city_path = Path(r"C:\Users\mysur\.gemini\antigravity\brain\c6ef09ee-034e-4b47-828f-2437081ef687\.user_uploaded\media_1796067671740_8db5136b.jpg")
    if city_path.exists():
        c_img = cv2.resize(cv2.imread(str(city_path)), (640, 640))
        c_rgb = cv2.cvtColor(c_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        np.random.seed(42)
        random.seed(42)
        for cond, sev in [("fog", 0.65), ("rain", 0.60), ("low_light", 0.65), ("glare", 0.60), ("mixed", 0.55)]:
            deg, _, _ = degrade_image(c_rgb, condition=cond, severity=sev, p=1.0)
            dbgr = cv2.cvtColor((deg * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            suite.append((f"city_{cond}", f"City:{cond}", dbgr))

    # ── Run Benchmark ──
    rows = []
    prev_route = None

    print(f"\nRunning benchmark across {len(suite)} frames...\n")
    print(f"{'Sample':<24} {'True':<14} {'Est->Model':<24} {'SwDet':>5} {'CSDet':>5} {'SwMs':>7} {'CSMs':>7} {'Sw+Load':>8}")
    print("-" * 102)

    for idx, (name, tag, img_bgr) in enumerate(suite):
        # --- Pipeline A: Weather Estimator + Switch ---
        sync_gpu()
        t_est0 = time.perf_counter()
        rep = ce.inspect(img_bgr, is_bgr=True, threshold=0.35)
        sync_gpu()
        est_ms = (time.perf_counter() - t_est0) * 1000.0

        est_cond, route_name = pick_route(rep["scores"], threshold=0.35)

        # Optional derain step when routed to rain
        derain_ms = 0.0
        det_input = img_bgr
        if route_name == "rain_derain+bdd":
            sync_gpu()
            td0 = time.perf_counter()
            det_input = run_derain(derainer, img_bgr, device)
            sync_gpu()
            derain_ms = (time.perf_counter() - td0) * 1000.0
            det_model_key = "bdd"
        else:
            det_model_key = route_name

        # Run selected detector
        sync_gpu()
        ti0 = time.perf_counter()
        res_sw = models[det_model_key].predict(det_input, conf=0.20, device=device, verbose=False)[0]
        sync_gpu()
        sw_det_ms = (time.perf_counter() - ti0) * 1000.0

        sw_preloaded_ms = est_ms + derain_ms + sw_det_ms

        # Dynamic-switch penalty if route changed from previous frame (single-GPU reload cost)
        switch_load_ms = 0.0
        if route_name != prev_route:
            if route_name == "rain_derain+bdd":
                switch_load_ms = t_load["derain"] + t_load["bdd"]
            else:
                switch_load_ms = t_load[det_model_key]
        prev_route = route_name
        sw_dynamic_ms = sw_preloaded_ms + switch_load_ms

        sw_boxes = extract_road_boxes(res_sw, 0.20)

        # --- Pipeline B: ClearSight Unified v2 ---
        sync_gpu()
        tc0 = time.perf_counter()
        res_cs = clearsight.predict(img_bgr, conf=0.20, device=device, verbose=False)[0]
        sync_gpu()
        cs_ms = (time.perf_counter() - tc0) * 1000.0
        cs_boxes = extract_road_boxes(res_cs, 0.20)

        rows.append({
            "name": name,
            "tag": tag,
            "est_cond": est_cond,
            "route": route_name,
            "sw_det": len(sw_boxes),
            "cs_det": len(cs_boxes),
            "est_ms": est_ms,
            "derain_ms": derain_ms,
            "sw_det_ms": sw_det_ms,
            "sw_preloaded_ms": sw_preloaded_ms,
            "sw_dynamic_ms": sw_dynamic_ms,
            "cs_ms": cs_ms,
        })

        print(f"{name:<24} {tag:<14} {est_cond+'->'+route_name:<24} {len(sw_boxes):>5} {len(cs_boxes):>5} {sw_preloaded_ms:>7.1f} {cs_ms:>7.1f} {sw_dynamic_ms:>8.1f}")

        # Save visual panel for key samples (City + Ext + first 5 BDD)
        if name.startswith(("city_", "demo_")) or idx < 10:
            sw_img = cv2.cvtColor(draw_boxes(det_input, sw_boxes, (50, 140, 255)), cv2.COLOR_BGR2RGB)
            cs_img = cv2.cvtColor(draw_boxes(img_bgr, cs_boxes, (60, 230, 100)), cv2.COLOR_BGR2RGB)
            in_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
            fig.patch.set_facecolor("#0f172a")
            panels = [
                (f"Input ({tag})\nEst: {est_cond} ({rep['scores'].get(est_cond, 0):.2f})", in_rgb, "#fbbf24"),
                (f"Switch Pipeline [{route_name}]\n{len(sw_boxes)} road det | {sw_preloaded_ms:.1f} ms (preloaded)", sw_img, "#fb923c"),
                (f"ClearSight v2 (Unified)\n{len(cs_boxes)} road det | {cs_ms:.1f} ms", cs_img, "#4ade80"),
            ]
            for ax, (title, im, col) in zip(axes, panels):
                ax.imshow(im)
                ax.set_title(title, color=col, fontsize=11, fontweight="bold", pad=8)
                ax.axis("off")

            diff = len(cs_boxes) - len(sw_boxes)
            speedup = sw_preloaded_ms / max(cs_ms, 0.1)
            fig.suptitle(
                f"Switching vs ClearSight  |  Detections: {len(sw_boxes)} vs {len(cs_boxes)} ({'+' if diff>=0 else ''}{diff})  |  ClearSight {speedup:.2f}x faster",
                color="#e2e8f0", fontsize=12, fontweight="bold", y=0.02,
            )
            plt.tight_layout(rect=[0, 0.06, 1, 1])
            plt.savefig(str(OUT_DIR / f"cmp_{name}.png"), dpi=110, bbox_inches="tight", facecolor="#0f172a")
            plt.close()

    # ── Aggregate Summary ──
    n = len(rows)
    tot_sw_det = sum(r["sw_det"] for r in rows)
    tot_cs_det = sum(r["cs_det"] for r in rows)
    tot_sw_pre = sum(r["sw_preloaded_ms"] for r in rows)
    tot_sw_dyn = sum(r["sw_dynamic_ms"] for r in rows)
    tot_cs_ms  = sum(r["cs_ms"] for r in rows)

    avg_sw_pre = tot_sw_pre / n
    avg_sw_dyn = tot_sw_dyn / n
    avg_cs     = tot_cs_ms / n
    avg_est    = sum(r["est_ms"] for r in rows) / n
    rain_rows  = [r for r in rows if r["derain_ms"] > 0]
    avg_rain_ms = sum(r["sw_preloaded_ms"] for r in rain_rows) / len(rain_rows) if rain_rows else 0.0

    print("\n" + "=" * 86)
    print("  BENCHMARK SUMMARY  (Weather-Estimator + Switching  vs  ClearSight Unified v2)")
    print("=" * 86)
    print(f"  Frames evaluated                 : {n}")
    print(f"  Total Road Detections            : Switching = {tot_sw_det}   |   ClearSight = {tot_cs_det}   (+{tot_cs_det - tot_sw_det})")
    print(f"  Total Runtime (Preloaded VRAM)   : Switching = {tot_sw_pre:.1f} ms ({avg_sw_pre:.1f} ms/img)  |  ClearSight = {tot_cs_ms:.1f} ms ({avg_cs:.1f} ms/img)")
    print(f"  Total Runtime (With Switch Load) : Switching = {tot_sw_dyn:.1f} ms ({avg_sw_dyn:.1f} ms/img)  |  ClearSight = {tot_cs_ms:.1f} ms ({avg_cs:.1f} ms/img)")
    print(f"  ClearSight Speedup (Preloaded)   : {tot_sw_pre / tot_cs_ms:.2f}x faster")
    print(f"  ClearSight Speedup (With Switch) : {tot_sw_dyn / tot_cs_ms:.2f}x faster")
    print(f"  Estimator Overhead alone         : avg {avg_est:.1f} ms/img")
    if rain_rows:
        print(f"  Rain Route (Derain UNet + YOLO)  : avg {avg_rain_ms:.1f} ms/img vs ClearSight {sum(r['cs_ms'] for r in rain_rows)/len(rain_rows):.1f} ms/img")
    print(f"  Model Storage / Active Params    : Switching = {total_switch_mb:.1f} MB ({total_switch_params:.1f}M)  |  ClearSight = {cs_mb:.1f} MB ({cs_params:.1f}M)")
    print("=" * 86)

    # ── Save Summary Chart ──
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    fig.patch.set_facecolor("#0f172a")

    # Chart 1: Total Detections across subsets
    subsets = [
        ("Ext 5", [r for r in rows if r["name"].startswith("demo_")]),
        ("BDD 10", [r for r in rows if r["name"].startswith("bdd_")]),
        ("City 5", [r for r in rows if r["name"].startswith("city_")]),
        ("ALL 20", rows),
    ]
    lbls = [s[0] for s in subsets]
    sw_vals = [sum(r["sw_det"] for r in s[1]) for s in subsets]
    cs_vals = [sum(r["cs_det"] for r in s[1]) for s in subsets]
    x = np.arange(len(lbls))
    w = 0.36
    axes[0].bar(x - w / 2, sw_vals, w, label="Estimator + Switch", color="#fb923c")
    axes[0].bar(x + w / 2, cs_vals, w, label="ClearSight v2", color="#4ade80")
    axes[0].set_xticks(x); axes[0].set_xticklabels(lbls, color="#e2e8f0")
    axes[0].set_title("Road Objects Detected (Higher = Better)", color="#f8fafc", fontweight="bold")
    axes[0].legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")

    # Chart 2: Total Execution Time (ms)
    t_labels = ["ClearSight\n(1 pass)", "Switch\n(Preloaded)", "Switch\n(Dynamic Load)"]
    t_vals = [tot_cs_ms, tot_sw_pre, tot_sw_dyn]
    t_cols = ["#4ade80", "#fb923c", "#f87171"]
    bars = axes[1].bar(t_labels, t_vals, color=t_cols, width=0.52)
    axes[1].set_title(f"Total Execution Time ({n} images, Lower = Faster)", color="#f8fafc", fontweight="bold")
    axes[1].set_ylabel("Milliseconds (ms)", color="#cbd5e1")
    for b, v in zip(bars, t_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + max(t_vals) * 0.02, f"{v:.0f} ms",
                     ha="center", color="#f8fafc", fontweight="bold", fontsize=9.5)

    # Chart 3: Total Weight Footprint (MB)
    f_labels = ["ClearSight\n(1 model)", "Switching Pipeline\n(5 models)"]
    f_vals = [cs_mb, total_switch_mb]
    fbars = axes[2].bar(f_labels, f_vals, color=["#4ade80", "#fb923c"], width=0.45)
    axes[2].set_title("Total Model Size on Disk / RAM (Lower = Better)", color="#f8fafc", fontweight="bold")
    axes[2].set_ylabel("Megabytes (MB)", color="#cbd5e1")
    for b, v in zip(fbars, f_vals):
        axes[2].text(b.get_x() + b.get_width() / 2, v + max(f_vals) * 0.02, f"{v:.1f} MB",
                     ha="center", color="#f8fafc", fontweight="bold", fontsize=9.5)

    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1")
        for sp in ax.spines.values():
            sp.set_color("#334155")

    fig.suptitle("ClearSight Unified Model vs Weather-Estimator + Per-Weather Model Switching",
                 color="#38bdf8", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    summary_png = OUT_DIR / "summary_comparison.png"
    plt.savefig(str(summary_png), dpi=130, bbox_inches="tight", facecolor="#0f172a")
    plt.close()
    print(f"\nSaved visual results + summary chart to: {OUT_DIR}")


if __name__ == "__main__":
    main()
