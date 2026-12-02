"""
ClearSight — Dedicated Comparison Server: Weather-Estimator + Switching Pipeline vs ClearSight v2
Separate from server.py (Baseline vs ClearSight) so both demos stay clean and independent.

Usage:
    python server_switching.py
    python server_switching.py --port 8001 --conf 0.20
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.degradation.weather import degrade_image  # noqa: E402
from src.model.condition_estimator import CONDITION_NAMES, ConditionEstimator  # noqa: E402

CLEARSIGHT_CKPT = ROOT / "runs" / "option_a" / "clearsight_bdd100k_v2" / "weights" / "best.pt"
CE_CKPT         = ROOT / "runs" / "condition_estimator" / "best_ce.pt"
PER_WEATHER_DIR = ROOT / "models" / "per_weather"
WEB_INDEX       = ROOT / "web_switching" / "index.html"

SWITCH_MODEL_PATHS = {
    "fog":       PER_WEATHER_DIR / "fog_umer.pt",
    "low_light": PER_WEATHER_DIR / "night_exdark.pt",
    "bdd":       PER_WEATHER_DIR / "bdd100k_yolov8n.pt",
    "derain":    PER_WEATHER_DIR / "clearview_derain_unet.pth",
}

SWITCH_DISPLAY_NAMES = {
    "fog":             "fog_umer.pt (Fog)",
    "low_light":       "night_exdark.pt (Low Light)",
    "rain_derain+bdd": "ClearView UNet + bdd100k.pt (Rain)",
    "bdd":             "bdd100k_yolov8n.pt (General/Glare)",
}

ROAD_LABEL_MAP: Dict[str, str] = {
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
    "stop sign": "traffic sign",
    "train": "train",
}

# Higher confidence cutoffs for small/noisy background classes (applied symmetrically to all models)
CLASS_MIN_CONF: Dict[str, float] = {
    "traffic light": 0.45,
    "traffic sign": 0.35,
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


def decode_image(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode uploaded image.")
    return img


def format_yolo_detections(res) -> List[dict]:
    detections: List[dict] = []
    if res.boxes is None or len(res.boxes) == 0:
        return detections
    xyxy  = res.boxes.xyxy.cpu().numpy()
    confs = res.boxes.conf.cpu().numpy()
    clss  = res.boxes.cls.cpu().numpy()
    names = res.names

    for (x1, y1, x2, y2), sc, cid in zip(xyxy, confs, clss):
        raw_label = str(names.get(int(cid), cid)).strip().lower()
        std_label = ROAD_LABEL_MAP.get(raw_label)
        if std_label is None:
            continue
        if float(sc) < CLASS_MIN_CONF.get(std_label, 0.0):
            continue
        detections.append({
            "label": std_label,
            "confidence": round(float(sc), 4),
            "bbox": [
                round(float(x1), 1),
                round(float(y1), 1),
                round(float(max(0.0, x2 - x1)), 1),
                round(float(max(0.0, y2 - y1)), 1),
            ],
        })
    return detections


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


class SwitchingVsClearSightRunner:
    """Thread-safe host for Weather-Estimator + Switching Pipeline vs ClearSight v2."""

    def __init__(self, clearsight_path: Path, conf: float = 0.20):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.conf = conf

        if not clearsight_path.exists():
            raise FileNotFoundError(f"ClearSight weights not found at: {clearsight_path}")
        if not CE_CKPT.exists():
            raise FileNotFoundError(f"ConditionEstimator checkpoint not found at: {CE_CKPT}")
        for name, p in SWITCH_MODEL_PATHS.items():
            if not p.exists():
                raise FileNotFoundError(f"Missing per-weather model ({name}): {p}")

        print(f"Device     : {self.device}")
        if self.device == "cuda":
            print(f"GPU        : {torch.cuda.get_device_name(0)}")
        print(f"ClearSight : {clearsight_path}")
        print("Loading ConditionEstimator + 4 per-weather models...")

        self.clearsight = YOLO(str(clearsight_path))
        self.ce = ConditionEstimator.load(CE_CKPT, map_location=self.device).to(self.device).eval()
        self.derainer = load_derainer(SWITCH_MODEL_PATHS["derain"], self.device)
        self.sw_models: Dict[str, YOLO] = {
            k: YOLO(str(SWITCH_MODEL_PATHS[k])) for k in ("fog", "low_light", "bdd")
        }

        self._lock_cs = threading.Lock()
        self._lock_sw = threading.Lock()
        self.last_route: Optional[str] = None

        # Warm up every model on 480x640 so steady-state latency is clean
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        _ = self.clearsight.predict(dummy, conf=self.conf, device=self.device, verbose=False)
        _ = self.ce.inspect(dummy, is_bgr=True)
        _ = run_derain(self.derainer, dummy, self.device)
        for m in self.sw_models.values():
            _ = m.predict(dummy, conf=self.conf, device=self.device, verbose=False)
        sync_gpu()
        print("All models warmed up and ready.")

    def predict_clearsight(self, img_bgr: np.ndarray, conf: Optional[float] = None) -> dict:
        thr = self.conf if conf is None else conf
        h, w = img_bgr.shape[:2]
        with self._lock_cs:
            sync_gpu()
            t0 = time.perf_counter()
            res = self.clearsight.predict(img_bgr, conf=thr, device=self.device, verbose=False)[0]
            sync_gpu()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        dets = format_yolo_detections(res)
        return {
            "detections": dets,
            "time_ms": round(elapsed_ms, 1),
            "selected_model": "ClearSight v2 (Unified)",
            "fps": round(1000.0 / max(elapsed_ms, 1.0), 1),
            "image_size": [w, h],
        }

    def predict_switching(
        self,
        img_bgr: np.ndarray,
        switch_mode: str = "preloaded",
        conf: Optional[float] = None,
        threshold: float = 0.35,
    ) -> dict:
        thr = self.conf if conf is None else conf
        h, w = img_bgr.shape[:2]
        dynamic = switch_mode.strip().lower() == "dynamic"

        with self._lock_sw:
            # 1. Weather condition estimation
            sync_gpu()
            t0 = time.perf_counter()
            rep = self.ce.inspect(img_bgr, is_bgr=True, threshold=threshold)
            sync_gpu()
            est_ms = (time.perf_counter() - t0) * 1000.0

            scores = rep["scores"]
            top_cond = max(CONDITION_NAMES, key=lambda c: scores[c])
            top_val = scores[top_cond]
            if top_val < threshold:
                est_cond, route = "clean", "bdd"
            elif top_cond == "fog":
                est_cond, route = "fog", "fog"
            elif top_cond == "low_light":
                est_cond, route = "low_light", "low_light"
            elif top_cond == "rain":
                est_cond, route = "rain", "rain_derain+bdd"
            else:
                est_cond, route = "glare", "bdd"

            # 2. Optional real disk-to-GPU model reload when weather changes
            load_ms = 0.0
            if dynamic and route != self.last_route:
                sync_gpu()
                tl0 = time.perf_counter()
                if route == "rain_derain+bdd":
                    self.derainer = load_derainer(SWITCH_MODEL_PATHS["derain"], self.device)
                    self.sw_models["bdd"] = YOLO(str(SWITCH_MODEL_PATHS["bdd"]))
                else:
                    self.sw_models[route] = YOLO(str(SWITCH_MODEL_PATHS[route]))
                sync_gpu()
                load_ms = (time.perf_counter() - tl0) * 1000.0
            self.last_route = route

            # 3. Optional deraining step (rain route)
            pre_ms = 0.0
            det_input = img_bgr
            if route == "rain_derain+bdd":
                sync_gpu()
                tp0 = time.perf_counter()
                det_input = run_derain(self.derainer, img_bgr, self.device)
                sync_gpu()
                pre_ms = (time.perf_counter() - tp0) * 1000.0
                det_key = "bdd"
            else:
                det_key = route

            # 4. Run routed per-weather YOLO model
            sync_gpu()
            td0 = time.perf_counter()
            res = self.sw_models[det_key].predict(det_input, conf=thr, device=self.device, verbose=False)[0]
            sync_gpu()
            det_ms = (time.perf_counter() - td0) * 1000.0

        total_ms = est_ms + load_ms + pre_ms + det_ms
        dets = format_yolo_detections(res)
        wx_str = f"{est_cond.replace('_', ' ').title()} ({top_val:.2f})" if est_cond != "clean" else "Clean"

        return {
            "detections": dets,
            "time_ms": round(total_ms, 1),
            "breakdown": {
                "est_ms": round(est_ms, 1),
                "load_ms": round(load_ms, 1),
                "pre_ms": round(pre_ms, 1),
                "det_ms": round(det_ms, 1),
            },
            "weather": wx_str,
            "est_condition": est_cond,
            "route": route,
            "selected_model": SWITCH_DISPLAY_NAMES[route],
            "scores": {k: round(float(v), 3) for k, v in scores.items()},
            "fps": round(1000.0 / max(total_ms, 1.0), 1),
            "image_size": [w, h],
        }


def create_app(runner: SwitchingVsClearSightRunner) -> FastAPI:
    app = FastAPI(title="ClearSight Switching Comparison API", version="1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/")
    async def serve_index():
        if not WEB_INDEX.exists():
            raise HTTPException(status_code=404, detail="web_switching/index.html not found.")
        return FileResponse(str(WEB_INDEX), media_type="text/html")

    @app.get("/api/health")
    async def health():
        return {
            "status": "ok",
            "device": runner.device,
            "conf": runner.conf,
            "ui_ready": WEB_INDEX.exists(),
        }

    @app.post("/api/switching/detect")
    async def switching_detect(
        image: UploadFile = File(...),
        switch_mode: str = Query(default="preloaded"),
        conf: Optional[float] = Query(default=None, ge=0.01, le=0.99),
    ):
        raw = await image.read()
        img_bgr = decode_image(raw)
        return JSONResponse(runner.predict_switching(img_bgr, switch_mode=switch_mode, conf=conf))

    @app.post("/api/clearsight/detect")
    async def clearsight_detect(
        image: UploadFile = File(...),
        conf: Optional[float] = Query(default=None, ge=0.01, le=0.99),
    ):
        raw = await image.read()
        img_bgr = decode_image(raw)
        return JSONResponse(runner.predict_clearsight(img_bgr, conf=conf))

    @app.post("/api/simulate")
    async def simulate_weather(
        image: UploadFile = File(...),
        condition: str = Form("fog"),
        severity: float = Form(0.60),
    ):
        raw = await image.read()
        img_bgr = decode_image(raw)
        cond = condition.strip().lower()
        if cond in ("clean", "none", "off", ""):
            ok, enc = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                raise HTTPException(status_code=500, detail="Failed to encode image.")
            return Response(content=enc.tobytes(), media_type="image/jpeg")

        if cond not in {"fog", "rain", "low_light", "glare", "mixed"}:
            raise HTTPException(status_code=400, detail=f"Unsupported condition: {condition}")

        sev = float(np.clip(severity, 0.0, 1.0))
        h, w = img_bgr.shape[:2]
        if max(h, w) > 640:
            scale = 640.0 / max(h, w)
            img_bgr = cv2.resize(img_bgr, (int(round(w * scale)), int(round(h * scale))))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        deg_rgb, _, _ = degrade_image(img_rgb, condition=cond, severity=sev, p=1.0)
        deg_bgr = cv2.cvtColor((np.clip(deg_rgb, 0.0, 1.0) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(".jpg", deg_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise HTTPException(status_code=500, detail="Failed to encode simulated image.")
        return Response(content=enc.tobytes(), media_type="image/jpeg")

    return app


def main():
    ap = argparse.ArgumentParser(description="ClearSight vs Weather-Switching Comparison UI Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--clearsight", default=str(CLEARSIGHT_CKPT))
    ap.add_argument("--conf", type=float, default=0.20)
    args = ap.parse_args()

    runner = SwitchingVsClearSightRunner(clearsight_path=Path(args.clearsight), conf=args.conf)
    app = create_app(runner)

    import uvicorn
    print(f"\nClearSight vs Switching Comparison UI running at: http://{args.host}:{args.port}\n")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
