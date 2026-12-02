"""
ClearSight — Web UI & Model Inference Backend (FastAPI)
Serves the ClearSight web interface (web/index.html) and exposes model endpoints
for side-by-side Baseline YOLOv8n vs ClearSight evaluation.

Usage:
    python server.py
    python server.py --port 8000 --conf 0.20
    python server.py --clearsight "runs/option_a/clearsight_bdd100k/weights/best.pt"
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.degradation.weather import degrade_image  # noqa: E402

DEFAULT_CLEARSIGHT = ROOT / "runs" / "option_a" / "clearsight_bdd100k_v2" / "weights" / "best.pt"
DEFAULT_BASELINE   = ROOT / "yolov8n.pt"
WEB_INDEX          = ROOT / "web" / "index.html"

# Map COCO road class IDs to BDD100K-compatible labels for fair side-by-side comparison
COCO_ROAD_MAP: Dict[int, str] = {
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

# Higher confidence cutoffs for small/noisy background classes (applied symmetrically to all models)
CLASS_MIN_CONF: Dict[str, float] = {
    "traffic light": 0.45,
    "traffic sign": 0.35,
}


def decode_image(raw_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes into a 3-channel BGR uint8 numpy array."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode uploaded image.")
    return img


def estimate_weather_cue(img_bgr: np.ndarray) -> str:
    """Fast heuristic weather cue from frame brightness, contrast & haze."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean_lum = float(rgb.mean())
    std_lum  = float(rgb.std())
    dark_ch  = float(rgb.min(axis=2).mean())
    sat_frac = float((rgb.max(axis=2) > 0.96).mean())

    if mean_lum < 0.25:
        return "Low Light"
    if dark_ch > 0.55 and std_lum < 0.16:
        return "Foggy / Hazy"
    if sat_frac > 0.18:
        return "Glare"
    return "Clear"


class ModelRunner:
    """Thread-safe wrapper around Baseline and ClearSight YOLO models."""

    def __init__(self, baseline_path: Path, clearsight_path: Path, conf: float = 0.20):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.conf = conf
        if self.device == "cuda":
            # Enable TensorFloat-32 (TF32) tensor-core acceleration for Ampere/Blackwell GPUs
            torch.set_float32_matmul_precision("high")

        if not baseline_path.exists():
            # Let Ultralytics download yolov8n.pt if not found locally
            baseline_arg = "yolov8n.pt"
        else:
            baseline_arg = str(baseline_path)

        if not clearsight_path.exists():
            raise FileNotFoundError(f"ClearSight weights not found at: {clearsight_path}")

        print(f"Device     : {self.device}")
        if self.device == "cuda":
            print(f"GPU        : {torch.cuda.get_device_name(0)}")
        print(f"Baseline   : {baseline_arg}")
        print(f"ClearSight : {clearsight_path}")

        self.baseline   = YOLO(baseline_arg)
        self.clearsight = YOLO(str(clearsight_path))
        self._lock_base = threading.Lock()
        self._lock_cs   = threading.Lock()

        # Warm up both models + torchvision NMS CUDA kernel across 480p and 720p aspect ratios
        import torchvision
        _b = torch.tensor([[0, 0, 50, 50], [10, 10, 60, 60]], dtype=torch.float32, device=self.device if self.device == "cuda" else "cpu")
        _s = torch.tensor([0.9, 0.8], dtype=torch.float32, device=_b.device)
        _ = torchvision.ops.nms(_b, _s, 0.5)
        for shape in ((480, 640, 3), (720, 1280, 3)):
            dummy = np.random.default_rng(42).integers(0, 256, shape, dtype=np.uint8)
            for _ in range(3):
                self.predict(dummy, is_clearsight=False, conf=0.001)
                self.predict(dummy, is_clearsight=True, conf=0.001)
        print("Models warmed up and ready.")

    def predict(
        self,
        img_bgr: np.ndarray,
        is_clearsight: bool,
        conf: Optional[float] = None,
        all_classes: bool = False,
    ) -> Tuple[List[dict], float]:
        """Run inference and return (detections_xywh, elapsed_ms)."""
        model = self.clearsight if is_clearsight else self.baseline
        lock  = self._lock_cs if is_clearsight else self._lock_base
        thr   = self.conf if conf is None else conf

        cls_filter = list(COCO_ROAD_MAP.keys()) if (not is_clearsight and not all_classes) else None

        with lock:
            if self.device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            res = model.predict(
                img_bgr,
                conf=thr,
                classes=cls_filter,
                device=self.device,
                verbose=False,
            )[0]
            if self.device == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

        detections: List[dict] = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy  = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss  = res.boxes.cls.cpu().numpy()
            names = res.names

            for (x1, y1, x2, y2), sc, cid in zip(xyxy, confs, clss):
                cls_id = int(cid)
                if not is_clearsight and not all_classes:
                    if cls_id not in COCO_ROAD_MAP:
                        continue
                    label = COCO_ROAD_MAP[cls_id]
                else:
                    label = str(names.get(cls_id, cls_id))

                if float(sc) < CLASS_MIN_CONF.get(label, 0.0):
                    continue

                detections.append({
                    "label": label,
                    "confidence": round(float(sc), 4),
                    "bbox": [
                        round(float(x1), 1),
                        round(float(y1), 1),
                        round(float(max(0.0, x2 - x1)), 1),
                        round(float(max(0.0, y2 - y1)), 1),
                    ],
                })

        return detections, elapsed_ms


def create_app(runner: ModelRunner) -> FastAPI:
    app = FastAPI(title="ClearSight API", version="1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/")
    async def serve_index():
        if not WEB_INDEX.exists():
            raise HTTPException(status_code=404, detail="web/index.html not found.")
        return FileResponse(str(WEB_INDEX), media_type="text/html")

    @app.get("/api/health")
    async def health():
        return {
            "status": "ok",
            "device": runner.device,
            "conf": runner.conf,
            "ui_ready": WEB_INDEX.exists(),
        }

    async def _handle_detect(
        image: UploadFile,
        is_clearsight: bool,
        conf: Optional[float],
        weather_hint: Optional[str],
        all_classes: bool,
    ):
        raw = await image.read()
        img_bgr = decode_image(raw)
        h, w = img_bgr.shape[:2]

        dets, ms = runner.predict(
            img_bgr,
            is_clearsight=is_clearsight,
            conf=conf,
            all_classes=all_classes,
        )
        wx = weather_hint if weather_hint and weather_hint != "clean" else estimate_weather_cue(img_bgr)
        fps = round(1000.0 / max(ms, 1.0), 1)

        return JSONResponse({
            "detections": dets,
            "time_ms": round(ms, 1),
            "weather": wx,
            "fps": fps,
            "image_size": [w, h],
        })

    @app.post("/api/baseline/detect")
    async def baseline_detect(
        image: UploadFile = File(...),
        conf: Optional[float] = Query(default=None, ge=0.01, le=0.99),
        weather: Optional[str] = Query(default=None),
        all_classes: bool = Query(default=False),
    ):
        return await _handle_detect(image, False, conf, weather, all_classes)

    @app.post("/api/clearsight/detect")
    async def clearsight_detect(
        image: UploadFile = File(...),
        conf: Optional[float] = Query(default=None, ge=0.01, le=0.99),
        weather: Optional[str] = Query(default=None),
        all_classes: bool = Query(default=False),
    ):
        return await _handle_detect(image, True, conf, weather, all_classes)

    @app.post("/api/simulate")
    async def simulate_weather(
        image: UploadFile = File(...),
        condition: str = Form("fog"),
        severity: float = Form(0.60),
    ):
        """Apply physics-based weather degradation to an uploaded frame and return JPEG."""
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
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        deg_rgb, _, _ = degrade_image(img_rgb, condition=cond, severity=sev, p=1.0)
        deg_bgr = cv2.cvtColor((np.clip(deg_rgb, 0.0, 1.0) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

        ok, enc = cv2.imencode(".jpg", deg_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise HTTPException(status_code=500, detail="Failed to encode simulated image.")
        return Response(content=enc.tobytes(), media_type="image/jpeg")

    return app


def main():
    ap = argparse.ArgumentParser(description="ClearSight Web UI + FastAPI Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    ap.add_argument("--clearsight", default=str(DEFAULT_CLEARSIGHT))
    ap.add_argument("--conf", type=float, default=0.20)
    args = ap.parse_args()

    runner = ModelRunner(
        baseline_path=Path(args.baseline),
        clearsight_path=Path(args.clearsight),
        conf=args.conf,
    )
    app = create_app(runner)

    import uvicorn
    print(f"\nClearSight Web UI running at: http://{args.host}:{args.port}\n")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
