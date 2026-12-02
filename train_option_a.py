"""
Option A Training: Fine-tune yolov8n.pt with weather augmentation.
Keeps all 80 COCO classes. No head replacement.
Just makes the model more robust to fog/rain/night/glare.

Comparison after training:
  - Baseline: yolov8n.pt (original, clean only)
  - ClearSight: clearsight_weather.pt (same 80 classes, weather-hardened)
  Both run on same degraded test image. Same classes. Fair comparison.
"""

import sys
import random
from pathlib import Path

# ── make the physics-engine's clearsight package importable ───────────────────
_STUB_SRC = Path(r"C:\Users\mysur\.gemini\antigravity\brain\c6ef09ee-034e-4b47-828f-2437081ef687\scratch\agent_w_runner\src")
if str(_STUB_SRC) not in sys.path:
    sys.path.insert(0, str(_STUB_SRC))

sys.path.insert(0, str(Path(__file__).resolve().parents[0]))

import torch
from ultralytics import YOLO

# ── import physics engine ─────────────────────────────────────────────────────
try:
    from clearsight.config.schema import ClearSightConfig
    from clearsight.weather import build_weather_generator
    from clearsight.weather.physics import make_generator, pick_device
    _PHYSICS_AVAILABLE = True
    print("[WeatherAug] ✅ Physics engine loaded (Agent W)")
except Exception as e:
    _PHYSICS_AVAILABLE = False
    print(f"[WeatherAug] ⚠️  Physics engine unavailable ({e}), falling back to numpy weather")
    import numpy as np
    from src.degradation.weather import degrade_image


class WeatherAugCallback:
    """
    Applies physics-based weather degradation to every training batch.
    Uses Agent W's physics engine (GPU-native) when available.
    Falls back to numpy-based degradation otherwise.
    Plugs into Ultralytics trainer via on_train_batch_start.
    """
    def __init__(self, p: float = 0.85):
        self.p = p
        self.calls = 0

        if _PHYSICS_AVAILABLE:
            cfg = ClearSightConfig()
            # Raise p_clean so ~85% of images ARE degraded (matches p=0.85)
            cfg.weather.p_clean = 1.0 - p
            self.gen = build_weather_generator(cfg.weather)
            self.dev = pick_device("auto")
            print(f"[WeatherAug] Physics device: {self.dev}  |  p_clean={cfg.weather.p_clean:.2f}")
        else:
            self.gen = None
            self.dev = None

    def __call__(self, trainer):
        if not hasattr(trainer, "batch") or trainer.batch is None:
            return
        imgs = trainer.batch.get("img")
        if imgs is None:
            return

        B = imgs.shape[0]

        if _PHYSICS_AVAILABLE and self.gen is not None:
            # imgs is uint8 [B,3,H,W] on GPU → convert to float32 [0,1]
            imgs_float = imgs.float() / 255.0
            imgs_on_dev = imgs_float.to(self.dev)
            g = make_generator(seed=random.randint(0, 2**31 - 1), device=self.dev)
            severity = self.gen.sample_severity(B, device=self.dev, generator=g)
            result = self.gen.apply(imgs_on_dev, severity, generator=g)
            degraded = (result.images * 255.0).clamp(0, 255).byte().to(imgs.device)
            trainer.batch["img"] = degraded
        else:
            import numpy as np
            degraded = []
            for i in range(B):
                img_np = imgs[i].permute(1, 2, 0).cpu().numpy().astype(np.float32) / 255.0
                deg_np, _, _ = degrade_image(img_np, p=self.p)
                deg_t = torch.from_numpy(deg_np).permute(2, 0, 1)
                degraded.append((deg_t * 255.0).clamp(0, 255).byte())
            trainer.batch["img"] = torch.stack(degraded).to(imgs.device)

        self.calls += 1
        if self.calls % 50 == 0:
            print(f"[WeatherAug] {self.calls} batches physics-degraded so far")


def train(
    epochs: int = 20,
    batch: int = 16,
    device: str = "0",
    out: str = r"C:\build a thon\clearsight\runs\option_a",
):
    print("=" * 60)
    print("  ClearSight — Option A Training")
    print("  yolov8n.pt + weather augmentation (80 COCO classes kept)")
    print("=" * 60)

    model = YOLO("yolov8n.pt")

    # Register weather augmentation callback
    cb = WeatherAugCallback(p=0.85)
    model.add_callback("on_train_batch_start", cb)

    print(f"\n[Training] {epochs} epochs | batch={batch} | device={device}")
    print("[Training] 85% of batches will be weather-degraded")
    print("[Training] COCO 80 classes preserved — no head replacement\n")

    results = model.train(
        data="coco128.yaml",   # 128 COCO images, downloads automatically
        epochs=epochs,
        batch=batch,
        imgsz=640,
        device=device,
        project=out,
        name="clearsight_weather",
        exist_ok=True,
        verbose=True,
        # Keep pretrained weights — do NOT reinit head
        pretrained=True,
    )

    best = Path(out) / "clearsight_weather" / "weights" / "best.pt"
    print(f"\n✅ Done. Weather-hardened weights saved to:\n   {best}")
    print("\nNext — run the demo:")
    print(f'  python demo_v2.py --clearsight "{best}"')

    return best


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch",  type=int, default=16)
    p.add_argument("--device", type=str, default="0")
    p.add_argument("--out",    type=str, default=r"C:\build a thon\clearsight\runs\option_a")
    args = p.parse_args()
    train(args.epochs, args.batch, args.device, args.out)
