"""
prepare_demo_images.py
Copies the 5 user-uploaded road images to data/demo_images/
and applies ONE weather condition per image using our physics simulation.

Assignment:
  Image 1 (pedestrian crossing India)   → FOG       sev=0.75
  Image 2 (bikes on street)             → RAIN      sev=0.70
  Image 3 (cyclists + cars US)          → LOW LIGHT sev=0.80
  Image 4 (city intersection / glare)   → GLARE     sev=0.70
  Image 5 (Delhi road busy)             → MIXED     sev=0.65
"""

import sys, os, shutil
sys.path.insert(0, r"C:\build a thon\clearsight")

import cv2
import numpy as np
from src.degradation.weather import apply_fog, apply_rain, apply_low_light, apply_glare, apply_mixed

# ─── Paths ───────────────────────────────────────────────────────────────────
SRC_DIR = r"C:\Users\mysur\.gemini\antigravity\brain\c6ef09ee-034e-4b47-828f-2437081ef687\.user_uploaded"
DST_DIR = r"C:\build a thon\clearsight\data\demo_images"
os.makedirs(DST_DIR, exist_ok=True)

# ─── Mapping: src filename → (clean name, weather fn, severity, label) ───────
JOBS = [
    ("media_1796063161166_8d7e9049.jpg", "demo_1_pedestrians",  apply_fog,       0.75, "fog"),
    ("media_1796063167026_38c4eed1.jpg", "demo_2_bikes",        apply_rain,      0.70, "rain"),
    ("media_1796063180686_d367a03b.jpg", "demo_3_cyclists",     apply_low_light, 0.80, "low_light"),
    ("media_1796063186287_3e7e6a11.jpg", "demo_4_intersection", apply_glare,     0.70, "glare"),
    ("media_1796063196193_a5db7fb7.jpg", "demo_5_delhi",        apply_mixed,     0.65, "mixed"),
]

np.random.seed(42)   # reproducible mixed/rain randomness

for src_name, base, fn, sev, label in JOBS:
    src_path = os.path.join(SRC_DIR, src_name)
    
    # ── Load ──
    img_bgr = cv2.imread(src_path)
    if img_bgr is None:
        print(f"  [ERROR] Cannot read {src_path}")
        continue
    
    # ── Save clean copy ──
    clean_path = os.path.join(DST_DIR, f"{base}_clean.jpg")
    cv2.imwrite(clean_path, img_bgr)
    
    # ── Convert to float32 RGB [0,1] ──
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    
    # ── Apply weather ──
    degraded_rgb = fn(img_rgb, sev)
    
    # ── Convert back to uint8 BGR and save ──
    degraded_bgr = (np.clip(degraded_rgb, 0, 1) * 255).astype(np.uint8)
    degraded_bgr = cv2.cvtColor(degraded_bgr, cv2.COLOR_RGB2BGR)
    
    out_path = os.path.join(DST_DIR, f"{base}_{label}.jpg")
    cv2.imwrite(out_path, degraded_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    
    h, w = img_bgr.shape[:2]
    print(f"  ✓ {base}_{label}.jpg  ({w}x{h}, sev={sev})")

print("\nDone! Files saved to:", DST_DIR)
print("\nFull file list:")
for f in sorted(os.listdir(DST_DIR)):
    full = os.path.join(DST_DIR, f)
    size_kb = os.path.getsize(full) // 1024
    print(f"  {f}  ({size_kb} KB)")
