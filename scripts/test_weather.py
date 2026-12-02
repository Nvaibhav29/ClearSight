"""
Quick visual test of weather simulation.
Saves side-by-side PNG so you can judge quality.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from src.degradation.weather import apply_fog, apply_rain, apply_low_light, apply_glare, apply_mixed

# Load a real road image
img_path = r"C:\build a thon\clearsight\data\bdd100k\images\val\82b5764d-00000000.jpg"
img_bgr = cv2.imread(img_path)
img_bgr = cv2.resize(img_bgr, (640, 384))
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

conditions = {
    "original":  img_rgb,
    "fog":       apply_fog(img_rgb, 0.65),
    "rain":      apply_rain(img_rgb, 0.65),
    "night":     apply_low_light(img_rgb, 0.70),
    "glare":     apply_glare(img_rgb, 0.60),
    "mixed":     apply_mixed(img_rgb, 0.60),
}

# Build grid: 2 rows x 3 cols
row1 = []
row2 = []
items = list(conditions.items())

for i, (name, img) in enumerate(items):
    vis = (img * 255).clip(0, 255).astype(np.uint8)
    # Add label
    vis = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
    cv2.putText(vis, name.upper(), (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(vis, name.upper(), (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 1, cv2.LINE_AA)
    if i < 3:
        row1.append(vis)
    else:
        row2.append(vis)

grid = np.vstack([np.hstack(row1), np.hstack(row2)])

out_path = r"C:\build a thon\clearsight\results\weather_test.png"
Path(out_path).parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(out_path, grid)
print(f"Saved → {out_path}")
print("Open it and check how realistic the weather looks.")
