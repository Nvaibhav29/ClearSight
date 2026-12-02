"""
Physics-based adverse-weather synthesis for ClearSight training.
Realistic versions — not cartoon.

Implements four degradation modes:
  - Fog   : Depth-aware Koschmieder atmospheric scattering
  - Rain  : Motion-blurred soft streaks + wet surface + desaturation
  - Night : Gamma darkening + photon noise + streetlight halos
  - Glare : Real camera lens flare with chromatic aberration
  - Mixed : Random combination of two or more of the above

All functions operate on float32 NumPy arrays in [0, 1] range, BGR or RGB.
"""

import random
from typing import Optional, Tuple

import cv2
import numpy as np


# ─────────────────────────── FOG ────────────────────────────────────────────

def apply_fog(
    image: np.ndarray,
    severity: float = 0.5,
    depth_map: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Realistic depth-aware atmospheric scattering (Koschmieder model).
    Far objects disappear into white haze; near objects stay visible.

    I(x) = J(x) * t(x) + A * (1 - t(x))
    t(x) = exp(-beta * d(x))
    """
    h, w = image.shape[:2]

    if depth_map is None:
        # Objects at top of frame are farther away
        # Add large-scale spatial variation so fog patches look natural
        base = np.tile(np.linspace(0.2, 1.0, h, dtype=np.float32)[:, None], (1, w))

        # Large smooth noise blobs (not fine grain)
        noise_small = np.random.uniform(0, 1, (h // 8, w // 8)).astype(np.float32)
        noise = cv2.resize(noise_small, (w, h), interpolation=cv2.INTER_CUBIC)
        noise = cv2.GaussianBlur(noise, (0, 0), sigmaX=w // 10)
        noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-6)

        depth_map = np.clip(base * 0.7 + noise * 0.3, 0.0, 1.0)

    beta = severity * 3.5
    transmission = np.exp(-beta * depth_map)[:, :, None]  # [H, W, 1]

    # Atmospheric light — slightly warm/yellowish in daytime fog
    # slightly cool/grey in night fog
    brightness = image.mean()
    if brightness > 0.4:
        A = np.array([0.95, 0.94, 0.90], dtype=np.float32)  # warm
    else:
        A = np.array([0.80, 0.82, 0.86], dtype=np.float32)  # cool

    foggy = image * transmission + A * (1.0 - transmission)

    # Slight overall contrast reduction (fog scatters light globally)
    foggy = foggy * (1.0 - severity * 0.15) + severity * 0.08

    return np.clip(foggy, 0.0, 1.0).astype(np.float32)


# ─────────────────────────── RAIN ───────────────────────────────────────────

def apply_rain(
    image: np.ndarray,
    severity: float = 0.5,
    angle_range: Tuple[float, float] = (80.0, 100.0),
) -> np.ndarray:
    """
    Realistic rain simulation:
    - Motion-blurred soft streaks (not hard lines)
    - Depth-based density: more streaks = heavier rain
    - Background desaturation + contrast reduction
    - Wet surface darkening on lower portion of image
    - Slight blur (rain reduces sharpness)
    """
    h, w = image.shape[:2]
    result = image.copy()

    # ── 1. Background desaturation (rain makes colors duller) ───────────────
    # Convert to HSV, reduce saturation
    img_uint8 = (result * 255).clip(0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] *= max(0.0, 1.0 - severity * 0.5)   # reduce saturation
    hsv[:, :, 2] *= max(0.0, 1.0 - severity * 0.15)  # slightly darken
    hsv = np.clip(hsv, 0, 255).astype(np.uint8)
    result = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0

    # ── 2. Slight overall blur (rain obscures fine detail) ──────────────────
    blur_k = max(1, int(severity * 2))
    if blur_k % 2 == 0:
        blur_k += 1
    if blur_k > 1:
        result = cv2.GaussianBlur(result, (blur_k, blur_k), 0)

    # ── 3. Wet surface on bottom 30% (road is wet, slightly darker+reflective)
    wet_start = int(h * 0.70)
    wet_region = result[wet_start:, :]
    # Wet darkens and adds subtle reflection (flip top portion)
    wet_dark = wet_region * (1.0 - severity * 0.25)
    # Blend in a faint upside-down reflection of what's above
    reflect_src = result[wet_start - (h - wet_start): wet_start, :]
    reflect = cv2.flip(reflect_src, 0) * 0.12 * severity
    wet_region = np.clip(wet_dark + reflect, 0, 1)
    result[wet_start:, :] = wet_region

    # ── 4. Rain streaks ─────────────────────────────────────────────────────
    # Build streak layer at 2× resolution for anti-aliasing, then downscale
    scale = 2
    rain_layer = np.zeros((h * scale, w * scale), dtype=np.float32)

    num_streaks = int(severity * 1200 + 200)
    angle = random.uniform(*angle_range)   # mostly vertical, slight wind angle
    cos_a = np.cos(np.radians(angle))
    sin_a = np.sin(np.radians(angle))

    for _ in range(num_streaks):
        x1 = random.randint(-w // 4, (w + w // 4)) * scale
        y1 = random.randint(-h // 8, (h + h // 4)) * scale

        # Length varies — heavy rain has longer streaks
        length = int(random.uniform(15, 60) * severity * scale)
        # Opacity varies with depth — far streaks are more transparent
        opacity = random.uniform(0.2, 0.7) * severity
        thickness = 1

        x2 = int(x1 + length * cos_a)
        y2 = int(y1 + length * sin_a)

        cv2.line(rain_layer, (x1, y1), (x2, y2), opacity, thickness, cv2.LINE_AA)

    # Downscale for anti-aliased look
    rain_layer = cv2.resize(rain_layer, (w, h), interpolation=cv2.INTER_AREA)

    # Motion blur along streak direction to soften edges
    k = max(3, int(severity * 9))
    if k % 2 == 0:
        k += 1
    # Build a directional blur kernel along rain angle
    kernel = np.zeros((k, k), dtype=np.float32)
    center = k // 2
    for i in range(k):
        px = int(center + (i - center) * cos_a)
        py = int(center + (i - center) * sin_a)
        if 0 <= px < k and 0 <= py < k:
            kernel[py, px] = 1.0
    if kernel.sum() > 0:
        kernel /= kernel.sum()
        rain_layer = cv2.filter2D(rain_layer, -1, kernel)

    # Rain streaks are mostly white (slightly blue-tinted)
    rain_rgb = np.stack([
        rain_layer * 0.90,   # R
        rain_layer * 0.95,   # G
        rain_layer * 1.00,   # B — faint blue tint
    ], axis=-1)

    result = np.clip(result + rain_rgb, 0.0, 1.0).astype(np.float32)

    # ── 5. Light fog base (heavy rain reduces visibility) ───────────────────
    if severity > 0.3:
        result = apply_fog(result, severity * 0.3)

    return result


# ─────────────────────────── LOW LIGHT / NIGHT ──────────────────────────────

def apply_low_light(
    image: np.ndarray,
    severity: float = 0.5,
) -> np.ndarray:
    """
    Realistic night / low-light simulation:
    1. Gamma darkening (non-linear, as real cameras respond)
    2. Photon shot noise (Poisson) + read noise (Gaussian)
    3. Colour shift — orange streetlights, cool sky
    4. Streetlight / headlight halos at bright spots
    5. Slight local bloom around any remaining light sources
    """
    h, w = image.shape[:2]

    # ── 1. Gamma darkening ──────────────────────────────────────────────────
    gamma = 1.0 + severity * 5.0
    dark = np.power(np.clip(image, 1e-7, 1.0), gamma).astype(np.float32)

    # ── 2. Camera noise ─────────────────────────────────────────────────────
    # Poisson (shot noise — fewer photons at night)
    peak = max(20, int(600 * (1.0 - severity)))
    noisy = np.random.poisson(dark * peak).astype(np.float32) / peak

    # Gaussian read noise
    read_sigma = severity * 0.035
    noisy += np.random.normal(0, read_sigma, image.shape).astype(np.float32)

    # ── 3. Colour temperature shift ─────────────────────────────────────────
    # Streetlights = warm orange on road; sky = cool blue
    # Apply a vertical gradient: warmer bottom, cooler top
    warm_map = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    warm_map = np.tile(warm_map, (1, w, 3))

    warm_tint = np.array([1.08, 0.95, 0.80], dtype=np.float32)  # orange
    cool_tint = np.array([0.88, 0.92, 1.05], dtype=np.float32)  # blue

    tint = warm_tint * warm_map + cool_tint * (1 - warm_map)
    noisy = noisy * tint

    # ── 4. Streetlight halos ────────────────────────────────────────────────
    # Find bright spots in the ORIGINAL image (lights, windows, headlights)
    gray_orig = image.mean(axis=2)
    bright_mask = (gray_orig > 0.6).astype(np.float32)

    if bright_mask.sum() > 0 and severity > 0.3:
        # Bloom: heavily blur the bright mask and add it back as a warm halo
        halo_size = max(21, int(severity * 80))
        if halo_size % 2 == 0:
            halo_size += 1
        halo = cv2.GaussianBlur(bright_mask, (halo_size, halo_size), 0)
        halo = np.clip(halo * severity * 0.6, 0, 1)
        halo_rgb = np.stack([halo * 1.0, halo * 0.85, halo * 0.5], axis=-1)
        noisy = noisy + halo_rgb

    # ── 5. Slight overall blur (lens + noise smearing at high ISO) ──────────
    blur_k = max(1, int(severity * 1.5))
    if blur_k > 1:
        if blur_k % 2 == 0:
            blur_k += 1
        noisy = cv2.GaussianBlur(noisy, (blur_k, blur_k), 0)

    return np.clip(noisy, 0.0, 1.0).astype(np.float32)


# ─────────────────────────── GLARE ──────────────────────────────────────────

def apply_glare(
    image: np.ndarray,
    severity: float = 0.5,
) -> np.ndarray:
    """
    Realistic camera lens glare / flare:
    - Gaussian bloom around bright light sources
    - Chromatic aberration (R/G/B channels slightly shifted)
    - Anamorphic horizontal streak (the blue line you see in real cameras)
    - Polygonal aperture artifact (hexagonal bokeh ghost)
    - Overexposure haze
    """
    h, w = image.shape[:2]
    result = image.copy().astype(np.float32)

    gray = image.mean(axis=2)
    bright_threshold = max(0.50, 1.0 - severity * 0.5)
    bright_ys, bright_xs = np.where(gray > bright_threshold)

    if len(bright_xs) == 0:
        # No bright sources — just add a slight haze
        result = np.clip(result + severity * 0.08, 0, 1)
        return result.astype(np.float32)

    # ── 1. Chromatic aberration ──────────────────────────────────────────────
    # Shift R channel slightly left, B channel slightly right
    shift = max(1, int(severity * 6))
    r_channel = result[:, :, 0]
    b_channel = result[:, :, 2]
    # Translate using warpAffine
    M_r = np.float32([[1, 0, -shift], [0, 1, 0]])
    M_b = np.float32([[1, 0,  shift], [0, 1, 0]])
    result[:, :, 0] = cv2.warpAffine(r_channel, M_r, (w, h))
    result[:, :, 2] = cv2.warpAffine(b_channel, M_b, (w, h))

    num_sources = min(len(bright_xs), int(severity * 3) + 1)
    indices = random.sample(range(len(bright_xs)), num_sources)

    for idx in indices:
        cx = int(bright_xs[idx])
        cy = int(bright_ys[idx])

        # ── 2. Bloom (soft Gaussian glow) ───────────────────────────────────
        bloom_layer = np.zeros((h, w), dtype=np.float32)
        bloom_layer[cy, cx] = 1.0
        bloom_size = max(21, int(severity * w * 0.25))
        if bloom_size % 2 == 0:
            bloom_size += 1
        bloom = cv2.GaussianBlur(bloom_layer, (bloom_size, bloom_size), 0)
        bloom = bloom / (bloom.max() + 1e-6) * severity * 0.8

        bloom_rgb = np.stack([bloom * 1.0, bloom * 0.95, bloom * 0.85], axis=-1)
        result = np.clip(result + bloom_rgb, 0, 1)

        # ── 3. Anamorphic horizontal streak (blue-ish line across frame) ────
        streak_layer = np.zeros((h, w), dtype=np.float32)
        streak_layer[cy, :] = severity * 0.4
        # Falloff from center
        falloff = np.exp(-((np.arange(w) - cx) ** 2) / (2 * (w * 0.3) ** 2))
        streak_layer[cy, :] *= falloff
        streak_blur = cv2.GaussianBlur(streak_layer, (1, max(3, int(severity * 15) | 1)), 0)
        streak_rgb = np.stack([streak_blur * 0.5, streak_blur * 0.7, streak_blur * 1.0], axis=-1)
        result = np.clip(result + streak_rgb, 0, 1)

        # ── 4. Aperture ghost (reflected image of bright source, opposite side)
        ghost_cx = w - cx
        ghost_cy = h - cy
        ghost_layer = np.zeros((h, w), dtype=np.float32)
        ghost_layer = cv2.circle(
            ghost_layer,
            (int(ghost_cx), int(ghost_cy)),
            max(5, int(severity * 30)),
            severity * 0.25,
            -1,
        )
        ghost_layer = cv2.GaussianBlur(ghost_layer, (21, 21), 0)
        ghost_rgb = np.stack([ghost_layer * 0.6, ghost_layer * 0.8, ghost_layer * 1.0], axis=-1)
        result = np.clip(result + ghost_rgb, 0, 1)

    # ── 5. Overexposure haze (whole image slightly washed out) ───────────────
    result = result * (1 - severity * 0.1) + severity * 0.06

    return np.clip(result, 0.0, 1.0).astype(np.float32)


# ─────────────────────────── MIXED ──────────────────────────────────────────

def apply_mixed(
    image: np.ndarray,
    severity: float = 0.5,
) -> np.ndarray:
    """
    Random combination of 2 conditions at reduced individual severity.
    E.g. night + rain, fog + glare, rain + low-light.
    """
    conditions = ["fog", "rain", "low_light", "glare"]
    chosen = random.sample(conditions, k=2)
    s = severity * 0.75   # reduce per-condition severity so combined isn't overwhelming

    result = image.copy()
    for cond in chosen:
        if cond == "fog":
            result = apply_fog(result, s)
        elif cond == "rain":
            result = apply_rain(result, s)
        elif cond == "low_light":
            result = apply_low_light(result, s)
        elif cond == "glare":
            result = apply_glare(result, s)

    return result


# ─────────────────────────── MASTER FUNCTION ────────────────────────────────

def degrade_image(
    image: np.ndarray,
    condition: Optional[str] = None,
    severity: Optional[float] = None,
    p: float = 1.0,
    min_severity: float = 0.30,
    max_severity: float = 0.85,
) -> Tuple[np.ndarray, str, float]:
    """
    Apply a random (or specified) weather degradation to an image.

    Args:
        image:        float32 [H, W, 3] in [0, 1]
        condition:    'fog' | 'rain' | 'low_light' | 'glare' | 'mixed' | None (random)
        severity:     float in [0, 1] | None (random in [min_severity, max_severity])
        p:            probability of applying any degradation (1.0 = always)
        min_severity: lower bound for random severity
        max_severity: upper bound for random severity

    Returns:
        (degraded_image, condition_name, severity_used)
    """
    if random.random() > p:
        return image.copy(), "clean", 0.0

    if condition is None:
        condition = random.choice(["fog", "rain", "low_light", "glare", "mixed"])

    if severity is None:
        severity = random.uniform(min_severity, max_severity)

    severity = float(np.clip(severity, 0.0, 1.0))

    fn_map = {
        "fog":       apply_fog,
        "rain":      apply_rain,
        "low_light": apply_low_light,
        "glare":     apply_glare,
        "mixed":     apply_mixed,
    }

    fn = fn_map.get(condition, apply_fog)
    degraded = fn(image, severity)

    return degraded, condition, severity
