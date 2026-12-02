"""
Condition Estimator for ClearSight (01 · Weather Inspector).

Produces a continuous severity vector  z ∈ [0, 1]^4
  z[0] = fog severity
  z[1] = rain severity
  z[2] = low_light severity
  z[3] = glare severity

where 0 = condition not present or negligible, and 1 = very severe condition.

Architecture:
  - GPU-vectorized physics cues (fast, interpretable, zero CPU roundtrip):
      • Dark-channel prior    → fog / haze indicator
      • FFT high-freq deficit → clarity / blur measure
      • Brightness deficit    → low-light indicator
      • Local contrast        → visibility degradation signal
      • Rain streak anisotropy & splash texture → directional rain / wet-road cues
      • Highlight clip fraction & desaturation  → glare vs normal headlights / overcast
  - Visual backbone:
      • "tiny" (default for offline unit tests, zero weights download)
      • "mobilenet_v3_small" (pretrained visual backbone for real-world generalization)
  - Fusion MLP:
      concatenates visual embedding + 8 physics cues → z (4-d, Sigmoid)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


CONDITION_NAMES: tuple[str, ...] = ("fog", "rain", "low_light", "glare")


# ──────────────────────────── Hand-crafted physics cues ─────────────────────

def _dark_channel_prior(image_np: np.ndarray, patch_size: int = 15) -> float:
    """Dark-channel prior (He et al., 2009) for a single NumPy image."""
    dark = np.min(image_np, axis=2)
    kernel = np.ones((patch_size, patch_size), np.uint8)
    dark = cv2.erode(dark, kernel)
    return float(dark.mean())


def _fft_hf_ratio(gray: np.ndarray) -> float:
    """Fraction of FFT energy in high-frequency bands for a single grayscale image."""
    fft = np.fft.fft2(gray)
    fft_shift = np.fft.fftshift(fft)
    magnitude = np.abs(fft_shift)

    h, w = magnitude.shape
    lf_mask = np.zeros_like(magnitude)
    lf_mask[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = 1.0
    lf_energy = (magnitude * lf_mask).sum()
    total_energy = magnitude.sum() + 1e-8
    return float(1.0 - lf_energy / total_energy)


def compute_physics_cues(images: torch.Tensor, patch_size: int = 15) -> torch.Tensor:
    """
    Compute the 4 core vectorized physics cues directly on a PyTorch tensor batch.

    Returns [B, 4]: [dark_channel_prior, 1 - fft_hf_ratio, 1 - mean_brightness, local_contrast]
    """
    x = images.float().clamp(0.0, 1.0)
    _, _, h, w = x.shape
    pad = patch_size // 2

    min_rgb = x.min(dim=1, keepdim=True).values
    dark_eroded = -F.max_pool2d(-min_rgb, kernel_size=patch_size, stride=1, padding=pad)
    dark_prior = dark_eroded.mean(dim=(1, 2, 3))

    weights = x.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    gray = (x * weights).sum(dim=1, keepdim=True)

    fft = torch.fft.fft2(gray.squeeze(1))
    fft_shift = torch.fft.fftshift(fft, dim=(-2, -1))
    mag = fft_shift.abs()
    lf_energy = mag[:, h // 4: 3 * h // 4, w // 4: 3 * w // 4].sum(dim=(-2, -1))
    total_energy = mag.sum(dim=(-2, -1)) + 1e-8
    lf_fraction = (lf_energy / total_energy).clamp(0.0, 1.0)

    brightness_deficit = (1.0 - gray.mean(dim=(1, 2, 3))).clamp(0.0, 1.0)

    local_mean = F.avg_pool2d(gray, kernel_size=patch_size, stride=1, padding=pad)
    local_sq_mean = F.avg_pool2d(gray * gray, kernel_size=patch_size, stride=1, padding=pad)
    local_std = (local_sq_mean - local_mean * local_mean).clamp(min=0.0).sqrt().mean(dim=(1, 2, 3))
    global_std = gray.std(dim=(1, 2, 3), unbiased=False)
    local_contrast = (local_std * 2.0 + global_std).clamp(0.0, 1.0)

    return torch.stack(
        [dark_prior, lf_fraction, brightness_deficit, local_contrast],
        dim=1,
    ).to(dtype=images.dtype)


def compute_extended_cues(images: torch.Tensor, patch_size: int = 15) -> torch.Tensor:
    """
    Compute 8 vectorized physics cues [B, 8]:
      0: dark_channel_prior
      1: fft_hf_deficit
      2: brightness_deficit
      3: local_contrast
      4: rain_streak_anisotropy  (coherent vertical vs horizontal streak energy)
      5: rain_splash_texture     (fine high-pass texture in lower road region)
      6: glare_clip_fraction     (overexposed highlight area)
      7: saturation_deficit      (1 - mean HSV saturation)
    """
    core = compute_physics_cues(images, patch_size=patch_size)
    x = images.float().clamp(0.0, 1.0)
    _, _, h, w = x.shape

    weights = x.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    gray = (x * weights).sum(dim=1, keepdim=True)

    # 5. Coherent vertical rain-streak anisotropy
    hp_x = gray - F.avg_pool2d(gray, kernel_size=(1, 9), stride=1, padding=(0, 4))
    v_coh = F.avg_pool2d(hp_x, kernel_size=(15, 1), stride=1, padding=(7, 0)).abs()
    hp_y = gray - F.avg_pool2d(gray, kernel_size=(9, 1), stride=1, padding=(4, 0))
    h_coh = F.avg_pool2d(hp_y, kernel_size=(1, 15), stride=1, padding=(0, 7)).abs()
    v_score = v_coh[:, :, : int(h * 0.78), :].mean(dim=(1, 2, 3))
    h_score = h_coh[:, :, : int(h * 0.78), :].mean(dim=(1, 2, 3))
    v_ratio = v_score / (v_score + h_score + 1e-6)
    rain_streak = ((v_ratio - 0.45).clamp(min=0.0) * 2.5 + (v_score * 8.0)).clamp(0.0, 1.0)

    # 6. Fine splash / droplet high-pass texture in lower 55%
    hp = (gray - F.avg_pool2d(gray, kernel_size=5, stride=1, padding=2)).abs()
    lower_hp = hp[:, :, int(h * 0.45):, :].mean(dim=(1, 2, 3))
    rain_splash = (lower_hp * 10.0).clamp(0.0, 1.0)

    # 7. Overexposed highlight area
    bright_mask = (x.min(dim=1).values > 0.85) | (gray.squeeze(1) > 0.90)
    glare_clip = (bright_mask.float().mean(dim=(1, 2)) * 4.0).clamp(0.0, 1.0)

    # 8. Saturation deficit
    max_c = x.max(dim=1).values
    min_c = x.min(dim=1).values
    sat = (max_c - min_c) / (max_c + 1e-4)
    sat_deficit = (1.0 - sat.mean(dim=(1, 2))).clamp(0.0, 1.0)

    extra = torch.stack([rain_streak, rain_splash, glare_clip, sat_deficit], dim=1)
    return torch.cat([core, extra], dim=1).to(dtype=images.dtype)


# ──────────────────────────── Backbone + Fusion MLP ─────────────────────────

class ConditionEstimator(nn.Module):
    """
    Condition estimator: CNN backbone + 8 physics cues → severity vector z ∈ [0,1]^4.

    Forward input:  [B, 3, H, W]  (RGB in [0, 1]; internally resized to 224×224)
    Forward output: [B, 4]        z = [fog, rain, low_light, glare]
    """

    _RESIZE = 224
    _NUM_CUES = 8
    CONDITION_NAMES = CONDITION_NAMES

    def __init__(
        self,
        condition_dim: int = 4,
        hidden_dim: int = 128,
        backbone: str = "tiny",
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        self.condition_dim = condition_dim
        self.hidden_dim = hidden_dim
        self.backbone_name = backbone

        if backbone == "mobilenet_v3_small":
            import torchvision.models as tv_models
            weights = (
                tv_models.MobileNet_V3_Small_Weights.DEFAULT
                if pretrained else None
            )
            mn = tv_models.mobilenet_v3_small(weights=weights)
            self.cnn_early = mn.features[:4]   # 24 ch @ 28×28 (preserves fine rain streaks & droplets)
            self.cnn = nn.Sequential(
                mn.features[4:],
                nn.AdaptiveAvgPool2d(1),
            )
            cnn_out_dim = 576 + 48             # deep (576) + early avg/max (24+24)
            self.register_buffer(
                "_img_mean",
                torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
            )
            self.register_buffer(
                "_img_std",
                torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
            )
        else:
            # Lightweight 3-layer Tiny CNN (offline zero-dependency default)
            self.cnn = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d(4),
            )
            cnn_out_dim = 64 * 4 * 4  # = 1024

        # ── Fusion MLP ──────────────────────────────────────────────────────
        self.fusion = nn.Sequential(
            nn.Linear(cnn_out_dim + self._NUM_CUES, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, condition_dim),
            nn.Sigmoid(),
        )

        if backbone != "mobilenet_v3_small" or not pretrained:
            self._init_weights(init_cnn=(backbone != "mobilenet_v3_small"))

    def _init_weights(self, init_cnn: bool = True) -> None:
        targets = self.modules() if init_cnn else self.fusion.modules()
        for m in targets:
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def _prepare_input(self, images: torch.Tensor) -> torch.Tensor:
        if images.shape[-2:] != (self._RESIZE, self._RESIZE):
            return F.interpolate(
                images.float(),
                size=(self._RESIZE, self._RESIZE),
                mode="bilinear",
                align_corners=False,
            )
        return images.float()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: [B, 3, H, W] float32 — RGB values in [0, 1]
        Returns:
            z: [B, condition_dim] float32 — severity estimates in [0, 1]
        """
        x = self._prepare_input(images)
        if self.backbone_name == "mobilenet_v3_small":
            cnn_in = (x - self._img_mean) / self._img_std
            early = self.cnn_early(cnn_in)
            early_avg = F.adaptive_avg_pool2d(early, 1).flatten(1)
            early_max = F.adaptive_max_pool2d(early, 1).flatten(1)
            deep = self.cnn(early).flatten(1)
            cnn_feat = torch.cat([deep, early_avg, early_max], dim=1)
        else:
            cnn_feat = self.cnn(x).flatten(1)

        with torch.no_grad():
            physics_cues = compute_extended_cues(x)        # [B, 8]

        combined = torch.cat([cnn_feat, physics_cues], dim=1)
        return self.fusion(combined)

    @torch.no_grad()
    def infer_condition_name(self, z: torch.Tensor, threshold: float = 0.35) -> List[str]:
        """Map severity vector z → human-readable condition label(s)."""
        labels = []
        for b in range(z.shape[0]):
            active = [
                self.CONDITION_NAMES[i]
                for i in range(min(4, z.shape[1]))
                if float(z[b, i]) >= threshold
            ]
            labels.append("+".join(active) if active else "clean")
        return labels

    @torch.no_grad()
    def inspect(
        self,
        image: Union[np.ndarray, torch.Tensor],
        is_bgr: bool = True,
        threshold: float = 0.35,
    ) -> Dict[str, Any]:
        """Run full weather inspection on a single image."""
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device

        if isinstance(image, np.ndarray):
            arr = image
            if is_bgr:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
            if arr.dtype == np.uint8:
                arr = arr.astype(np.float32) / 255.0
            else:
                arr = arr.astype(np.float32)
            tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
        else:
            tensor = image.to(device).float()
            if tensor.ndim == 3:
                tensor = tensor.unsqueeze(0)

        x = self._prepare_input(tensor)
        cues = compute_extended_cues(x)[0]
        z = self.forward(x)[0]

        z_list = [round(float(v), 4) for v in z.cpu().tolist()]
        cues_list = [round(float(v), 4) for v in cues.cpu().tolist()]
        active = [
            name for name, val in zip(self.CONDITION_NAMES, z_list) if val >= threshold
        ]

        if was_training:
            self.train()

        return {
            "z": z_list,
            "scores": {name: val for name, val in zip(self.CONDITION_NAMES, z_list)},
            "cues": {
                "dark_channel_prior": cues_list[0],
                "fft_hf_deficit": cues_list[1],
                "brightness_deficit": cues_list[2],
                "local_contrast": cues_list[3],
                "rain_streak_anisotropy": cues_list[4],
                "rain_splash_texture": cues_list[5],
                "glare_clip_fraction": cues_list[6],
                "saturation_deficit": cues_list[7],
            },
            "active_conditions": active,
            "label": "+".join(active) if active else "clean",
            "overall_severity": max(z_list) if z_list else 0.0,
        }

    def save(self, path: Union[str, Path], extra: Optional[Dict[str, Any]] = None) -> Path:
        """Save ConditionEstimator checkpoint to disk."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "estimator_state": self.state_dict(),
            "condition_dim": self.condition_dim,
            "hidden_dim": self.hidden_dim,
            "backbone": self.backbone_name,
            "num_cues": self._NUM_CUES,
            "condition_names": list(self.CONDITION_NAMES),
        }
        if extra:
            payload.update(extra)
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def load(
        cls,
        path: Union[str, Path],
        map_location: str = "cpu",
    ) -> "ConditionEstimator":
        """Load ConditionEstimator from best_ce.pt or best_cafm.pt offline."""
        ckpt = torch.load(path, map_location=map_location)
        if isinstance(ckpt, dict) and "estimator_state" in ckpt:
            cond_dim = int(ckpt.get("condition_dim", 4))
            hidden_dim = int(ckpt.get("hidden_dim", 128))
            backbone = str(ckpt.get("backbone", "tiny"))
            model = cls(
                condition_dim=cond_dim,
                hidden_dim=hidden_dim,
                backbone=backbone,
                pretrained=False,
            )
            model.load_state_dict(ckpt["estimator_state"])
        else:
            model = cls()
            model.load_state_dict(ckpt)
        model.eval()
        return model
