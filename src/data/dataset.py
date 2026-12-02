"""
Dataset and DataLoader utilities for ClearSight training.

ClearSightDataset
  Wraps any image folder (YOLO-format labels) and applies on-the-fly
  physics-based weather degradation so the model never sees the same
  degraded version of an image twice — maximum augmentation diversity.

DegradationCallback
  Plugs into the Ultralytics Trainer callback system (Phase 1 training)
  so we can degrade images after they are loaded but before the
  forward pass, without modifying Ultralytics internals.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.degradation.weather import degrade_image


# ───────────────────────────── Dataset ──────────────────────────────────────

class ClearSightDataset(Dataset):
    """
    YOLO-format image dataset with on-the-fly weather degradation.

    Directory structure expected:
        root/
          images/
            train/   *.jpg / *.png
            val/     *.jpg / *.png
          labels/
            train/   *.txt  (YOLO format: cls x y w h, normalised)
            val/     *.txt

    Args:
        img_dir:      path to images/train (or val)
        img_size:     square resize target (pixels)
        degradation_p:  probability of applying any degradation
        min_severity:   minimum degradation severity
        max_severity:   maximum degradation severity
        augment:        apply random H-flip and colour jitter
        conditions:     list of conditions to sample from (None → all)
        return_clean:   also return the un-degraded image
                        (needed for consistency loss in Phase 2)
    """

    SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(
        self,
        img_dir: str | Path,
        img_size: int = 640,
        degradation_p: float = 0.80,
        min_severity: float = 0.20,
        max_severity: float = 0.90,
        augment: bool = True,
        conditions: Optional[List[str]] = None,
        return_clean: bool = False,
    ) -> None:
        self.img_dir = Path(img_dir)
        self.img_size = img_size
        self.degradation_p = degradation_p
        self.min_severity = min_severity
        self.max_severity = max_severity
        self.augment = augment
        self.conditions = conditions  # None → sampled freely inside degrade_image
        self.return_clean = return_clean

        # Derive labels directory (images/train → labels/train)
        self.label_dir = Path(str(self.img_dir).replace("images", "labels"))

        self.img_paths = sorted(
            p for p in self.img_dir.rglob("*") if p.suffix.lower() in self.SUPPORTED_EXTS
        )
        if not self.img_paths:
            raise FileNotFoundError(f"No images found under {self.img_dir}")

        print(f"[ClearSightDataset] Found {len(self.img_paths)} images in {self.img_dir}")

    def __len__(self) -> int:
        return len(self.img_paths)

    def _load_labels(self, img_path: Path) -> np.ndarray:
        """Load YOLO-format labels; return empty array if .txt absent."""
        label_path = self.label_dir / (img_path.stem + ".txt")
        if not label_path.exists():
            return np.zeros((0, 5), dtype=np.float32)
        with open(label_path) as f:
            lines = f.read().strip().splitlines()
        if not lines:
            return np.zeros((0, 5), dtype=np.float32)
        return np.array(
            [list(map(float, l.split())) for l in lines], dtype=np.float32
        )

    def __getitem__(self, idx: int) -> Dict:
        img_path = self.img_paths[idx]

        # ── Load & resize ──────────────────────────────────────────────────
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            # Return blank item on read failure
            return self.__getitem__((idx + 1) % len(self))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.img_size, self.img_size))
        clean = rgb.astype(np.float32) / 255.0  # [H, W, 3] in [0, 1]

        # ── Augment clean image ────────────────────────────────────────────
        if self.augment and random.random() < 0.5:
            clean = clean[:, ::-1, :].copy()  # horizontal flip

        # ── Degrade ────────────────────────────────────────────────────────
        condition = random.choice(self.conditions) if self.conditions else None
        degraded, cond_name, severity = degrade_image(
            clean.copy(),
            condition=condition,
            p=self.degradation_p,
            min_severity=self.min_severity,
            max_severity=self.max_severity,
        )

        # ── Labels ─────────────────────────────────────────────────────────
        labels = self._load_labels(img_path)

        # ── To tensor ──────────────────────────────────────────────────────
        degraded_t = torch.from_numpy(degraded).permute(2, 0, 1)   # [3, H, W]
        clean_t    = torch.from_numpy(clean).permute(2, 0, 1)      # [3, H, W]
        labels_t   = torch.from_numpy(labels)                      # [N, 5]

        item = {
            "img":        degraded_t,          # input to ClearSight
            "condition":  cond_name,
            "severity":   torch.tensor(severity, dtype=torch.float32),
            "bboxes":     labels_t[:, 1:],     # [N, 4]  x y w h normalised
            "cls":        labels_t[:, 0],      # [N]     class indices
            "img_path":   str(img_path),
        }

        if self.return_clean:
            item["clean_img"] = clean_t

        return item

    @staticmethod
    def collate_fn(batch: List[Dict]) -> Dict:
        """Custom collate to handle variable-length label tensors."""
        imgs       = torch.stack([b["img"] for b in batch])
        severities = torch.stack([b["severity"] for b in batch])
        conditions = [b["condition"] for b in batch]
        img_paths  = [b["img_path"] for b in batch]

        # Concatenate labels with batch index
        all_bboxes, all_cls, batch_idx = [], [], []
        for i, b in enumerate(batch):
            n = b["bboxes"].shape[0]
            all_bboxes.append(b["bboxes"])
            all_cls.append(b["cls"])
            batch_idx.extend([i] * n)

        result = {
            "img":        imgs,
            "bboxes":     torch.cat(all_bboxes) if all_bboxes else torch.zeros(0, 4),
            "cls":        torch.cat(all_cls) if all_cls else torch.zeros(0),
            "batch_idx":  torch.tensor(batch_idx, dtype=torch.long),
            "severity":   severities,
            "condition":  conditions,
            "img_path":   img_paths,
        }

        if "clean_img" in batch[0]:
            result["clean_img"] = torch.stack([b["clean_img"] for b in batch])

        return result


# ───────────────────────── Ultralytics Callback ─────────────────────────────

class DegradationCallback:
    """
    Plug into Ultralytics Trainer for Phase 1 (baseline YOLO on degraded data).

    Usage:
        model = YOLO('yolov8n.pt')
        cb = DegradationCallback(p=0.8)
        model.add_callback('on_train_batch_start', cb)
        model.train(data='coco128.yaml', epochs=20)
    """

    def __init__(
        self,
        p: float = 0.80,
        min_severity: float = 0.20,
        max_severity: float = 0.90,
        conditions: Optional[List[str]] = None,
    ) -> None:
        self.p = p
        self.min_severity = min_severity
        self.max_severity = max_severity
        self.conditions = conditions

    def __call__(self, trainer) -> None:
        """Called by Ultralytics as `on_train_batch_start` hook."""
        if not hasattr(trainer, "batch") or trainer.batch is None:
            return

        imgs = trainer.batch.get("img")  # [B, 3, H, W] uint8
        if imgs is None:
            return

        B = imgs.shape[0]
        degraded_list: List[torch.Tensor] = []

        for i in range(B):
            # uint8 → float32 [0,1] → numpy [H,W,3]
            img_np = imgs[i].permute(1, 2, 0).cpu().numpy().astype(np.float32) / 255.0

            condition = random.choice(self.conditions) if self.conditions else None
            deg_np, _, _ = degrade_image(
                img_np,
                condition=condition,
                p=self.p,
                min_severity=self.min_severity,
                max_severity=self.max_severity,
            )
            # float32 [0,1] → uint8 tensor [3, H, W]
            deg_t = torch.from_numpy(deg_np).permute(2, 0, 1)
            degraded_list.append((deg_t * 255.0).clamp(0, 255).byte())

        trainer.batch["img"] = torch.stack(degraded_list).to(imgs.device)
