"""
Two-phase training pipeline for ClearSight.

Phase 1 — Baseline on degraded data
  Uses Ultralytics' own Trainer with a DegradationCallback hooked in.
  This fine-tunes YOLOv8n so it learns to detect through fog/rain/night.
  Run time: ~20 epochs on coco128 → ~10 min on a mid-range GPU.

Phase 2 — CAFM fine-tuning
  Loads the Phase 1 checkpoint, freezes the backbone, and trains only
  the ConditionEstimator + CAFM layers using:
    • Detection loss  (Ultralytics v8DetectionLoss)
    • Consistency loss (L2 distance between CAFM features and clean-teacher)
  Run time: ~10 epochs → ~5 min on the same hardware.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add project root to sys.path so src imports work when called directly
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data.dataset import ClearSightDataset, DegradationCallback
from src.degradation.weather import degrade_image
from src.model.clearsight import ClearSight


# ─────────────────────────── Phase 1 ────────────────────────────────────────

class Phase1Trainer:
    """
    Fine-tune vanilla YOLOv8 on physics-degraded images using Ultralytics API.

    This is the simplest path: just hook the DegradationCallback into the
    Ultralytics trainer so every batch is degraded before the forward pass.

    Args:
        data_yaml:    path to a YOLO-format dataset YAML
                      (use 'coco128.yaml' for a quick 24-h hackathon demo)
        output_dir:   where to save checkpoints
        epochs:       training epochs
        batch_size:   images per batch
        img_size:     square input resolution
        yolo_model:   base checkpoint, e.g. 'yolov8n.pt'
        device:       'cuda', 'cpu', or '' (auto)
        degradation_p: probability of degrading each image
    """

    def __init__(
        self,
        data_yaml: str = "coco128.yaml",
        output_dir: str = "runs/phase1",
        epochs: int = 20,
        batch_size: int = 16,
        img_size: int = 640,
        yolo_model: str = "yolov8n.pt",
        device: str = "",
        degradation_p: float = 0.80,
    ) -> None:
        self.data_yaml = data_yaml
        self.output_dir = output_dir
        self.epochs = epochs
        self.batch_size = batch_size
        self.img_size = img_size
        self.yolo_model = yolo_model
        self.device = device
        self.degradation_p = degradation_p

    def run(self) -> Path:
        """
        Train and return path to best checkpoint.
        """
        from ultralytics import YOLO

        model = YOLO(self.yolo_model)

        # Register degradation callback (applied before each training batch)
        cb = DegradationCallback(p=self.degradation_p)
        model.add_callback("on_train_batch_start", cb)

        print(
            f"\n[Phase 1] Fine-tuning {self.yolo_model} on DEGRADED data "
            f"({self.epochs} epochs, batch={self.batch_size})\n"
        )

        results = model.train(
            data=self.data_yaml,
            epochs=self.epochs,
            batch=self.batch_size,
            imgsz=self.img_size,
            device=self.device,
            project=self.output_dir,
            name="clearsight_p1",
            exist_ok=True,
            verbose=True,
        )

        best_ckpt = Path(self.output_dir) / "clearsight_p1" / "weights" / "best.pt"
        print(f"\n[Phase 1] ✅ Done. Best checkpoint: {best_ckpt}")
        return best_ckpt


# ─────────────────────────── Phase 2 ────────────────────────────────────────

class Phase2Trainer:
    """
    Fine-tune CAFM + ConditionEstimator on top of a Phase 1 checkpoint.

    The backbone is FROZEN; only the CAFM and ConditionEstimator are updated.
    Two losses are used:
      L_det     : Ultralytics v8DetectionLoss  (detection quality)
      L_consist : MSE between student (CAFM) and teacher (clean) backbone
                  features — keeps CAFM from distorting clean-image features

    Args:
        clearsight_model: pre-built ClearSight instance (call freeze_backbone first)
        dataloader:       returns batches with 'img', 'clean_img', 'bboxes', 'cls', ...
        output_dir:       checkpoint save directory
        epochs:           number of training epochs
        lr:               learning rate for CAFM + ConditionEstimator
        consist_weight:   weight for consistency loss (λ)
        device:           'cuda' or 'cpu'
        log_every:        log loss every N batches
    """

    def __init__(
        self,
        clearsight_model: ClearSight,
        dataloader: DataLoader,
        output_dir: str = "runs/phase2",
        epochs: int = 10,
        lr: float = 1e-3,
        consist_weight: float = 0.5,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        log_every: int = 10,
    ) -> None:
        self.model = clearsight_model.to(device)
        self.dataloader = dataloader
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.epochs = epochs
        self.lr = lr
        self.consist_weight = consist_weight
        self.device = device
        self.log_every = log_every

        # Freeze backbone; only train CAFM + estimator
        self.model.freeze_backbone()
        self.model.build_teacher()

        param_groups = [
            {"params": self.model.cafm_layers.parameters(), "lr": lr},
            {"params": self.model.condition_estimator.parameters(), "lr": lr * 0.5},
        ]
        self.optimizer = optim.AdamW(param_groups, weight_decay=1e-4)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=epochs, eta_min=lr * 0.01
        )

        # Consistency loss
        self.mse = nn.MSELoss()

        # Detection loss from Ultralytics
        try:
            from ultralytics.utils.loss import v8DetectionLoss
            self._det_loss_fn = v8DetectionLoss(self.model.detector)
            self._has_det_loss = True
        except Exception as e:
            print(f"[Phase2] Warning: could not load v8DetectionLoss ({e}). "
                  "Will use consistency loss only.")
            self._has_det_loss = False

    def _consistency_loss(
        self,
        degraded_imgs: torch.Tensor,
        clean_imgs: torch.Tensor,
    ) -> torch.Tensor:
        """
        MSE between student CAFM backbone features and frozen teacher features.
        Forces CAFM to produce features similar to those from clean images.
        """
        # Teacher: clean image → backbone features (frozen)
        teacher_feats = self.model.teacher_features(clean_imgs)

        # Student: degraded image → backbone features (through CAFM hooks)
        student_feats: list = []

        def _capture(_m, _inp, out):
            if isinstance(out, torch.Tensor):
                student_feats.append(out)

        hooks = [
            self.model.detector.model[idx].register_forward_hook(_capture)
            for idx in self.model.backbone_stages
        ]

        self.model._condition_vector = self.model.condition_estimator(degraded_imgs)
        self.model.detector(degraded_imgs)
        self.model._condition_vector = None

        for h in hooks:
            h.remove()

        # Sum MSE across stages (truncate to available)
        total = torch.tensor(0.0, device=self.device, requires_grad=True)
        for sf, tf in zip(student_feats, teacher_feats):
            total = total + self.mse(sf, tf.detach())
        return total / max(len(student_feats), 1)

    def train_one_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.detector.train()
        self.model.cafm_layers.train()
        self.model.condition_estimator.train()

        running: Dict[str, float] = {"consist": 0.0, "total": 0.0}

        for batch_i, batch in enumerate(tqdm(self.dataloader, desc=f"Epoch {epoch+1}")):
            imgs_deg   = batch["img"].to(self.device)
            imgs_clean = batch.get("clean_img", imgs_deg).to(self.device)

            self.optimizer.zero_grad()

            # ── Consistency loss ──────────────────────────────────────────
            l_consist = self._consistency_loss(imgs_deg, imgs_clean)
            loss = self.consist_weight * l_consist

            # ── Detection loss (if available) ─────────────────────────────
            if self._has_det_loss:
                try:
                    self.model._condition_vector = \
                        self.model.condition_estimator(imgs_deg)
                    preds = self.model.detector(imgs_deg)
                    self.model._condition_vector = None

                    batch_gpu = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                                 for k, v in batch.items()}
                    l_det, _ = self._det_loss_fn(preds, batch_gpu)
                    loss = loss + l_det
                    running.setdefault("det", 0.0)
                    running["det"] += l_det.item()
                except Exception:
                    pass   # skip det loss if batch format mismatch

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.model.cafm_layers.parameters()) +
                list(self.model.condition_estimator.parameters()),
                max_norm=1.0,
            )
            self.optimizer.step()

            running["consist"] += l_consist.item()
            running["total"]   += loss.item()

            if (batch_i + 1) % self.log_every == 0:
                n = batch_i + 1
                log_str = " | ".join(f"{k}: {v/n:.4f}" for k, v in running.items())
                print(f"  [Batch {n:4d}] {log_str}")

        n_batches = len(self.dataloader)
        return {k: v / n_batches for k, v in running.items()}

    def run(self) -> Path:
        """Train for all epochs; save best checkpoint."""
        print(f"\n[Phase 2] Fine-tuning CAFM + ConditionEstimator "
              f"({self.epochs} epochs)\n")

        best_loss = float("inf")
        best_ckpt = self.output_dir / "best_cafm.pt"

        for epoch in range(self.epochs):
            metrics = self.train_one_epoch(epoch)
            self.scheduler.step()

            epoch_loss = metrics["total"]
            print(f"\n[Phase 2] Epoch {epoch+1}/{self.epochs} — "
                  + " | ".join(f"{k}: {v:.4f}" for k, v in metrics.items()))

            if epoch_loss < best_loss:
                best_loss = epoch_loss
                torch.save(
                    {
                        "epoch": epoch,
                        "cafm_state":      self.model.cafm_layers.state_dict(),
                        "estimator_state": self.model.condition_estimator.state_dict(),
                        "loss": best_loss,
                    },
                    best_ckpt,
                )
                print(f"  💾 Saved best CAFM checkpoint → {best_ckpt}")

        print(f"\n[Phase 2] ✅ Done. Best checkpoint: {best_ckpt}")
        return best_ckpt
