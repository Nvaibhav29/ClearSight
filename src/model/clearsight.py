"""
ClearSight: Full model combining YOLOv8 backbone with CAFM layers
injected via PyTorch forward hooks + ConditionEstimator.

Design principles
─────────────────
• Camera-only: no LiDAR / thermal sensors needed.
• Train once: one checkpoint handles fog, rain, night, glare, mixed.
• Adapt online: test-time BN adaptation (TENT-style) with no labels.
• Minimal overhead: CAFM adds < 2 % parameters to YOLOv8n.

Forward flow
────────────
  images → ConditionEstimator → z [B, 4]
  images → YOLOv8n backbone (with CAFM hooks @ stages 2,4,6,9) → features
        → YOLOv8n neck (PAN-FPN) + head → detections
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .cafm import CAFM
from .condition_estimator import ConditionEstimator


# ───────────────────────────────────────────────────────────────────────────

class ClearSight(nn.Module):
    """
    All-weather YOLOv8 detector with Condition-Aware Feature Modulation.

    Args:
        yolo_path:        path to a YOLOv8 .pt weight file (e.g. 'yolov8n.pt')
        condition_dim:    length of the condition severity vector z (default 4)
        cafm_hidden_dim:  hidden layer size in each CAFM MLP
        backbone_stages:  indices in model.model where CAFM hooks are inserted
                          [2, 4, 6, 9] for YOLOv8n (C2f × 3 + SPPF)
        tta_enabled:      enable test-time BN adaptation at inference
    """

    _BACKBONE_STAGES_DEFAULT = [2, 4, 6, 9]

    def __init__(
        self,
        yolo_path: str = "yolov8n.pt",
        condition_dim: int = 4,
        cafm_hidden_dim: int = 64,
        backbone_stages: Optional[List[int]] = None,
        tta_enabled: bool = True,
    ) -> None:
        super().__init__()

        self.condition_dim = condition_dim
        self.backbone_stages = backbone_stages or self._BACKBONE_STAGES_DEFAULT
        self.tta_enabled = tta_enabled

        # ── Load pre-trained YOLOv8 detector ──────────────────────────────
        from ultralytics import YOLO as _YOLO
        _yolo_wrapper = _YOLO(yolo_path)
        self.detector: nn.Module = _yolo_wrapper.model   # DetectionModel
        self.detector.eval()

        # ── Condition Estimator ────────────────────────────────────────────
        self.condition_estimator = ConditionEstimator(condition_dim)

        # ── CAFM layers (auto-sized by probing backbone) ───────────────────
        self._condition_vector: Optional[torch.Tensor] = None
        self._hooks: List[torch.utils.hooks.RemovableHook] = []
        self.cafm_layers: Optional[nn.ModuleList] = None

        self._init_cafm(cafm_hidden_dim)

        # ── Teacher copy for clean-consistency loss (Phase 2 training) ─────
        self._teacher: Optional[nn.Module] = None

    # ──────────────────────────── CAFM initialisation ───────────────────────

    def _probe_backbone_channels(self) -> List[int]:
        """
        Run a dummy forward pass to find feature-map channel widths at each
        CAFM injection point.  Hooks are removed afterwards.
        """
        channels: List[int] = []
        temp_hooks: List = []

        def _make_probe(ch_list: list):
            def _hook(_m, _inp, out):
                if isinstance(out, torch.Tensor):
                    ch_list.append(int(out.shape[1]))
            return _hook

        for idx in self.backbone_stages:
            temp_hooks.append(
                self.detector.model[idx].register_forward_hook(_make_probe(channels))
            )

        dummy = torch.zeros(1, 3, 640, 640, device=next(self.detector.parameters()).device)
        with torch.no_grad():
            try:
                self.detector(dummy)
            except Exception:
                pass   # detection head may raise; backbone hooks already fired

        for h in temp_hooks:
            h.remove()

        # Fallback if probing failed for some stages
        defaults = [64, 128, 256, 256]
        while len(channels) < len(self.backbone_stages):
            channels.append(defaults[len(channels)])

        return channels[: len(self.backbone_stages)]

    def _init_cafm(self, hidden_dim: int) -> None:
        """Build CAFM modules and register permanent forward hooks."""
        channels = self._probe_backbone_channels()
        print(f"[ClearSight] CAFM backbone channels: {channels}")

        self.cafm_layers = nn.ModuleList(
            [CAFM(ch, self.condition_dim, hidden_dim) for ch in channels]
        )
        self._register_cafm_hooks()

    def _register_cafm_hooks(self) -> None:
        """(Re-)register CAFM forward hooks on the backbone layers."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

        for stage_i, layer_idx in enumerate(self.backbone_stages):
            cafm = self.cafm_layers[stage_i]

            def _make_hook(_cafm: CAFM):
                def _hook(_module, _inp, output: torch.Tensor):
                    if self._condition_vector is None:
                        return output
                    if not isinstance(output, torch.Tensor):
                        return output
                    return _cafm(output, self._condition_vector)
                return _hook

            h = self.detector.model[layer_idx].register_forward_hook(_make_hook(cafm))
            self._hooks.append(h)

    # ──────────────────────────── Forward ───────────────────────────────────

    def forward(
        self,
        images: torch.Tensor,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        """
        Args:
            images: [B, 3, H, W] float32 in [0, 1]
        Returns:
            YOLO detection output (raw tensors in train mode,
            post-processed Results in eval/predict mode).
        """
        # 1. Estimate weather condition
        self._condition_vector = self.condition_estimator(images)

        # 2. Detector forward (CAFM hooks apply FiLM at each stage)
        output = self.detector(images, *args, **kwargs)

        self._condition_vector = None
        return output

    # ──────────────────────────── TTA ───────────────────────────────────────

    def enable_tta(self) -> None:
        """
        Test-Time Adaptation (TENT-style).
        Switches all BatchNorm layers in the backbone to train mode so their
        running statistics update from the live stream — label-free.
        Only BN affine parameters (γ, β) will be updated via entropy grad.
        """
        for m in self.detector.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                m.train()
                m.requires_grad_(True)
            else:
                m.requires_grad_(False)

    def tta_step(
        self,
        images: torch.Tensor,
        lr: float = 1e-4,
    ) -> Tuple[torch.Tensor, float]:
        """
        One TTA gradient step (entropy minimisation on BN parameters).

        Args:
            images: [B, 3, H, W] float32 in [0, 1]
            lr:     learning rate for this step
        Returns:
            (adapted output, entropy value)
        """
        self.enable_tta()
        bn_params = [
            p for m in self.detector.modules()
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d))
            for p in m.parameters()
        ]
        optimizer = torch.optim.SGD(bn_params, lr=lr)
        optimizer.zero_grad()

        self._condition_vector = self.condition_estimator(images)
        output = self.detector(images)
        self._condition_vector = None

        # Entropy of predicted class probabilities
        if isinstance(output, torch.Tensor):
            probs = output.softmax(-1)
            entropy = -(probs * probs.log().clamp_min(-10)).sum(-1).mean()
            entropy.backward()
            optimizer.step()
            return output.detach(), entropy.item()

        return output, 0.0

    # ──────────────────────────── Teacher (consistency loss) ────────────────

    def build_teacher(self) -> None:
        """
        Create an EMA copy of the detector to serve as the clean-image
        teacher during Phase 2 (CAFM fine-tuning).
        """
        self._teacher = copy.deepcopy(self.detector)
        for p in self._teacher.parameters():
            p.requires_grad_(False)
        self._teacher.eval()

    @torch.no_grad()
    def teacher_features(self, clean_images: torch.Tensor) -> List[torch.Tensor]:
        """
        Get intermediate feature maps from the teacher (clean path).
        Used to compute consistency loss in training.
        """
        if self._teacher is None:
            raise RuntimeError("Call build_teacher() first.")

        feats: List[torch.Tensor] = []

        def _capture(_m, _i, out):
            if isinstance(out, torch.Tensor):
                feats.append(out.clone())

        hooks = [
            self._teacher.model[idx].register_forward_hook(_capture)
            for idx in self.backbone_stages
        ]
        try:
            self._teacher(clean_images)
        finally:
            for h in hooks:
                h.remove()

        return feats

    # ──────────────────────────── Utilities ─────────────────────────────────

    def freeze_backbone(self) -> None:
        """Freeze the YOLO backbone/neck/head; only CAFM + estimator train."""
        for p in self.detector.parameters():
            p.requires_grad_(False)

    def unfreeze_all(self) -> None:
        """Unfreeze all parameters for end-to-end fine-tuning."""
        for p in self.parameters():
            p.requires_grad_(True)

    def trainable_parameters(self) -> Dict[str, List[nn.Parameter]]:
        """Return parameter groups for use in an Optimizer."""
        return {
            "cafm":      list(self.cafm_layers.parameters()),
            "estimator": list(self.condition_estimator.parameters()),
            "backbone":  [p for p in self.detector.parameters() if p.requires_grad],
        }

    def num_parameters(self, trainable_only: bool = False) -> int:
        return sum(
            p.numel() for p in self.parameters()
            if (not trainable_only or p.requires_grad)
        )

    # ──────────────────────────── Predict (convenience) ─────────────────────

    @torch.no_grad()
    def predict_image(
        self,
        image_tensor: torch.Tensor,
        conf: float = 0.25,
        iou: float = 0.45,
    ):
        """
        Convenience wrapper for single-image inference.

        Args:
            image_tensor: [1, 3, H, W] float32 in [0, 1]
            conf:         confidence threshold
            iou:          NMS IoU threshold
        Returns:
            Ultralytics Results object
        """
        from ultralytics import YOLO as _YOLO
        try:
            from ultralytics.utils.nms import non_max_suppression
        except ImportError:
            try:
                from ultralytics.utils.ops import non_max_suppression
            except ImportError:
                from torchvision.ops import nms as _nms
                non_max_suppression = None

        self.eval()
        self._condition_vector = self.condition_estimator(image_tensor)
        raw = self.detector(image_tensor)
        self._condition_vector = None

        # Apply NMS manually if raw tensors are returned
        if isinstance(raw, torch.Tensor) and non_max_suppression is not None:
            return non_max_suppression(raw, conf_thres=conf, iou_thres=iou)
        return raw
