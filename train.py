"""
ClearSight — Training Entry Point
===================================
Supports two phases:

  Phase 1: Fine-tune YOLOv8n on physics-degraded images (Ultralytics Trainer)
  Phase 2: Freeze backbone, train CAFM + ConditionEstimator (custom loop)

Quick start (hackathon):
  python train.py --phase 1 --data coco128.yaml --epochs 10 --batch 8
  python train.py --phase 2 --weights runs/phase1/clearsight_p1/weights/best.pt --epochs 5

Full pipeline:
  python train.py --phase 1 --data your_dataset.yaml --epochs 20
  python train.py --phase 2 --weights <p1_best.pt> --data your_dataset/images/train --epochs 10
"""

import argparse
import sys
from pathlib import Path

# ── Ensure project root is in path ──────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args():
    p = argparse.ArgumentParser(description="ClearSight Training Pipeline")
    p.add_argument("--phase",   type=int, choices=[1, 2], default=1,
                   help="Training phase: 1=baseline on degraded data, 2=CAFM fine-tune")
    p.add_argument("--data",    type=str, default="coco128.yaml",
                   help="Phase 1: YOLO dataset YAML | Phase 2: path to images/train dir")
    p.add_argument("--weights", type=str, default="yolov8n.pt",
                   help="Base weights (Phase 1: pretrained YOLO | Phase 2: Phase-1 ckpt)")
    p.add_argument("--epochs",  type=int, default=20,  help="Training epochs")
    p.add_argument("--batch",   type=int, default=16,  help="Batch size")
    p.add_argument("--imgsz",   type=int, default=640, help="Image size")
    p.add_argument("--device",  type=str, default="",  help="cuda / cpu (auto if empty)")
    p.add_argument("--out",     type=str, default="runs", help="Output directory")
    p.add_argument("--deg-p",   type=float, default=0.80, help="Degradation probability")
    p.add_argument("--workers", type=int, default=4, help="DataLoader workers")
    return p.parse_args()


# ───────────────────────────── Phase 1 ──────────────────────────────────────

def run_phase1(args):
    from src.training.trainer import Phase1Trainer

    trainer = Phase1Trainer(
        data_yaml      = args.data,
        output_dir     = str(Path(args.out) / "phase1"),
        epochs         = args.epochs,
        batch_size     = args.batch,
        img_size       = args.imgsz,
        yolo_model     = args.weights,
        device         = args.device,
        degradation_p  = args.deg_p,
    )
    best_ckpt = trainer.run()
    print(f"\n🎯 Phase 1 complete. Use this checkpoint for Phase 2:")
    print(f"   python train.py --phase 2 --weights {best_ckpt}\n")


# ───────────────────────────── Phase 2 ──────────────────────────────────────

def run_phase2(args):
    import torch
    from torch.utils.data import DataLoader

    from src.model.clearsight import ClearSight
    from src.data.dataset import ClearSightDataset
    from src.training.trainer import Phase2Trainer

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Phase 2] Device: {device}")

    # Build ClearSight from Phase 1 checkpoint
    model = ClearSight(yolo_path=args.weights)
    print(f"[Phase 2] ClearSight loaded — total params: {model.num_parameters():,}")

    # Dataset
    dataset = ClearSightDataset(
        img_dir       = args.data,
        img_size      = args.imgsz,
        degradation_p = args.deg_p,
        return_clean  = True,   # needed for consistency loss
    )
    dataloader = DataLoader(
        dataset,
        batch_size  = args.batch,
        shuffle     = True,
        num_workers = args.workers,
        collate_fn  = ClearSightDataset.collate_fn,
        pin_memory  = device == "cuda",
    )

    trainer = Phase2Trainer(
        clearsight_model = model,
        dataloader       = dataloader,
        output_dir       = str(Path(args.out) / "phase2"),
        epochs           = args.epochs,
        device           = device,
    )
    best_ckpt = trainer.run()
    print(f"\n🎯 Phase 2 complete. Use this checkpoint for inference:")
    print(f"   python detect.py --weights {args.weights} --cafm {best_ckpt}\n")


# ───────────────────────────── Main ─────────────────────────────────────────

def main():
    args = parse_args()
    print("=" * 60)
    print(f"  ClearSight — Phase {args.phase} Training")
    print("=" * 60)

    if args.phase == 1:
        run_phase1(args)
    else:
        run_phase2(args)


if __name__ == "__main__":
    main()
