"""
ClearSight — Inference / Detection Script
==========================================
Run ClearSight on images, video files, or a webcam stream.

Examples:
  # Single image
  python detect.py --source image.jpg --weights yolov8n.pt

  # With CAFM checkpoint
  python detect.py --source image.jpg --weights runs/phase1/.../best.pt \
                   --cafm runs/phase2/best_cafm.pt

  # Folder of images
  python detect.py --source data/acdc/val --weights yolov8n.pt --save

  # Webcam (index 0) with TTA
  python detect.py --source 0 --weights yolov8n.pt --tta

  # Baseline comparison (run plain YOLOv8 without CAFM for A/B)
  python detect.py --source image.jpg --weights yolov8n.pt --baseline-only
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


SUPPORTED_IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SUPPORTED_VID_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def parse_args():
    p = argparse.ArgumentParser(description="ClearSight Inference")
    p.add_argument("--source",   type=str, required=True,
                   help="Image path, folder, video file, or webcam index (0,1,...)")
    p.add_argument("--weights",  type=str, default="yolov8n.pt",
                   help="YOLOv8 weights (Phase 1 fine-tuned preferred)")
    p.add_argument("--cafm",     type=str, default=None,
                   help="Path to Phase 2 CAFM checkpoint (.pt)")
    p.add_argument("--conf",     type=float, default=0.25, help="Confidence threshold")
    p.add_argument("--iou",      type=float, default=0.45, help="NMS IoU threshold")
    p.add_argument("--imgsz",    type=int,   default=640,  help="Inference image size")
    p.add_argument("--device",   type=str,   default="",   help="cuda / cpu")
    p.add_argument("--save",     action="store_true",      help="Save annotated results")
    p.add_argument("--out-dir",  type=str,   default="results/detect")
    p.add_argument("--tta",      action="store_true",      help="Enable test-time adaptation")
    p.add_argument("--baseline-only", action="store_true",
                   help="Run plain YOLOv8 (no CAFM) for comparison")
    p.add_argument("--show",     action="store_true",      help="Display results live")
    return p.parse_args()


def load_model(args, device: str):
    """Load ClearSight (or baseline YOLO for comparison)."""
    if args.baseline_only:
        from ultralytics import YOLO
        model = YOLO(args.weights)
        print(f"[detect] Baseline YOLOv8 loaded from {args.weights}")
        return model, "baseline"

    from src.model.clearsight import ClearSight
    model = ClearSight(yolo_path=args.weights).to(device)

    if args.cafm:
        ckpt = torch.load(args.cafm, map_location=device)
        model.cafm_layers.load_state_dict(ckpt["cafm_state"])
        model.condition_estimator.load_state_dict(ckpt["estimator_state"])
        print(f"[detect] CAFM loaded from {args.cafm}")
    else:
        print("[detect] No CAFM checkpoint — using YOLO backbone + architecture only.")

    model.eval()
    if args.tta:
        model.enable_tta()
        print("[detect] TTA enabled — BN statistics adapting online.")

    return model, "clearsight"


def preprocess(image_bgr: np.ndarray, imgsz: int, device: str) -> torch.Tensor:
    """BGR uint8 → float32 tensor [1, 3, H, W] on device."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (imgsz, imgsz))
    t = torch.from_numpy(resized).float().permute(2, 0, 1).unsqueeze(0) / 255.0
    return t.to(device)


def postprocess_ultralytics(result, orig_hw, conf_thr):
    """Extract boxes/scores/classes from an Ultralytics Results object."""
    boxes, scores, cls_ids = [], [], []
    if result.boxes is not None and len(result.boxes):
        for box in result.boxes:
            sc = float(box.conf)
            if sc < conf_thr:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            # Scale back to original image size
            oh, ow = orig_hw
            sx, sy = ow / 640, oh / 640
            boxes.append([x1 * sx, y1 * sy, x2 * sx, y2 * sy])
            scores.append(sc)
            cls_ids.append(int(box.cls))
    return np.array(boxes), np.array(scores), np.array(cls_ids)


def infer_one(model, model_type: str, img_bgr: np.ndarray, args, device: str):
    """Run inference on a single BGR image. Returns annotated BGR image."""
    orig_hw = img_bgr.shape[:2]

    if model_type == "baseline":
        t0 = time.perf_counter()
        results = model.predict(img_bgr, conf=args.conf, iou=args.iou,
                                imgsz=args.imgsz, verbose=False)
        dt = time.perf_counter() - t0
        annotated = results[0].plot()
        n_det = len(results[0].boxes) if results[0].boxes else 0
        return annotated, n_det, dt

    # ClearSight
    tensor = preprocess(img_bgr, args.imgsz, device)
    t0 = time.perf_counter()
    with torch.no_grad():
        preds = model.predict_image(tensor, conf=args.conf, iou=args.iou)
    dt = time.perf_counter() - t0

    # Annotate manually
    from src.utils.visualization import draw_detections
    annotated_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    n_det = 0

    if isinstance(preds, list) and len(preds) > 0:
        pred = preds[0]  # [N, 6]: x1 y1 x2 y2 conf cls
        if pred is not None and len(pred):
            pred_np = pred.cpu().numpy()
            oh, ow = orig_hw
            scale = max(oh, ow) / args.imgsz
            pred_np[:, :4] *= scale
            annotated_rgb = draw_detections(
                annotated_rgb,
                boxes=pred_np[:, :4],
                scores=pred_np[:, 4],
                class_ids=pred_np[:, 5],
                conf_threshold=args.conf,
            )
            n_det = int((pred_np[:, 4] >= args.conf).sum())

    annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
    return annotated_bgr, n_det, dt


def run_on_image(source: Path, model, model_type, args, device, out_dir: Path):
    img = cv2.imread(str(source))
    if img is None:
        print(f"[detect] ⚠ Could not read {source}")
        return
    annotated, n_det, dt = infer_one(model, model_type, img, args, device)
    fps = 1 / dt if dt > 0 else 999
    print(f"  {source.name}: {n_det} detections | {dt*1000:.1f} ms ({fps:.1f} FPS)")

    if args.show:
        cv2.imshow("ClearSight", annotated)
        cv2.waitKey(0)
    if args.save:
        save_path = out_dir / source.name
        cv2.imwrite(str(save_path), annotated)
        print(f"  Saved → {save_path}")


def run_on_video(source, model, model_type, args, device, out_dir: Path):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[detect] ⚠ Could not open {source}")
        return
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if args.save:
        name = Path(source).stem if isinstance(source, str) else "webcam"
        out_path = out_dir / f"{name}_clearsight.mp4"
        writer = cv2.VideoWriter(
            str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h)
        )
        print(f"[detect] Saving video → {out_path}")

    frame_i = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        annotated, n_det, dt = infer_one(model, model_type, frame, args, device)
        fps = 1 / dt if dt > 0 else 999
        cv2.putText(annotated, f"{fps:.1f} FPS | {n_det} det",
                    (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 80), 2)
        if args.show:
            cv2.imshow("ClearSight", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if writer:
            writer.write(annotated)
        frame_i += 1

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"[detect] Processed {frame_i} frames.")


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, model_type = load_model(args, device)

    source = args.source
    # Webcam
    if source.isdigit():
        run_on_video(int(source), model, model_type, args, device, out_dir)
        return

    sp = Path(source)
    if sp.is_dir():
        imgs = [p for p in sorted(sp.rglob("*")) if p.suffix.lower() in SUPPORTED_IMG_EXT]
        print(f"[detect] Found {len(imgs)} images in {sp}")
        for img_path in imgs:
            run_on_image(img_path, model, model_type, args, device, out_dir)
    elif sp.suffix.lower() in SUPPORTED_VID_EXT:
        run_on_video(str(sp), model, model_type, args, device, out_dir)
    elif sp.suffix.lower() in SUPPORTED_IMG_EXT:
        run_on_image(sp, model, model_type, args, device, out_dir)
    else:
        print(f"[detect] ⚠ Unsupported source: {source}")


if __name__ == "__main__":
    main()
