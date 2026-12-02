"""
Download 8K driving-scene images from Open Images V7 (no registration needed).
This is the fastest option when you don't have BDD100K access yet.

Images contain: cars, trucks, buses, motorcycles, bicycles, persons on roads.
Labels are provided in YOLO format, ready for training.

Usage:
    pip install fiftyone
    python scripts/download_open_images.py
"""

import sys
from pathlib import Path
import shutil
import json

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR  = ROOT / "data" / "open_images_8k"
CONFIG_DIR = ROOT / "config"

# Classes to download (driving-relevant)
OI_CLASSES = ["Car", "Truck", "Bus", "Person", "Motorcycle", "Bicycle", "Van", "Traffic light"]

# Map Open Images class names → YOLO indices
CLASS_TO_IDX = {c: i for i, c in enumerate(OI_CLASSES)}

def download_open_images(n_train=7000, n_val=1000):
    try:
        import fiftyone as fo
        import fiftyone.zoo as foz
    except ImportError:
        print("Installing fiftyone...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "fiftyone", "-q"])
        import fiftyone as fo
        import fiftyone.zoo as foz

    print(f"\n📥 Downloading {n_train} training images from Open Images V7...")
    print("   Classes:", OI_CLASSES)
    print("   No registration needed!\n")

    for split, n in [("train", n_train), ("validation", n_val)]:
        yolo_split = "val" if split == "validation" else "train"
        img_dir   = DATA_DIR / "images" / yolo_split
        label_dir = DATA_DIR / "labels" / yolo_split
        img_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n[{yolo_split}] Downloading {n} images...")
        dataset = foz.load_zoo_dataset(
            "open-images-v7",
            split=split,
            label_types=["detections"],
            classes=OI_CLASSES,
            max_samples=n,
            seed=42,
            dataset_name=f"clearsight_oi_{yolo_split}",
            overwrite=True,
        )

        print(f"[{yolo_split}] Converting to YOLO format...")
        converted = 0
        for sample in dataset:
            # Copy image
            src_img = Path(sample.filepath)
            dst_img = img_dir / src_img.name
            if not dst_img.exists():
                shutil.copy2(src_img, dst_img)

            # Convert labels
            lines = []
            if sample.ground_truth:
                iw, ih = sample.metadata.width, sample.metadata.height
                for det in sample.ground_truth.detections:
                    label = det.label
                    if label not in CLASS_TO_IDX:
                        continue
                    cls_idx = CLASS_TO_IDX[label]
                    # fiftyone bounding box: [x, y, w, h] in [0,1] relative
                    x, y, w, h = det.bounding_box
                    xc = x + w / 2
                    yc = y + h / 2
                    lines.append(f"{cls_idx} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

            (label_dir / (src_img.stem + ".txt")).write_text("\n".join(lines))
            converted += 1

        print(f"  ✅ {yolo_split}: {converted} images ready")

    # Write dataset YAML
    yaml_path = CONFIG_DIR / "open_images_8k.yaml"
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(f"""# Open Images V7 — 8K driving scenes (no registration required)
path: {str(DATA_DIR)}
train: images/train
val:   images/val

nc: {len(OI_CLASSES)}
names:
{chr(10).join(f"  {i}: {c}" for i, c in enumerate(OI_CLASSES))}
""")

    n_train_imgs = len(list((DATA_DIR / "images" / "train").glob("*")))
    n_val_imgs   = len(list((DATA_DIR / "images" / "val").glob("*")))

    print("\n" + "=" * 60)
    print("  ✅ Open Images 8K Dataset Ready!")
    print("=" * 60)
    print(f"  Train : {n_train_imgs:,} images")
    print(f"  Val   : {n_val_imgs:,} images")
    print(f"  Config: {yaml_path}")
    print()
    print("  Next — start training:")
    print(f'  python train.py --phase 1 --data "{yaml_path}" --epochs 15 --batch 16 --device 0')
    print("=" * 60)

if __name__ == "__main__":
    download_open_images()
