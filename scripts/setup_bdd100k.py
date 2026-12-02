"""
BDD100K 8K Dataset Setup for ClearSight
========================================
Downloads the BDD100K 10K split (7K train + 1K val = 8K total) —
real driving images across fog, rain, night and clear conditions.

Usage:
    python scripts/setup_bdd100k.py

What it does:
    1. Downloads bdd100k_images_10k.zip  (~1.8 GB)
    2. Downloads bdd100k_det_20_labels_trainval.zip  (~50 MB)
    3. Extracts everything to data/bdd100k/
    4. Converts BDD100K JSON labels → YOLO .txt format
    5. Writes config/bdd100k_8k.yaml  (ready for train.py)
"""

import json
import os
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import urllib.request
import shutil

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "bdd100k"
CONFIG_DIR = ROOT / "config"

# ── BDD100K 10K download URLs (official ETH mirror) ─────────────────────────
IMAGES_URL  = "https://dl.cv.ethz.ch/bdd100k/data/bdd100k_images_10k.zip"
LABELS_URL  = "https://dl.cv.ethz.ch/bdd100k/data/bdd100k_det_20_labels_trainval.zip"

# ── BDD100K → YOLO class mapping (driving-relevant classes only) ─────────────
BDD_CLASSES = [
    "pedestrian",    # 0
    "rider",         # 1
    "car",           # 2
    "truck",         # 3
    "bus",           # 4
    "train",         # 5
    "motorcycle",    # 6
    "bicycle",       # 7
    "traffic light", # 8
    "traffic sign",  # 9
    "other vehicle", # 10
    "trailer",       # 11
    "other person",  # 12
]
BDD_TO_IDX = {c: i for i, c in enumerate(BDD_CLASSES)}


# ── Download helper ──────────────────────────────────────────────────────────

def _reporthook(block_num, block_size, total_size):
    downloaded = block_num * block_size
    pct = min(100, downloaded * 100 // total_size) if total_size > 0 else 0
    bar = "█" * (pct // 2) + "─" * (50 - pct // 2)
    mb = downloaded / 1e6
    total_mb = total_size / 1e6
    print(f"\r  [{bar}] {pct:3d}%  {mb:.0f}/{total_mb:.0f} MB", end="", flush=True)


def download_file(url: str, dest: Path) -> bool:
    """Download with progress bar. Returns True on success."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"  [skip] {dest.name} already downloaded.")
        return True
    print(f"\n📥 Downloading {dest.name} ...")
    print(f"   Source: {url}")
    try:
        urllib.request.urlretrieve(url, dest, reporthook=_reporthook)
        print()  # newline after progress bar
        print(f"  ✅ Saved to {dest}")
        return True
    except Exception as e:
        print(f"\n  ❌ Download failed: {e}")
        return False


def extract_zip(zip_path: Path, out_dir: Path) -> bool:
    print(f"\n📦 Extracting {zip_path.name} → {out_dir} ...")
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            total = len(zf.infolist())
            for i, member in enumerate(zf.infolist(), 1):
                zf.extract(member, out_dir)
                if i % 500 == 0 or i == total:
                    print(f"\r  Extracted {i}/{total} files", end="", flush=True)
        print(f"\n  ✅ Done.")
        return True
    except Exception as e:
        print(f"\n  ❌ Extraction failed: {e}")
        return False


# ── Label conversion: BDD100K JSON → YOLO TXT ───────────────────────────────

def convert_labels(json_path: Path, out_dir: Path, split: str) -> int:
    """
    Convert one BDD100K label JSON file to YOLO format txt files.

    BDD100K format per frame:
      { "name": "img.jpg", "labels": [{"category": "car", "box2d": {x1,y1,x2,y2}}] }

    YOLO format per line:
      class_idx  x_center  y_center  width  height   (all normalised [0,1])

    Returns number of converted files.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    if not json_path.exists():
        print(f"  ⚠ Label file not found: {json_path}")
        return 0

    with open(json_path) as f:
        frames = json.load(f)

    converted = 0
    skipped   = 0

    for frame in frames:
        img_name = frame.get("name", "")
        labels   = frame.get("labels") or []

        lines = []
        for lbl in labels:
            cat  = lbl.get("category", "")
            box  = lbl.get("box2d")

            if cat not in BDD_TO_IDX or box is None:
                continue

            x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]

            # BDD100K images are 1280×720
            img_w, img_h = 1280, 720
            xc = ((x1 + x2) / 2) / img_w
            yc = ((y1 + y2) / 2) / img_h
            w  = (x2 - x1) / img_w
            h  = (y2 - y1) / img_h

            # Clamp to [0, 1]
            xc = max(0.0, min(1.0, xc))
            yc = max(0.0, min(1.0, yc))
            w  = max(0.001, min(1.0, w))
            h  = max(0.001, min(1.0, h))

            cls_idx = BDD_TO_IDX[cat]
            lines.append(f"{cls_idx} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

        stem = Path(img_name).stem
        txt_path = out_dir / f"{stem}.txt"
        txt_path.write_text("\n".join(lines))
        converted += 1

    print(f"  ✅ {split}: converted {converted} label files ({skipped} skipped)")
    return converted


# ── Write Ultralytics dataset YAML ───────────────────────────────────────────

def write_dataset_yaml(data_dir: Path, config_dir: Path) -> Path:
    yaml_path = config_dir / "bdd100k_8k.yaml"
    config_dir.mkdir(parents=True, exist_ok=True)

    # Paths relative to repo root
    train_imgs = str(data_dir / "images" / "train")
    val_imgs   = str(data_dir / "images" / "val")

    content = f"""# BDD100K 8K — ClearSight training config
# 7K train + 1K val = 8K real driving images
# Conditions: clear, fog, rain, night, snow

path: {str(data_dir)}
train: images/train
val:   images/val

nc: {len(BDD_CLASSES)}
names:
{chr(10).join(f"  {i}: {c}" for i, c in enumerate(BDD_CLASSES))}
"""
    yaml_path.write_text(content)
    print(f"\n  ✅ Dataset config written → {yaml_path}")
    return yaml_path


# ── Verify dataset structure ─────────────────────────────────────────────────

def verify_dataset(data_dir: Path) -> Tuple[int, int]:
    """Return (n_train_images, n_val_images)."""
    train_dir = data_dir / "images" / "train"
    val_dir   = data_dir / "images" / "val"
    img_exts  = {".jpg", ".jpeg", ".png"}

    n_train = sum(1 for p in train_dir.rglob("*") if p.suffix.lower() in img_exts) \
              if train_dir.exists() else 0
    n_val   = sum(1 for p in val_dir.rglob("*") if p.suffix.lower() in img_exts) \
              if val_dir.exists() else 0
    return n_train, n_val


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  ClearSight — BDD100K 8K Dataset Setup")
    print("=" * 60)
    print(f"  Target: {DATA_DIR}\n")

    downloads_dir = ROOT / "downloads"
    downloads_dir.mkdir(parents=True, exist_ok=True)

    images_zip = downloads_dir / "bdd100k_images_10k.zip"
    labels_zip = downloads_dir / "bdd100k_det_20_labels_trainval.zip"

    # ── Step 1: Download ──────────────────────────────────────────────────
    print("\n[Step 1/4] Downloading BDD100K 10K images (~1.8 GB)...")
    img_ok = download_file(IMAGES_URL, images_zip)

    print("\n[Step 2/4] Downloading BDD100K labels (~50 MB)...")
    lbl_ok = download_file(LABELS_URL, labels_zip)

    if not img_ok or not lbl_ok:
        print("\n❌ Download failed. Manual download instructions:")
        print(f"   Images : {IMAGES_URL}")
        print(f"   Labels : {LABELS_URL}")
        print(f"   Save both to: {downloads_dir}")
        print("   Then re-run this script.")
        sys.exit(1)

    # ── Step 2: Extract ───────────────────────────────────────────────────
    print("\n[Step 3/4] Extracting archives...")
    extract_dir = downloads_dir / "bdd100k_raw"

    if not extract_zip(images_zip, extract_dir):
        sys.exit(1)
    if not extract_zip(labels_zip, extract_dir):
        sys.exit(1)

    # ── Step 3: Organise images ───────────────────────────────────────────
    print("\n[Step 4a/4] Organising images...")
    for split in ["train", "val"]:
        src = extract_dir / "bdd100k" / "images" / "10k" / split
        dst = DATA_DIR / "images" / split

        if not src.exists():
            # Try alternative path structure
            src = extract_dir / "images" / "10k" / split

        if src.exists():
            dst.mkdir(parents=True, exist_ok=True)
            imgs = list(src.glob("*.jpg")) + list(src.glob("*.png"))
            print(f"  Copying {len(imgs)} {split} images...")
            for img in imgs:
                shutil.copy2(img, dst / img.name)
            print(f"  ✅ {split}: {len(imgs)} images → {dst}")
        else:
            print(f"  ⚠ Could not find {split} images at {src}")

    # ── Step 4: Convert labels ────────────────────────────────────────────
    print("\n[Step 4b/4] Converting labels to YOLO format...")
    for split in ["train", "val"]:
        # BDD100K label JSON paths (try multiple possible locations)
        possible_json = [
            extract_dir / "bdd100k" / "labels" / "det_20" / f"det_{split}.json",
            extract_dir / "labels"  / "det_20" / f"det_{split}.json",
            extract_dir / "bdd100k" / "labels" / f"bdd100k_labels_images_{split}.json",
        ]
        json_path = next((p for p in possible_json if p.exists()), None)

        if json_path:
            out_label_dir = DATA_DIR / "labels" / split
            convert_labels(json_path, out_label_dir, split)
        else:
            print(f"  ⚠ Labels not found for {split}. Tried:")
            for p in possible_json:
                print(f"    {p}")

    # ── Step 5: Write config ──────────────────────────────────────────────
    yaml_path = write_dataset_yaml(DATA_DIR, CONFIG_DIR)

    # ── Summary ───────────────────────────────────────────────────────────
    n_train, n_val = verify_dataset(DATA_DIR)
    total = n_train + n_val

    print("\n" + "=" * 60)
    print("  ✅ BDD100K 8K Dataset Ready!")
    print("=" * 60)
    print(f"  Train images : {n_train:,}")
    print(f"  Val   images : {n_val:,}")
    print(f"  Total        : {total:,}")
    print(f"  Config       : {yaml_path}")
    print()
    print("  Next step — start training:")
    print(f'  python train.py --phase 1 --data "{yaml_path}" --epochs 15 --batch 16 --device 0')
    print("=" * 60)


if __name__ == "__main__":
    main()
