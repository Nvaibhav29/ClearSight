"""
Flexible BDD100K Setup from Kaggle Download
============================================
Handles the alesssaulea/bdd100k Kaggle dataset structure.
Converts labels to YOLO format and writes config yaml.

Usage:
    python scripts/setup_kaggle_bdd100k.py
"""

import json
import os
import zipfile
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOWNLOAD_DIR = ROOT / "downloads"
DATA_DIR = ROOT / "data" / "bdd100k"
CONFIG_DIR = ROOT / "config"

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
CLASS_MAP = {c: i for i, c in enumerate(BDD_CLASSES)}

def find_zip():
    zips = list(DOWNLOAD_DIR.glob("*.zip"))
    if not zips:
        raise FileNotFoundError(f"No zip found in {DOWNLOAD_DIR}")
    # Pick largest zip (the main one)
    return max(zips, key=lambda p: p.stat().st_size)

def extract_zip(zip_path):
    print(f"Extracting {zip_path.name} ({zip_path.stat().st_size/1e9:.2f} GB)...")
    extract_to = DOWNLOAD_DIR / "extracted"
    extract_to.mkdir(exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as zf:
        members = zf.namelist()
        print(f"  {len(members)} files in zip")
        # Show top-level structure
        tops = set(m.split('/')[0] for m in members)
        print(f"  Top-level folders: {tops}")
        zf.extractall(extract_to)
    return extract_to

def find_images_and_labels(extract_to):
    """Find image and label directories regardless of zip structure."""
    extract_to = Path(extract_to)
    
    # Find all image directories
    image_dirs = []
    label_files = []
    
    for p in extract_to.rglob("*"):
        if p.is_dir() and p.name in ("train", "val", "images"):
            # Check if it contains images
            imgs = list(p.glob("*.jpg")) + list(p.glob("*.png"))
            if imgs:
                image_dirs.append((p, len(imgs)))
        if p.is_file() and p.suffix == ".json" and "label" in p.name.lower():
            label_files.append(p)
    
    # Also find any directory with many images
    for p in extract_to.rglob("*.jpg"):
        parent = p.parent
        if parent not in [d for d, _ in image_dirs]:
            count = len(list(parent.glob("*.jpg")))
            if count > 10:
                image_dirs.append((parent, count))
                break

    print("\nFound image directories:")
    for d, n in image_dirs:
        print(f"  {d.relative_to(extract_to)} — {n} images")
    
    print("\nFound label files:")
    for f in label_files:
        print(f"  {f.relative_to(extract_to)}")
    
    return image_dirs, label_files

def convert_bdd_json_to_yolo(json_file, images_dir, out_labels_dir, img_w=1280, img_h=720):
    """Convert BDD100K JSON annotation file to YOLO .txt labels."""
    out_labels_dir = Path(out_labels_dir)
    out_labels_dir.mkdir(parents=True, exist_ok=True)
    
    with open(json_file) as f:
        data = json.load(f)
    
    # Handle both list format and dict format
    if isinstance(data, list):
        frames = data
    elif isinstance(data, dict) and "frames" in data:
        frames = data["frames"]
    elif isinstance(data, dict):
        frames = list(data.values())
    else:
        frames = []
    
    converted = 0
    skipped = 0
    
    for frame in frames:
        if isinstance(frame, dict):
            img_name = frame.get("name", "")
            labels = frame.get("labels", []) or []
        else:
            continue
        
        img_path = images_dir / img_name
        if not img_path.exists():
            skipped += 1
            continue
        
        lines = []
        for label in labels:
            cat = label.get("category", "")
            if cat not in CLASS_MAP:
                continue
            cls_id = CLASS_MAP[cat]
            
            box2d = label.get("box2d")
            if not box2d:
                continue
            
            x1, y1, x2, y2 = box2d["x1"], box2d["y1"], box2d["x2"], box2d["y2"]
            # Clamp
            x1, x2 = max(0, x1), min(img_w, x2)
            y1, y2 = max(0, y1), min(img_h, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            
            cx = ((x1 + x2) / 2) / img_w
            cy = ((y1 + y2) / 2) / img_h
            w  = (x2 - x1) / img_w
            h  = (y2 - y1) / img_h
            lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        
        label_file = out_labels_dir / (Path(img_name).stem + ".txt")
        with open(label_file, "w") as f:
            f.write("\n".join(lines))
        converted += 1
    
    print(f"  Converted: {converted} labels, skipped {skipped} (image not found)")
    return converted

def copy_images(src_dir, dst_dir, limit=None):
    """Copy images from src to dst."""
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    imgs = list(Path(src_dir).glob("*.jpg")) + list(Path(src_dir).glob("*.png"))
    if limit:
        imgs = imgs[:limit]
    for img in imgs:
        shutil.copy2(img, dst_dir / img.name)
    return len(imgs)

def write_yaml(train_imgs, val_imgs):
    yaml_path = CONFIG_DIR / "bdd100k_8k.yaml"
    CONFIG_DIR.mkdir(exist_ok=True)
    nc = len(BDD_CLASSES)
    names_str = "[" + ", ".join(f"'{c}'" for c in BDD_CLASSES) + "]"
    
    content = f"""# BDD100K dataset config for ClearSight
path: {ROOT.as_posix()}
train: {train_imgs.as_posix()}
val: {val_imgs.as_posix()}

nc: {nc}
names: {names_str}
"""
    yaml_path.write_text(content)
    print(f"\nConfig written: {yaml_path}")
    return yaml_path

def main():
    print("=" * 60)
    print("ClearSight BDD100K Setup (Kaggle)")
    print("=" * 60)
    
    # 1. Find and extract zip
    zip_path = find_zip()
    print(f"\nZip found: {zip_path.name}")
    extract_to = extract_zip(zip_path)
    
    # 2. Discover structure
    image_dirs, label_files = find_images_and_labels(extract_to)
    
    if not image_dirs:
        print("\nERROR: No images found. Let's see the full structure:")
        for p in sorted(extract_to.rglob("*"))[:50]:
            print(f"  {p.relative_to(extract_to)}")
        return
    
    # 3. Set up data directories
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_imgs_dir = DATA_DIR / "images" / "train"
    val_imgs_dir   = DATA_DIR / "images" / "val"
    train_lbls_dir = DATA_DIR / "labels" / "train"
    val_lbls_dir   = DATA_DIR / "labels" / "val"

    # 4. Try to match train/val image dirs
    train_src = val_src = None
    for d, n in image_dirs:
        name = d.name.lower()
        parent = d.parent.name.lower()
        if "train" in name or "train" in parent:
            train_src = d
        elif "val" in name or "val" in parent:
            val_src = d
    
    # Fallback: use largest dir for train, second for val (or split one dir)
    if not train_src and image_dirs:
        sorted_dirs = sorted(image_dirs, key=lambda x: x[1], reverse=True)
        train_src = sorted_dirs[0][0]
        val_src = sorted_dirs[1][0] if len(sorted_dirs) > 1 else sorted_dirs[0][0]
    
    print(f"\nTrain images source: {train_src}")
    print(f"Val images source:   {val_src}")
    
    # 5. Copy images
    print("\nCopying train images...")
    n_train = copy_images(train_src, train_imgs_dir)
    print(f"  Copied {n_train} train images")
    
    if val_src != train_src:
        print("Copying val images...")
        n_val = copy_images(val_src, val_imgs_dir)
    else:
        # Split train: take last 10% as val
        all_imgs = list(train_imgs_dir.glob("*.jpg"))
        split = int(len(all_imgs) * 0.9)
        val_imgs_dir.mkdir(parents=True, exist_ok=True)
        for img in all_imgs[split:]:
            shutil.move(str(img), val_imgs_dir / img.name)
        n_val = len(all_imgs) - split
    print(f"  Copied {n_val} val images")

    # 6. Convert labels
    if label_files:
        print("\nConverting BDD100K labels to YOLO format...")
        for lf in label_files:
            lf_name = lf.name.lower()
            if "train" in lf_name:
                print(f"  Train labels: {lf.name}")
                convert_bdd_json_to_yolo(lf, train_imgs_dir, train_lbls_dir)
            elif "val" in lf_name:
                print(f"  Val labels: {lf.name}")
                convert_bdd_json_to_yolo(lf, val_imgs_dir, val_lbls_dir)
            else:
                print(f"  Unknown split for {lf.name}, treating as train")
                convert_bdd_json_to_yolo(lf, train_imgs_dir, train_lbls_dir)
    else:
        print("\nWARNING: No JSON label files found.")
        print("Creating empty label files (images only mode — will need labels)")
        for img in train_imgs_dir.glob("*.jpg"):
            (train_lbls_dir / (img.stem + ".txt")).touch()
        for img in val_imgs_dir.glob("*.jpg"):
            (val_lbls_dir / (img.stem + ".txt")).touch()

    # 7. Write YAML config
    yaml_path = write_yaml(train_imgs_dir, val_imgs_dir)
    
    # 8. Summary
    n_train_final = len(list(train_imgs_dir.glob("*.jpg")))
    n_val_final   = len(list(val_imgs_dir.glob("*.jpg")))
    n_lbl_train   = len(list(train_lbls_dir.glob("*.txt"))) if train_lbls_dir.exists() else 0
    
    print("\n" + "=" * 60)
    print("SETUP COMPLETE")
    print("=" * 60)
    print(f"  Train images : {n_train_final}")
    print(f"  Val images   : {n_val_final}")
    print(f"  Train labels : {n_lbl_train}")
    print(f"  Config       : {yaml_path}")
    print("\nNext step — start training:")
    print(f'  python train.py --phase 1 --data "{yaml_path}" --epochs 15 --batch 16 --device 0')

if __name__ == "__main__":
    main()
