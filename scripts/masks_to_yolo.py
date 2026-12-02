"""
Convert BDD100K segmentation masks → YOLO detection bounding boxes
===================================================================
Uses the _train_id.png masks already downloaded from alesssaulea/bdd100k.

BDD100K train_id mapping (relevant classes):
  0  = road
  1  = sidewalk  
  2  = building
  3  = wall
  4  = fence
  5  = pole
  6  = traffic light  → class 8
  7  = traffic sign   → class 9
  11 = sky
  13 = person        → class 0 (pedestrian)
  14 = rider         → class 1
  17 = car           → class 2
  18 = truck         → class 3
  19 = bus           → class 4
  20 = train         → class 5
  21 = motorcycle    → class 6
  22 = bicycle       → class 7
"""

import numpy as np
from pathlib import Path
import shutil

try:
    from PIL import Image
except ImportError:
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "pillow", "-q"])
    from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
EXTRACTED = ROOT / "downloads" / "extracted"
DATA_DIR  = ROOT / "data" / "bdd100k"
CONFIG_DIR = ROOT / "config"

# BDD100K train_id → ClearSight class index
# ClearSight classes: pedestrian(0), rider(1), car(2), truck(3), bus(4),
#                     train(5), motorcycle(6), bicycle(7), traffic light(8),
#                     traffic sign(9), other vehicle(10), trailer(11), other person(12)
TRAIN_ID_TO_CLASS = {
    6:  8,  # traffic light
    7:  9,  # traffic sign
    13: 0,  # person → pedestrian
    14: 1,  # rider
    17: 2,  # car
    18: 3,  # truck
    19: 4,  # bus
    20: 5,  # train
    21: 6,  # motorcycle
    22: 7,  # bicycle
}

CLEARSIGHT_CLASSES = [
    "pedestrian", "rider", "car", "truck", "bus", "train",
    "motorcycle", "bicycle", "traffic light", "traffic sign",
    "other vehicle", "trailer", "other person"
]

def mask_to_yolo_boxes(mask_path, img_w=1280, img_h=720):
    """Extract bounding boxes from a segmentation mask PNG."""
    mask = np.array(Image.open(mask_path))
    h, w = mask.shape[:2]
    
    lines = []
    for train_id, cls_id in TRAIN_ID_TO_CLASS.items():
        region = (mask == train_id)
        if not region.any():
            continue
        
        # Find connected components via bounding box of full class (simple approach)
        # For multi-instance: find row/col extents per connected blob
        rows = np.where(region.any(axis=1))[0]
        cols = np.where(region.any(axis=0))[0]
        
        if len(rows) == 0 or len(cols) == 0:
            continue
        
        # Simple: one box per class region chunk — split vertically if large gap
        # Find row gaps > 30px to separate instances
        row_gaps = np.where(np.diff(rows) > 30)[0]
        col_gaps = np.where(np.diff(cols) > 30)[0]
        
        # Split rows into segments
        row_segs = []
        prev = 0
        for g in row_gaps:
            row_segs.append(rows[prev:g+1])
            prev = g+1
        row_segs.append(rows[prev:])
        
        for rseg in row_segs:
            if len(rseg) == 0:
                continue
            r1, r2 = rseg[0], rseg[-1]
            sub = region[r1:r2+1, :]
            c_cols = np.where(sub.any(axis=0))[0]
            if len(c_cols) == 0:
                continue
            
            # Split cols
            col_gaps2 = np.where(np.diff(c_cols) > 30)[0]
            col_segs = []
            prev2 = 0
            for g in col_gaps2:
                col_segs.append(c_cols[prev2:g+1])
                prev2 = g+1
            col_segs.append(c_cols[prev2:])
            
            for cseg in col_segs:
                if len(cseg) == 0:
                    continue
                c1, c2 = cseg[0], cseg[-1]
                
                bw = c2 - c1
                bh = r2 - r1
                # Skip tiny boxes
                if bw < 5 or bh < 5:
                    continue
                
                cx = (c1 + c2) / 2 / w
                cy = (r1 + r2) / 2 / h
                nw = bw / w
                nh = bh / h
                lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
    
    return lines

def process_split(split="train"):
    mask_dir  = EXTRACTED / "labels" / split
    image_src = EXTRACTED / "images" / split
    image_dst = DATA_DIR / "images" / split
    label_dst = DATA_DIR / "labels" / split
    
    image_dst.mkdir(parents=True, exist_ok=True)
    label_dst.mkdir(parents=True, exist_ok=True)
    
    masks = sorted(mask_dir.glob("*_train_id.png"))
    print(f"\n[{split}] Processing {len(masks)} masks...")
    
    converted = 0
    empty = 0
    
    for i, mask_path in enumerate(masks):
        # Corresponding image name: strip _train_id suffix
        stem = mask_path.stem.replace("_train_id", "")
        img_src = image_src / (stem + ".jpg")
        
        if not img_src.exists():
            continue
        
        # Copy image
        shutil.copy2(img_src, image_dst / img_src.name)
        
        # Convert mask → YOLO boxes
        try:
            lines = mask_to_yolo_boxes(mask_path)
        except Exception as e:
            lines = []
        
        label_path = label_dst / (stem + ".txt")
        label_path.write_text("\n".join(lines))
        
        if lines:
            converted += 1
        else:
            empty += 1
        
        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(masks)} done...")
    
    print(f"  Done: {converted} with boxes, {empty} empty labels")
    return converted

def write_yaml():
    nc = len(CLEARSIGHT_CLASSES)
    names_str = "[" + ", ".join(f"'{c}'" for c in CLEARSIGHT_CLASSES) + "]"
    yaml_content = f"""# BDD100K 8K — ClearSight training config
path: {ROOT.as_posix()}
train: {(DATA_DIR / 'images' / 'train').as_posix()}
val:   {(DATA_DIR / 'images' / 'val').as_posix()}

nc: {nc}
names: {names_str}
"""
    yaml_path = CONFIG_DIR / "bdd100k_8k.yaml"
    CONFIG_DIR.mkdir(exist_ok=True)
    yaml_path.write_text(yaml_content)
    return yaml_path

def main():
    print("=" * 60)
    print("BDD100K Mask → YOLO Box Converter")
    print("=" * 60)
    
    n_train = process_split("train")
    n_val   = process_split("val")
    
    yaml = write_yaml()
    
    n_train_imgs = len(list((DATA_DIR / "images" / "train").glob("*.jpg")))
    n_val_imgs   = len(list((DATA_DIR / "images" / "val").glob("*.jpg")))
    n_train_lbls = len(list((DATA_DIR / "labels" / "train").glob("*.txt")))
    
    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)
    print(f"  Train: {n_train_imgs} images, {n_train_lbls} labels ({n_train} with boxes)")
    print(f"  Val  : {n_val_imgs} images")
    print(f"  YAML : {yaml}")
    print(f"\nStart training:")
    print(f'  python train.py --phase 1 --data "{yaml}" --epochs 15 --batch 16 --device 0')

if __name__ == "__main__":
    main()
