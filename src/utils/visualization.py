"""
Visualization utilities for ClearSight demos and result inspection.

draw_detections   — overlay bounding boxes + labels on a numpy image
side_by_side_comparison — 2-column plot: baseline vs ClearSight
condition_bar     — horizontal bar chart of condition severity vector z
make_demo_grid    — full 5-condition demo grid saved to disk
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


# ─────────────────────────── Colour palette ─────────────────────────────────

CONDITION_COLOURS: Dict[str, Tuple[int, int, int]] = {
    "fog":       (200, 200, 255),
    "rain":      (100, 149, 237),
    "low_light": (255, 165,   0),
    "glare":     (255, 255,  50),
    "mixed":     (200, 100, 200),
    "clean":     (100, 220, 100),
}

# Class colour map (cycling palette for COCO 80 classes)
_PALETTE = [
    (255,  56,  56), (255, 157,  51), (255, 255,  51),
    ( 56, 255,  56), ( 51, 255, 255), ( 56,  56, 255),
    (255,  51, 255), (255, 128,   0), (  0, 255, 128),
    (128,   0, 255),
]

def _cls_colour(cls_id: int) -> Tuple[int, int, int]:
    return _PALETTE[int(cls_id) % len(_PALETTE)]


# ───────────────────────── draw_detections ───────────────────────────────────

def draw_detections(
    image: np.ndarray,
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    class_names: Optional[List[str]] = None,
    conf_threshold: float = 0.25,
    thickness: int = 2,
    font_scale: float = 0.55,
) -> np.ndarray:
    """
    Draw bounding boxes on a copy of `image`.

    Args:
        image:        uint8 [H, W, 3] RGB or BGR
        boxes:        [N, 4]  x1 y1 x2 y2  (pixel coords, absolute)
        scores:       [N]     confidence scores
        class_ids:    [N]     integer class indices
        class_names:  optional list mapping class_id → name
        conf_threshold: boxes below this are skipped
        thickness:    line thickness (px)
        font_scale:   label font scale
    Returns:
        annotated image (copy) uint8 [H, W, 3]
    """
    out = image.copy()
    h, w = out.shape[:2]

    for i in range(len(boxes)):
        score = float(scores[i])
        if score < conf_threshold:
            continue
        cls_id = int(class_ids[i])
        x1, y1, x2, y2 = map(int, boxes[i])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        colour = _cls_colour(cls_id)
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, thickness)

        label = f"{class_names[cls_id] if class_names else cls_id}: {score:.2f}"
        (lw, lh), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
        )
        ty = max(y1 - 4, lh + 4)
        cv2.rectangle(out, (x1, ty - lh - 4), (x1 + lw + 2, ty + baseline), colour, -1)
        cv2.putText(
            out, label, (x1 + 1, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 1, cv2.LINE_AA
        )
    return out


# ─────────────────────── side_by_side_comparison ────────────────────────────

def side_by_side_comparison(
    clean_image: np.ndarray,
    degraded_image: np.ndarray,
    baseline_det: np.ndarray,
    clearsight_det: np.ndarray,
    condition_name: str,
    severity: float,
    baseline_count: int,
    clearsight_count: int,
    save_path: Optional[str | Path] = None,
    show: bool = True,
) -> np.ndarray:
    """
    4-panel figure: clean | degraded | baseline detections | ClearSight detections.

    Returns the figure as a uint8 RGB array.
    """
    fig, axes = plt.subplots(1, 4, figsize=(22, 6))
    fig.patch.set_facecolor("#1a1a2e")

    titles = [
        "Clean (reference)",
        f"Degraded: {condition_name}\n(severity={severity:.2f})",
        f"Baseline YOLOv8n\n({baseline_count} detections)",
        f"ClearSight\n({clearsight_count} detections ✓)",
    ]
    imgs = [clean_image, degraded_image, baseline_det, clearsight_det]
    border_colours = ["#00ff88", "#ff4444", "#ff8800", "#00aaff"]

    for ax, img, title, bc in zip(axes, imgs, titles, border_colours):
        ax.imshow(img)
        ax.set_title(title, color="white", fontsize=11, pad=6, fontweight="bold")
        ax.axis("off")
        for spine in ax.spines.values():
            spine.set_edgecolor(bc)
            spine.set_linewidth(3)
            spine.set_visible(True)

    cond_col = CONDITION_COLOURS.get(condition_name, (200, 200, 200))
    hex_col = "#{:02x}{:02x}{:02x}".format(*cond_col)
    fig.suptitle(
        f"ClearSight Demo — {condition_name.upper()} condition",
        color=hex_col, fontsize=15, fontweight="bold", y=1.01,
    )
    plt.tight_layout()

    # Render to numpy
    fig.canvas.draw()
    fig.canvas.draw()
    try:
        buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    except AttributeError:
        import matplotlib
        matplotlib.use('Agg')
        buf_raw = fig.canvas.buffer_rgba()
        buf_rgba = np.frombuffer(buf_raw, dtype=np.uint8).reshape(fig.canvas.get_width_height()[::-1] + (4,))
        buf = buf_rgba[:, :, :3].flatten()
    buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (3,))

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(save_path), dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        print(f"  💾 Saved → {save_path}")

    if show:
        plt.show()
    plt.close(fig)
    return buf


# ─────────────────────────── condition_bar ───────────────────────────────────

def condition_bar(
    z: np.ndarray,
    condition_names: Optional[List[str]] = None,
    title: str = "Estimated Condition Severity",
    save_path: Optional[str | Path] = None,
    show: bool = True,
) -> None:
    """
    Horizontal bar chart of condition severity vector z [4].
    """
    names = condition_names or ["Fog", "Rain", "Low Light", "Glare"]
    colours = ["#aaaaff", "#6495ed", "#ffa500", "#ffff33"]

    fig, ax = plt.subplots(figsize=(7, 2.5))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#1a1a2e")

    bars = ax.barh(names, z[:len(names)], color=colours, edgecolor="white", height=0.5)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Severity", color="white")
    ax.set_title(title, color="white", fontweight="bold")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444466")

    for bar, val in zip(bars, z):
        ax.text(val + 0.02, bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}", va="center", color="white", fontsize=10)

    plt.tight_layout()
    if save_path:
        plt.savefig(str(save_path), dpi=120, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
    if show:
        plt.show()
    plt.close(fig)


# ─────────────────────────── make_demo_grid ──────────────────────────────────

def make_demo_grid(
    image: np.ndarray,
    results_per_condition: Dict[str, Dict],
    save_dir: str | Path = "results/demo",
    show: bool = False,
) -> None:
    """
    Generate one comparison figure per condition and a combined grid.

    Args:
        image:                   clean uint8 [H, W, 3] RGB image
        results_per_condition:   dict keyed by condition name, each value is:
            {
                'degraded':         uint8 [H, W, 3],
                'baseline_det':     uint8 [H, W, 3],
                'clearsight_det':   uint8 [H, W, 3],
                'severity':         float,
                'baseline_count':   int,
                'clearsight_count': int,
            }
        save_dir:  output directory
        show:      display each figure interactively
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    for cond, res in results_per_condition.items():
        side_by_side_comparison(
            clean_image     = image,
            degraded_image  = res["degraded"],
            baseline_det    = res["baseline_det"],
            clearsight_det  = res["clearsight_det"],
            condition_name  = cond,
            severity        = res["severity"],
            baseline_count  = res["baseline_count"],
            clearsight_count= res["clearsight_count"],
            save_path       = save_dir / f"{cond}.png",
            show            = show,
        )

    print(f"\n✅ Demo grid saved to {save_dir}/")
    _print_summary(results_per_condition)


def _print_summary(results: Dict[str, Dict]) -> None:
    print("\n" + "=" * 60)
    print(f"{'Condition':<14} {'Severity':>8} {'Baseline':>10} {'ClearSight':>12}")
    print("-" * 60)
    for cond, res in results.items():
        print(
            f"{cond:<14} {res['severity']:>8.2f} "
            f"{res['baseline_count']:>10} {res['clearsight_count']:>12}"
        )
    print("=" * 60)
