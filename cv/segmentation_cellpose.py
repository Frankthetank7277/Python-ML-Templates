"""
segmentation_cellpose.py
========================
Template: Segmentation Pipeline (Cellpose-ready)

Covers:
  - Cellpose model setup (pretrained + custom)
  - Single image and batch inference
  - Mask post-processing (filter by area, extract per-cell crops)
  - Overlay visualization
  - Export masks + metrics to disk

Install:
    pip install cellpose opencv-python-headless numpy matplotlib
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Optional, Tuple


# ─── Cellpose Import (graceful) ───────────────────────────────────────────────

try:
    from cellpose import models, io, plot
    CELLPOSE_AVAILABLE = True
except ImportError:
    CELLPOSE_AVAILABLE = False
    print("[WARN] cellpose not installed. Run: pip install cellpose")


# ─── Config ────────────────────────────────────────────────────────────────────

DEFAULT_MODEL    = 'cyto3'    # 'cyto3' | 'nuclei' | 'tissuenet' | path to custom model
DIAMETER         = None       # None = auto-estimate; set int for known cell diameter (px)
CHANNELS         = [0, 0]     # [cyto_ch, nucleus_ch]  0=grayscale, 1=R, 2=G, 3=B
FLOW_THRESHOLD   = 0.4        # lower = more cells detected (more false positives)
CELLPROB_THRESHOLD = 0.0      # raise to filter uncertain detections
USE_GPU          = True       # falls back to CPU automatically if no GPU


# ─── Model Init ───────────────────────────────────────────────────────────────

def build_model(model_type: str = DEFAULT_MODEL, custom_path: str = None):
    """
    Initialize a Cellpose model.

    Args:
        model_type:   Pretrained model name ('cyto3', 'nuclei', 'tissuenet', etc.)
        custom_path:  Path to a custom-trained Cellpose model (overrides model_type).

    Returns:
        cellpose.models.CellposeModel
    """
    if not CELLPOSE_AVAILABLE:
        raise ImportError("cellpose is not installed.")

    if custom_path:
        model = models.CellposeModel(pretrained_model=custom_path, gpu=USE_GPU)
    else:
        model = models.CellposeModel(model_type=model_type, gpu=USE_GPU)

    print(f"Model: {custom_path or model_type}  |  GPU: {model.gpu}")
    return model


# ─── Single Image Inference ───────────────────────────────────────────────────

def segment_image(
    img: np.ndarray,
    model,
    diameter: Optional[float] = DIAMETER,
    channels: List[int] = CHANNELS,
    flow_threshold: float = FLOW_THRESHOLD,
    cellprob_threshold: float = CELLPROB_THRESHOLD,
) -> Tuple[np.ndarray, list, np.ndarray]:
    """
    Run Cellpose on a single image.

    Args:
        img:                 Input image (H, W) or (H, W, C) uint8 / float32.
        model:               CellposeModel instance.
        diameter:            Expected cell diameter in pixels (None = auto).
        channels:            [cytoplasm_ch, nucleus_ch].
        flow_threshold:      Cellpose flow error threshold.
        cellprob_threshold:  Cell probability threshold.

    Returns:
        masks (H, W) int32  — unique integer label per cell (0 = background)
        flows (list)        — raw Cellpose flow outputs
        styles (np.ndarray) — style vector per image
    """
    masks, flows, styles = model.eval(
        img,
        diameter=diameter,
        channels=channels,
        flow_threshold=flow_threshold,
        cellprob_threshold=cellprob_threshold,
    )
    print(f"Detected cells: {masks.max()}")
    return masks, flows, styles


# ─── Batch Inference ──────────────────────────────────────────────────────────

def segment_batch(
    images: List[np.ndarray],
    model,
    **kwargs,
) -> List[np.ndarray]:
    """
    Run Cellpose on a list of images (batched for efficiency).

    Returns:
        List of mask arrays.
    """
    masks_list, _, _ = model.eval(images, **kwargs)
    return masks_list


# ─── Mask Post-processing ─────────────────────────────────────────────────────

def filter_masks_by_area(
    masks: np.ndarray,
    min_area: int = 100,
    max_area: int = 50_000,
) -> np.ndarray:
    """
    Remove cells outside [min_area, max_area] pixel range.
    Returns a new mask with filtered cells re-labeled sequentially.
    """
    filtered = np.zeros_like(masks)
    new_label = 1
    for cell_id in range(1, masks.max() + 1):
        area = (masks == cell_id).sum()
        if min_area <= area <= max_area:
            filtered[masks == cell_id] = new_label
            new_label += 1
    print(f"Cells after area filter: {new_label - 1}")
    return filtered


def extract_cell_crops(
    img: np.ndarray,
    masks: np.ndarray,
    pad: int = 8,
) -> List[dict]:
    """
    Extract bounding-box crops around each segmented cell.

    Returns:
        List of dicts with keys: 'cell_id', 'crop', 'mask_crop', 'bbox'
    """
    crops = []
    for cell_id in range(1, masks.max() + 1):
        ys, xs = np.where(masks == cell_id)
        y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, img.shape[0])
        x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, img.shape[1])
        crops.append({
            'cell_id':   cell_id,
            'crop':      img[y0:y1, x0:x1],
            'mask_crop': masks[y0:y1, x0:x1],
            'bbox':      (y0, x0, y1, x1),
        })
    return crops


def compute_cell_metrics(masks: np.ndarray) -> List[dict]:
    """
    Compute basic morphological metrics per cell.

    Returns:
        List of dicts: cell_id, area, centroid_y, centroid_x, perimeter
    """
    metrics = []
    for cell_id in range(1, masks.max() + 1):
        binary = (masks == cell_id).astype(np.uint8)
        area   = binary.sum()
        ys, xs = np.where(binary)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        perimeter = cv2.arcLength(contours[0], True) if contours else 0.0
        metrics.append({
            'cell_id':    cell_id,
            'area':       int(area),
            'centroid_y': float(ys.mean()),
            'centroid_x': float(xs.mean()),
            'perimeter':  float(perimeter),
        })
    return metrics


# ─── Visualization ────────────────────────────────────────────────────────────

def overlay_masks(img: np.ndarray, masks: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """
    Blend random-colored cell masks over the original image.

    Returns:
        RGB overlay uint8
    """
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    overlay = img.copy().astype(np.float32)

    n_cells = masks.max()
    colors  = np.random.randint(50, 255, (n_cells + 1, 3), dtype=np.uint8)
    colors[0] = 0  # background = black

    color_mask = colors[masks]
    overlay    = ((1 - alpha) * overlay + alpha * color_mask).clip(0, 255).astype(np.uint8)
    return overlay


def plot_segmentation(img: np.ndarray, masks: np.ndarray, save_path: str = None):
    """Plot original + overlay side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(img, cmap='gray' if img.ndim == 2 else None)
    axes[0].set_title('Input'); axes[0].axis('off')

    axes[1].imshow(overlay_masks(img, masks))
    axes[1].set_title(f'Segmented ({masks.max()} cells)'); axes[1].axis('off')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved → {save_path}")
    plt.show()


# ─── I/O ──────────────────────────────────────────────────────────────────────

def save_masks(masks: np.ndarray, path: str):
    """Save mask array as uint16 TIFF (supports >255 cells)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), masks.astype(np.uint16))
    print(f"Masks saved → {path}")


def load_masks(path: str) -> np.ndarray:
    """Load uint16 mask TIFF."""
    masks = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return masks.astype(np.int32)


# ─── Full Pipeline ────────────────────────────────────────────────────────────

def run_pipeline(
    img_path: str,
    out_dir: str = 'cellpose_output',
    model_type: str = DEFAULT_MODEL,
    min_area: int = 100,
):
    """
    End-to-end pipeline:
      load → segment → filter → metrics → visualize → save
    """
    import cv2 as _cv2

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    img = _cv2.imread(str(img_path), _cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(img_path)
    if img.ndim == 3:
        img = _cv2.cvtColor(img, _cv2.COLOR_BGR2RGB)

    model  = build_model(model_type)
    masks, _, _ = segment_image(img, model)
    masks  = filter_masks_by_area(masks, min_area=min_area)
    metrics = compute_cell_metrics(masks)

    stem = Path(img_path).stem
    save_masks(masks, str(out / f'{stem}_masks.tif'))
    plot_segmentation(img, masks, save_path=str(out / f'{stem}_overlay.png'))

    import csv
    with open(out / f'{stem}_metrics.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['cell_id','area','centroid_y','centroid_x','perimeter'])
        w.writeheader(); w.writerows(metrics)

    print(f"\nPipeline complete. Results in: {out}")
    return masks, metrics


# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print("Usage: python segmentation_cellpose.py <image_path> [output_dir]")
        print("       (requires cellpose to be installed)")
    else:
        img_path = sys.argv[1]
        out_dir  = sys.argv[2] if len(sys.argv) > 2 else 'cellpose_output'
        run_pipeline(img_path, out_dir)
