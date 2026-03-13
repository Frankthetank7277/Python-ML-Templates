"""
image_io_preprocessing.py
==========================
Template: Image I/O + Preprocessing (OpenCV)

Covers:
  - Load / save / display (headless-safe)
  - Channel conversion (BGR ↔ RGB, grayscale)
  - Resizing, padding, cropping
  - Normalization + standardization
  - Histogram equalization / CLAHE
  - Denoising (Gaussian, median, bilateral, NLM)
  - Batch processing a directory
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional


# ─── Load / Save / Show ───────────────────────────────────────────────────────

def load_image(path: str, color_mode: str = 'rgb') -> np.ndarray:
    """
    Load an image from disk.

    Args:
        path:       File path.
        color_mode: 'rgb' | 'bgr' | 'gray'

    Returns:
        np.ndarray (H, W, C) uint8
    """
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    if color_mode == 'rgb':
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif color_mode == 'gray':
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def save_image(path: str, img: np.ndarray, color_mode: str = 'rgb'):
    """Save image to disk. Converts RGB→BGR automatically if needed."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if color_mode == 'rgb' and img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), img)


def show_image(img: np.ndarray, title: str = 'Image', wait: int = 0):
    """Display image (only works in GUI environments)."""
    display = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if img.ndim == 3 else img
    cv2.imshow(title, display)
    cv2.waitKey(wait)
    cv2.destroyAllWindows()


# ─── Resize / Crop / Pad ──────────────────────────────────────────────────────

def resize(img: np.ndarray, size: Tuple[int, int],
           interpolation=cv2.INTER_LINEAR) -> np.ndarray:
    """Resize to (width, height)."""
    return cv2.resize(img, size, interpolation=interpolation)


def resize_keep_aspect(img: np.ndarray, max_dim: int) -> np.ndarray:
    """Resize so that the longer side == max_dim (aspect-ratio preserved)."""
    h, w = img.shape[:2]
    scale = max_dim / max(h, w)
    return cv2.resize(img, (int(w * scale), int(h * scale)))


def pad_to_square(img: np.ndarray, fill: int = 0) -> np.ndarray:
    """Pad image to square with constant fill value."""
    h, w = img.shape[:2]
    diff = abs(h - w)
    p1, p2 = diff // 2, diff - diff // 2
    if h < w:
        img = cv2.copyMakeBorder(img, p1, p2, 0, 0, cv2.BORDER_CONSTANT, value=fill)
    else:
        img = cv2.copyMakeBorder(img, 0, 0, p1, p2, cv2.BORDER_CONSTANT, value=fill)
    return img


def center_crop(img: np.ndarray, crop_h: int, crop_w: int) -> np.ndarray:
    """Crop a (crop_h × crop_w) patch from the image center."""
    h, w = img.shape[:2]
    y = (h - crop_h) // 2
    x = (w - crop_w) // 2
    return img[y:y+crop_h, x:x+crop_w]


# ─── Normalization ────────────────────────────────────────────────────────────

def normalize_minmax(img: np.ndarray) -> np.ndarray:
    """Scale pixel values to [0, 1] float32."""
    img = img.astype(np.float32)
    mn, mx = img.min(), img.max()
    return (img - mn) / (mx - mn + 1e-8)


def normalize_imagenet(img: np.ndarray) -> np.ndarray:
    """
    ImageNet standardization (expects float32 in [0,1]).
    Returns float32 with zero mean / unit std per channel.
    """
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return (img - mean) / std


def standardize(img: np.ndarray) -> np.ndarray:
    """Zero-mean / unit-variance per image."""
    img = img.astype(np.float32)
    return (img - img.mean()) / (img.std() + 1e-8)


# ─── Contrast Enhancement ─────────────────────────────────────────────────────

def equalize_histogram(img: np.ndarray) -> np.ndarray:
    """Global histogram equalization (grayscale or per-channel RGB)."""
    if img.ndim == 2:
        return cv2.equalizeHist(img)
    channels = [cv2.equalizeHist(img[:, :, c]) for c in range(img.shape[2])]
    return np.stack(channels, axis=-1)


def clahe(img: np.ndarray, clip_limit: float = 2.0,
          tile_grid: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """
    CLAHE (Contrast Limited Adaptive Histogram Equalization).
    Applied in LAB space for color images to avoid hue shifts.
    """
    clahe_op = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    if img.ndim == 2:
        return clahe_op.apply(img)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = clahe_op.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


# ─── Denoising ────────────────────────────────────────────────────────────────

def denoise_gaussian(img: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Gaussian blur denoising."""
    return cv2.GaussianBlur(img, (ksize, ksize), 0)


def denoise_median(img: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Median filter (good for salt-and-pepper noise)."""
    return cv2.medianBlur(img, ksize)


def denoise_bilateral(img: np.ndarray, d: int = 9,
                      sigma_color: float = 75, sigma_space: float = 75) -> np.ndarray:
    """Bilateral filter — edge-preserving denoising."""
    return cv2.bilateralFilter(img, d, sigma_color, sigma_space)


def denoise_nlm(img: np.ndarray, h: float = 10.0) -> np.ndarray:
    """
    Non-local means denoising.
    Best quality but slowest. Good for microscopy images.
    """
    if img.ndim == 2:
        return cv2.fastNlMeansDenoising(img, h=h)
    return cv2.fastNlMeansDenoisingColored(img, h=h, hColor=h)


# ─── Batch Processing ─────────────────────────────────────────────────────────

def preprocess_pipeline(img: np.ndarray, target_size: Tuple[int, int] = (224, 224),
                        use_clahe: bool = True) -> np.ndarray:
    """
    Standard preprocessing pipeline:
      resize → CLAHE → normalize to [0,1]

    Returns float32 np.ndarray ready to convert to tensor.
    """
    img = resize(img, target_size)
    if use_clahe:
        img = clahe(img)
    img = normalize_minmax(img)
    return img


def process_directory(src_dir: str, dst_dir: str,
                      target_size: Tuple[int, int] = (224, 224),
                      ext: str = '.png'):
    """
    Batch-apply `preprocess_pipeline` to all images in src_dir,
    saving results to dst_dir.
    """
    src, dst = Path(src_dir), Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    img_paths = list(src.glob('**/*'))
    img_paths = [p for p in img_paths if p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.tif', '.tiff')]

    for p in img_paths:
        try:
            img = load_image(str(p), color_mode='rgb')
            processed = preprocess_pipeline(img, target_size)
            out_path = dst / (p.stem + ext)
            save_image(str(out_path), (processed * 255).astype(np.uint8), color_mode='rgb')
        except Exception as e:
            print(f"  [WARN] {p.name}: {e}")

    print(f"Processed {len(img_paths)} images → {dst}")


# ─── Quick Test ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else None
    if path:
        img = load_image(path)
        print(f"Loaded: {img.shape} dtype={img.dtype}")
        proc = preprocess_pipeline(img)
        print(f"After pipeline: {proc.shape} min={proc.min():.3f} max={proc.max():.3f}")
    else:
        # Synthetic test
        dummy = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
        proc  = preprocess_pipeline(dummy)
        print(f"Synthetic test passed: {proc.shape} float32")
