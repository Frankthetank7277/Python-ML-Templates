"""
feature_extraction.py
=====================
Template: Feature Extraction + Visualization

Covers:
  - Deep feature extraction via PyTorch hooks (any layer)
  - PCA and t-SNE projection of feature vectors
  - Grad-CAM saliency map
  - Classical feature extraction (HOG, LBP)
  - Scatter plot + image grid visualization
"""

import numpy as np
import torch
import torch.nn as nn
import cv2
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import List, Optional, Tuple


# ─── Deep Feature Extraction (Hooks) ─────────────────────────────────────────

class FeatureExtractor:
    """
    Extracts intermediate activations from a PyTorch model using forward hooks.

    Usage:
        extractor = FeatureExtractor(model, layer_name='features.7')
        features  = extractor(batch_tensor)   # (N, C, H, W) or (N, D)
    """

    def __init__(self, model: nn.Module, layer_name: str):
        self.model     = model.eval()
        self.layer_name = layer_name
        self._features = None
        self._hook     = None
        self._register_hook(layer_name)

    def _register_hook(self, layer_name: str):
        for name, module in self.model.named_modules():
            if name == layer_name:
                self._hook = module.register_forward_hook(self._hook_fn)
                return
        raise ValueError(f"Layer '{layer_name}' not found in model.\n"
                         f"Available: {[n for n, _ in self.model.named_modules()]}")

    def _hook_fn(self, module, input, output):
        self._features = output.detach().cpu()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            self.model(x)
        return self._features

    def remove(self):
        if self._hook:
            self._hook.remove()

    def extract_dataset(self, dataloader, device='cpu') -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract features for an entire DataLoader.

        Returns:
            features (N, D) float32,  labels (N,) int
        """
        all_feats, all_labels = [], []
        self.model.to(device)

        for images, labels in dataloader:
            images = images.to(device)
            feats  = self(images)

            # Flatten spatial dims if needed
            if feats.ndim > 2:
                feats = feats.mean(dim=[2, 3])   # global average pooling

            all_feats.append(feats.numpy())
            all_labels.append(labels.numpy())

        return np.vstack(all_feats), np.concatenate(all_labels)


# ─── Grad-CAM ────────────────────────────────────────────────────────────────

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping.

    Usage:
        gcam     = GradCAM(model, target_layer='features.28')
        heatmap  = gcam(image_tensor, class_idx=None)  # None = argmax
    """

    def __init__(self, model: nn.Module, target_layer: str):
        self.model       = model.eval()
        self._activations = None
        self._gradients   = None

        for name, module in model.named_modules():
            if name == target_layer:
                module.register_forward_hook(self._save_activations)
                module.register_full_backward_hook(self._save_gradients)
                return
        raise ValueError(f"Layer '{target_layer}' not found.")

    def _save_activations(self, module, input, output):
        self._activations = output

    def _save_gradients(self, module, grad_input, grad_output):
        self._gradients = grad_output[0]

    def __call__(self, x: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        """
        Args:
            x:         Input tensor (1, C, H, W).
            class_idx: Target class. If None, uses argmax of prediction.

        Returns:
            heatmap (H, W) float32 in [0, 1]
        """
        x = x.requires_grad_(True)
        logits = self.model(x)

        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        self.model.zero_grad()
        logits[0, class_idx].backward()

        weights     = self._gradients.mean(dim=[2, 3], keepdim=True)
        cam         = (weights * self._activations).sum(dim=1).squeeze()
        cam         = torch.relu(cam).detach().cpu().numpy()
        cam         = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


# ─── Dimensionality Reduction ─────────────────────────────────────────────────

def reduce_pca(features: np.ndarray, n_components: int = 50) -> np.ndarray:
    """PCA reduction (requires sklearn). Returns (N, n_components) float32."""
    from sklearn.decomposition import PCA
    pca = PCA(n_components=min(n_components, features.shape[1]))
    return pca.fit_transform(features).astype(np.float32)


def reduce_tsne(features: np.ndarray, n_components: int = 2,
                perplexity: float = 30.0, seed: int = 42) -> np.ndarray:
    """t-SNE projection (requires sklearn). Returns (N, 2) float32."""
    from sklearn.manifold import TSNE
    tsne = TSNE(n_components=n_components, perplexity=perplexity,
                random_state=seed, init='pca', learning_rate='auto')
    return tsne.fit_transform(features).astype(np.float32)


# ─── Classical Features ───────────────────────────────────────────────────────

def extract_hog(img_gray: np.ndarray,
                orientations: int = 9,
                pixels_per_cell: Tuple = (8, 8),
                cells_per_block: Tuple = (2, 2)) -> np.ndarray:
    """
    HOG feature descriptor (requires skimage).

    Args:
        img_gray: Grayscale uint8 image.
    Returns:
        Feature vector (1-D float64).
    """
    from skimage.feature import hog
    return hog(img_gray, orientations=orientations,
               pixels_per_cell=pixels_per_cell,
               cells_per_block=cells_per_block,
               feature_vector=True)


def extract_lbp(img_gray: np.ndarray,
                P: int = 24, R: float = 3.0, bins: int = 26) -> np.ndarray:
    """
    LBP histogram feature vector (requires skimage).

    Args:
        img_gray: Grayscale uint8 image.
    Returns:
        Normalized histogram (1-D float64).
    """
    from skimage.feature import local_binary_pattern
    lbp  = local_binary_pattern(img_gray, P=P, R=R, method='uniform')
    hist, _ = np.histogram(lbp.ravel(), bins=bins, range=(0, bins), density=True)
    return hist


# ─── Visualization ────────────────────────────────────────────────────────────

def plot_tsne(
    embeddings: np.ndarray,
    labels: np.ndarray,
    class_names: Optional[List[str]] = None,
    save_path: str = None,
    title: str = 't-SNE Feature Space',
):
    """2-D scatter plot colored by class label."""
    fig, ax = plt.subplots(figsize=(8, 6))
    unique_labels = np.unique(labels)
    cmap = plt.cm.get_cmap('tab10', len(unique_labels))

    for i, lbl in enumerate(unique_labels):
        mask = labels == lbl
        name = class_names[lbl] if class_names else str(lbl)
        ax.scatter(embeddings[mask, 0], embeddings[mask, 1],
                   c=[cmap(i)], label=name, alpha=0.7, s=20, edgecolors='none')

    ax.set_title(title); ax.legend(markerscale=2, bbox_to_anchor=(1.02, 1), loc='upper left')
    ax.set_xlabel('Dim 1'); ax.set_ylabel('Dim 2')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_gradcam(
    img: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.5,
    save_path: str = None,
):
    """Overlay Grad-CAM heatmap on original image."""
    h, w = img.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_color   = cv2.applyColorMap(
        (heatmap_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap_color   = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    overlay = ((1 - alpha) * img + alpha * heatmap_color).clip(0, 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, data, title in zip(axes, [img, heatmap_resized, overlay],
                                ['Original', 'Grad-CAM', 'Overlay']):
        cmap = 'jet' if title == 'Grad-CAM' else None
        ax.imshow(data, cmap=cmap); ax.set_title(title); ax.axis('off')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_image_grid(
    images: List[np.ndarray],
    titles: Optional[List[str]] = None,
    cols: int = 4,
    save_path: str = None,
):
    """Plot a grid of images with optional titles."""
    rows = int(np.ceil(len(images) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = np.array(axes).ravel()

    for i, (ax, img) in enumerate(zip(axes, images)):
        ax.imshow(img, cmap='gray' if img.ndim == 2 else None)
        if titles:
            ax.set_title(titles[i], fontsize=8)
        ax.axis('off')

    for ax in axes[len(images):]:
        ax.axis('off')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


# ─── Quick Demo ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    from torchvision import models
    import torch

    print("Loading ResNet18...")
    model = models.resnet18(pretrained=False)

    extractor = FeatureExtractor(model, layer_name='layer4')
    dummy     = torch.randn(4, 3, 224, 224)
    feats     = extractor(dummy)
    print(f"Feature shape (before pooling): {feats.shape}")

    feats_flat = feats.mean(dim=[2, 3]).numpy()
    print(f"Feature shape (after GAP): {feats_flat.shape}")
    extractor.remove()

    # Grad-CAM
    gcam    = GradCAM(model, target_layer='layer4')
    heatmap = gcam(dummy[0:1])
    print(f"Grad-CAM heatmap shape: {heatmap.shape}")
