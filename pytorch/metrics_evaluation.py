"""
metrics_evaluation.py
=====================
Template: Metrics + Evaluation (PyTorch / Scikit-learn)

Covers:
  - Accuracy, precision, recall, F1 (macro/micro/weighted)
  - Confusion matrix (raw + normalized) with plot
  - ROC curve + AUC (multi-class via OvR)
  - Precision-Recall curve
  - Per-class metric summary table
  - Full evaluation loop over a DataLoader
  - Result export to CSV

Dependencies:
    pip install torch scikit-learn matplotlib seaborn pandas
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_curve, auc,
    precision_recall_curve,
    average_precision_score,
    classification_report,
)
from sklearn.preprocessing import label_binarize


# ─── Config ────────────────────────────────────────────────────────────────────

DEVICE    = 'cuda' if torch.cuda.is_available() else 'cpu'
OUT_DIR   = Path('eval_output')
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ─── Evaluation Loop ──────────────────────────────────────────────────────────

def evaluate(model: nn.Module, loader, class_names: list = None):
    """
    Run inference over a DataLoader and collect predictions + probabilities.

    Args:
        model:        Trained nn.Module in eval mode.
        loader:       DataLoader yielding (images, labels).
        class_names:  Optional list of class name strings.

    Returns:
        dict with keys:
            y_true       (N,)    int   — ground truth labels
            y_pred       (N,)    int   — predicted labels (argmax)
            y_prob       (N, C)  float — softmax probabilities
            class_names  list[str]
    """
    model.eval().to(DEVICE)
    all_labels, all_preds, all_probs = [], [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            logits = model(images)
            probs  = torch.softmax(logits, dim=1)
            preds  = probs.argmax(dim=1)

            all_labels.append(labels.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)

    n_classes = y_prob.shape[1]
    if class_names is None:
        class_names = [str(i) for i in range(n_classes)]

    return dict(y_true=y_true, y_pred=y_pred, y_prob=y_prob,
                class_names=class_names)


# ─── Scalar Metrics ───────────────────────────────────────────────────────────

def compute_scalar_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Returns overall accuracy, macro/weighted precision, recall, F1.
    """
    acc = accuracy_score(y_true, y_pred)
    p_mac, r_mac, f_mac, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro', zero_division=0)
    p_wt,  r_wt,  f_wt,  _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0)

    metrics = {
        'accuracy':           round(acc,   4),
        'precision_macro':    round(p_mac, 4),
        'recall_macro':       round(r_mac, 4),
        'f1_macro':           round(f_mac, 4),
        'precision_weighted': round(p_wt,  4),
        'recall_weighted':    round(r_wt,  4),
        'f1_weighted':        round(f_wt,  4),
    }
    return metrics


def per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                      class_names: list) -> pd.DataFrame:
    """
    Returns a DataFrame with precision, recall, F1, and support per class.
    """
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(class_names)), zero_division=0)
    df = pd.DataFrame({
        'class':     class_names,
        'precision': p.round(4),
        'recall':    r.round(4),
        'f1':        f.round(4),
        'support':   s.astype(int),
    })
    return df.set_index('class')


# ─── Confusion Matrix ─────────────────────────────────────────────────────────

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list,
    normalize: bool = True,
    save_path: str = None,
):
    """
    Plot confusion matrix (raw or row-normalized).

    Args:
        normalize: If True, each row sums to 1 (recall per class).
    """
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    if normalize:
        cm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)
        fmt, vmax = '.2f', 1.0
    else:
        fmt, vmax = 'd', None

    fig, ax = plt.subplots(figsize=(max(6, len(class_names)), max(5, len(class_names) - 1)))
    sns.heatmap(
        cm, annot=True, fmt=fmt, cmap='Blues',
        xticklabels=class_names, yticklabels=class_names,
        vmin=0, vmax=vmax, ax=ax, linewidths=0.5,
    )
    ax.set_xlabel('Predicted label')
    ax.set_ylabel('True label')
    title = 'Confusion matrix (normalized)' if normalize else 'Confusion matrix'
    ax.set_title(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved → {save_path}")
    plt.show()
    return cm


# ─── ROC Curve ────────────────────────────────────────────────────────────────

def plot_roc_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: list,
    save_path: str = None,
):
    """
    Plot one-vs-rest ROC curve per class + macro-average.
    Works for binary (2 classes) and multi-class.
    """
    n_classes = len(class_names)
    y_bin = label_binarize(y_true, classes=range(n_classes))
    if n_classes == 2:
        y_bin = np.hstack([1 - y_bin, y_bin])

    fig, ax = plt.subplots(figsize=(7, 6))
    all_fpr = np.linspace(0, 1, 200)
    mean_tpr = np.zeros(200)

    cmap = plt.cm.get_cmap('tab10', n_classes)
    for i, name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        mean_tpr += np.interp(all_fpr, fpr, tpr)
        ax.plot(fpr, tpr, color=cmap(i), lw=1.5,
                label=f'{name}  (AUC = {roc_auc:.3f})')

    mean_tpr /= n_classes
    macro_auc = auc(all_fpr, mean_tpr)
    ax.plot(all_fpr, mean_tpr, 'k--', lw=2,
            label=f'Macro-avg  (AUC = {macro_auc:.3f})')
    ax.plot([0, 1], [0, 1], 'gray', lw=1, linestyle=':')

    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    ax.set_xlabel('False positive rate')
    ax.set_ylabel('True positive rate')
    ax.set_title('ROC curves (one-vs-rest)')
    ax.legend(loc='lower right', fontsize=9)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved → {save_path}")
    plt.show()
    return macro_auc


# ─── Precision-Recall Curve ───────────────────────────────────────────────────

def plot_pr_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: list,
    save_path: str = None,
):
    """
    Precision-Recall curve per class.
    Especially informative for imbalanced datasets (common in biomedical).
    """
    n_classes = len(class_names)
    y_bin = label_binarize(y_true, classes=range(n_classes))
    if n_classes == 2:
        y_bin = np.hstack([1 - y_bin, y_bin])

    fig, ax = plt.subplots(figsize=(7, 6))
    cmap = plt.cm.get_cmap('tab10', n_classes)

    for i, name in enumerate(class_names):
        prec, rec, _ = precision_recall_curve(y_bin[:, i], y_prob[:, i])
        ap = average_precision_score(y_bin[:, i], y_prob[:, i])
        ax.plot(rec, prec, color=cmap(i), lw=1.5,
                label=f'{name}  (AP = {ap:.3f})')

    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall curves')
    ax.legend(loc='lower left', fontsize=9)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved → {save_path}")
    plt.show()


# ─── Full Evaluation Report ───────────────────────────────────────────────────

def full_evaluation(
    model: nn.Module,
    loader,
    class_names: list,
    out_dir: str = 'eval_output',
    tag: str = 'eval',
):
    """
    End-to-end evaluation:
      inference → scalar metrics → per-class table →
      confusion matrix → ROC → PR curves → CSV export

    Args:
        model:       Trained nn.Module.
        loader:      Validation/test DataLoader.
        class_names: List of class name strings.
        out_dir:     Directory to save all outputs.
        tag:         Prefix for saved filenames (e.g. 'test', 'val').

    Returns:
        results dict
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*50}")
    print(f"Evaluation: {tag}")
    print(f"{'='*50}")

    # Inference
    res = evaluate(model, loader, class_names)
    y_true, y_pred, y_prob = res['y_true'], res['y_pred'], res['y_prob']

    # Scalar metrics
    scalars = compute_scalar_metrics(y_true, y_pred)
    print("\nOverall metrics:")
    for k, v in scalars.items():
        print(f"  {k:<25} {v}")

    # Per-class table
    df = per_class_metrics(y_true, y_pred, class_names)
    print(f"\nPer-class metrics:\n{df.to_string()}")
    df.to_csv(out / f'{tag}_per_class_metrics.csv')

    # Sklearn classification report (handy extra)
    print(f"\nClassification report:\n"
          f"{classification_report(y_true, y_pred, target_names=class_names, zero_division=0)}")

    # Plots
    plot_confusion_matrix(
        y_true, y_pred, class_names, normalize=True,
        save_path=str(out / f'{tag}_confusion_matrix.png'))

    macro_auc = plot_roc_curves(
        y_true, y_prob, class_names,
        save_path=str(out / f'{tag}_roc_curves.png'))

    plot_pr_curves(
        y_true, y_prob, class_names,
        save_path=str(out / f'{tag}_pr_curves.png'))

    # Save scalar metrics
    pd.DataFrame([scalars]).to_csv(out / f'{tag}_scalar_metrics.csv', index=False)

    scalars['macro_auc'] = round(macro_auc, 4)
    print(f"\nOutputs saved to: {out}/")
    return scalars


# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == '__main__':
    # Wire up your model + test loader here
    from cnn_model import CustomCNN
    from custom_dataset import get_dataloaders

    CLASS_NAMES = ['class_0', 'class_1', 'class_2']  # <-- replace

    _, val_loader, class_map = get_dataloaders('./data', batch_size=32)
    class_names = [k for k, _ in sorted(class_map.items(), key=lambda x: x[1])]

    model = CustomCNN(in_channels=3, num_classes=len(class_names))
    model.load_state_dict(torch.load('best_model.pth', map_location=DEVICE))

    results = full_evaluation(model, val_loader, class_names, tag='test')
