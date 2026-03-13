"""
checkpoint.py
=============
Template: Checkpoint Save / Load (PyTorch)

Covers:
  - Full checkpoint (model + optimizer + scheduler + epoch + history)
  - Model-weights-only checkpoint
  - Safe loading with map_location for CPU/GPU portability
  - Resume-from-checkpoint helper
"""

import os
import torch
import torch.nn as nn


# ─── Save ─────────────────────────────────────────────────────────────────────

def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer=None,
    scheduler=None,
    epoch: int = 0,
    best_val_loss: float = float('inf'),
    history: dict = None,
):
    """
    Saves a full training checkpoint.

    Args:
        path:          File path (e.g., 'checkpoints/epoch_10.pth').
        model:         Trained nn.Module.
        optimizer:     Optimizer state (optional but recommended for resuming).
        scheduler:     LR scheduler state (optional).
        epoch:         Current epoch number.
        best_val_loss: Best validation loss so far.
        history:       Dict of training metrics lists.
    """
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)

    checkpoint = {
        'epoch':          epoch,
        'model_state':    model.state_dict(),
        'best_val_loss':  best_val_loss,
        'history':        history or {},
    }
    if optimizer is not None:
        checkpoint['optimizer_state'] = optimizer.state_dict()
    if scheduler is not None:
        checkpoint['scheduler_state'] = scheduler.state_dict()

    torch.save(checkpoint, path)
    print(f"Checkpoint saved → {path}  (epoch {epoch})")


def save_weights_only(path: str, model: nn.Module):
    """Saves only model weights — lightweight, for inference."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"Weights saved → {path}")


# ─── Load ─────────────────────────────────────────────────────────────────────

def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer=None,
    scheduler=None,
    device: str = None,
):
    """
    Loads a full checkpoint into model (and optionally optimizer/scheduler).

    Args:
        path:      Path to .pth checkpoint file.
        model:     nn.Module to load weights into.
        optimizer: Optimizer to restore (optional).
        scheduler: LR scheduler to restore (optional).
        device:    Target device ('cuda', 'cpu', or None for auto-detect).

    Returns:
        epoch (int), best_val_loss (float), history (dict)
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state'])
    model.to(device)

    if optimizer and 'optimizer_state' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state'])

    if scheduler and 'scheduler_state' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state'])

    epoch         = checkpoint.get('epoch', 0)
    best_val_loss = checkpoint.get('best_val_loss', float('inf'))
    history       = checkpoint.get('history', {})

    print(f"Checkpoint loaded ← {path}  (epoch {epoch}, best_val_loss={best_val_loss:.4f})")
    return epoch, best_val_loss, history


def load_weights_only(path: str, model: nn.Module, device: str = None):
    """
    Loads weights-only checkpoint (inference mode).

    Returns:
        model in eval() mode on target device.
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device).eval()
    print(f"Weights loaded ← {path}  ({device})")
    return model


# ─── Resume Helper ────────────────────────────────────────────────────────────

def resume_or_init(
    checkpoint_dir: str,
    model: nn.Module,
    optimizer=None,
    scheduler=None,
    device: str = None,
):
    """
    Looks for the latest checkpoint in `checkpoint_dir`.
    If found, resumes training. Otherwise starts fresh.

    Returns:
        start_epoch (int), best_val_loss (float), history (dict)
    """
    if not os.path.isdir(checkpoint_dir):
        print("No checkpoint dir found — starting from scratch.")
        return 0, float('inf'), {}

    checkpoints = sorted([
        f for f in os.listdir(checkpoint_dir) if f.endswith('.pth')
    ])

    if not checkpoints:
        print("No checkpoints found — starting from scratch.")
        return 0, float('inf'), {}

    latest = os.path.join(checkpoint_dir, checkpoints[-1])
    print(f"Resuming from: {latest}")
    return load_checkpoint(latest, model, optimizer, scheduler, device)


# ─── Quick Demo ───────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import torch.nn as nn

    class TinyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(10, 2)
        def forward(self, x):
            return self.fc(x)

    model     = TinyNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Save
    save_checkpoint('checkpoints/epoch_1.pth', model, optimizer, epoch=1,
                    best_val_loss=0.42, history={'train_loss': [0.8, 0.42]})

    # Load
    model2     = TinyNet()
    optimizer2 = torch.optim.Adam(model2.parameters(), lr=1e-3)
    epoch, best_loss, hist = load_checkpoint('checkpoints/epoch_1.pth',
                                              model2, optimizer2)
    print(f"Resumed at epoch {epoch}, best_val_loss={best_loss}, history={hist}")
