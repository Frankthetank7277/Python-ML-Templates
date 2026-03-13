"""
training_loop.py
================
Template: Training Loop with Validation (PyTorch)

Features:
  - Epoch loop with train + val phases
  - Loss / accuracy tracking
  - LR scheduler (ReduceLROnPlateau)
  - Early stopping
  - Loss curve plot saved to disk
"""

import time
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.optim.lr_scheduler import ReduceLROnPlateau


# ─── Config ────────────────────────────────────────────────────────────────────

DEVICE     = 'cuda' if torch.cuda.is_available() else 'cpu'
NUM_EPOCHS = 50
LR         = 1e-3
PATIENCE   = 7        # early stopping patience (epochs)
SAVE_PATH  = 'best_model.pth'


# ─── One Epoch ────────────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, phase: str):
    """
    Runs one full pass (train or val) over a DataLoader.

    Returns:
        avg_loss (float), accuracy (float 0–1)
    """
    is_train = (phase == 'train')
    model.train() if is_train else model.eval()

    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            if is_train:
                optimizer.zero_grad()

            outputs = model(images)
            loss    = criterion(outputs, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds       = outputs.argmax(dim=1)
            correct    += (preds == labels).sum().item()
            total      += images.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


# ─── Full Training Loop ────────────────────────────────────────────────────────

def train(model, train_loader, val_loader, num_epochs=NUM_EPOCHS):
    """
    Full training loop with early stopping and LR scheduling.

    Args:
        model:        nn.Module to train.
        train_loader: DataLoader for training set.
        val_loader:   DataLoader for validation set.
        num_epochs:   Maximum number of epochs.

    Returns:
        history (dict) with keys: train_loss, val_loss, train_acc, val_acc
    """
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)

    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_val_loss  = float('inf')
    epochs_no_impr = 0

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()

        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, 'train')
        val_loss,   val_acc   = run_epoch(model, val_loader,   criterion, None,      'val')

        scheduler.step(val_loss)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)

        elapsed = time.time() - t0
        print(f"Epoch {epoch:3d}/{num_epochs} | "
              f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.3f} | "
              f"Val Loss: {val_loss:.4f}  Acc: {val_acc:.3f} | "
              f"{elapsed:.1f}s")

        # Checkpoint best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_impr = 0
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"  ✓ Saved best model (val_loss={best_val_loss:.4f})")
        else:
            epochs_no_impr += 1
            if epochs_no_impr >= PATIENCE:
                print(f"\nEarly stopping triggered after {epoch} epochs.")
                break

    print(f"\nBest val loss: {best_val_loss:.4f}  →  {SAVE_PATH}")
    return history


# ─── Plotting ──────────────────────────────────────────────────────────────────

def plot_history(history: dict, save_path: str = 'training_curves.png'):
    """Saves loss + accuracy curves to disk."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    epochs = range(1, len(history['train_loss']) + 1)

    ax1.plot(epochs, history['train_loss'], label='Train')
    ax1.plot(epochs, history['val_loss'],   label='Val')
    ax1.set_title('Loss'); ax1.set_xlabel('Epoch'); ax1.legend(); ax1.grid(True)

    ax2.plot(epochs, history['train_acc'], label='Train')
    ax2.plot(epochs, history['val_acc'],   label='Val')
    ax2.set_title('Accuracy'); ax2.set_xlabel('Epoch'); ax2.legend(); ax2.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved training curves → {save_path}")


# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == '__main__':
    # Wire up your model + dataloaders here
    from cnn_model import CustomCNN
    from custom_dataset import get_dataloaders

    train_loader, val_loader, class_map = get_dataloaders('./data', batch_size=32)
    model   = CustomCNN(in_channels=3, num_classes=len(class_map))
    history = train(model, train_loader, val_loader)
    plot_history(history)
