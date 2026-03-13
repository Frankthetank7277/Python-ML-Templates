"""
custom_dataset.py
=================
Template: Custom Dataset + DataLoader (PyTorch)

Usage:
    Replace `YourDataset` internals with your actual data loading logic.
    Swap `TRANSFORM` for any torchvision or albumentations pipeline.
"""

import os
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image


# ─── Transforms ───────────────────────────────────────────────────────────────

TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

VAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# ─── Dataset ──────────────────────────────────────────────────────────────────

class YourDataset(Dataset):
    """
    Custom image dataset.

    Expected directory structure:
        root/
            class_0/
                img1.png
                img2.png
            class_1/
                img3.png
            ...

    Args:
        root_dir (str): Path to root directory.
        transform: Optional torchvision transform pipeline.
        class_map (dict): Optional {class_name: int} label map.
                          Auto-generated from folder names if None.
    """

    def __init__(self, root_dir: str, transform=None, class_map: dict = None):
        self.root_dir = root_dir
        self.transform = transform

        # Build class → index mapping
        classes = sorted(os.listdir(root_dir))
        self.class_map = class_map or {cls: i for i, cls in enumerate(classes)}

        # Collect (filepath, label) pairs
        self.samples = []
        for cls_name, label in self.class_map.items():
            cls_dir = os.path.join(root_dir, cls_name)
            if not os.path.isdir(cls_dir):
                continue
            for fname in os.listdir(cls_dir):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff')):
                    self.samples.append((os.path.join(cls_dir, fname), label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.long)


# ─── DataLoader Factory ────────────────────────────────────────────────────────

def get_dataloaders(
    root_dir: str,
    val_split: float = 0.2,
    batch_size: int = 32,
    num_workers: int = 4,
    seed: int = 42,
):
    """
    Splits dataset into train/val and returns DataLoaders.

    Args:
        root_dir:    Path to dataset root.
        val_split:   Fraction of data for validation.
        batch_size:  Samples per batch.
        num_workers: Parallel workers for loading.
        seed:        Reproducibility seed.

    Returns:
        train_loader, val_loader, class_map
    """
    full_dataset = YourDataset(root_dir, transform=None)
    n_val = int(len(full_dataset) * val_split)
    n_train = len(full_dataset) - n_val

    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(full_dataset, [n_train, n_val], generator=generator)

    # Apply split-specific transforms
    train_set.dataset.transform = TRAIN_TRANSFORM
    val_set.dataset.transform   = VAL_TRANSFORM

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_set,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, full_dataset.class_map


# ─── Quick Sanity Check ────────────────────────────────────────────────────────

if __name__ == '__main__':
    ROOT = './data'  # <-- change to your dataset path
    BATCH = 8

    train_loader, val_loader, class_map = get_dataloaders(ROOT, batch_size=BATCH)
    print(f"Classes : {class_map}")
    print(f"Train batches : {len(train_loader)}")
    print(f"Val batches   : {len(val_loader)}")

    images, labels = next(iter(train_loader))
    print(f"Batch shape : {images.shape}  |  Labels: {labels}")
