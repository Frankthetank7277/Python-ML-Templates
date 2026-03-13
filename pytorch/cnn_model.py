"""
cnn_model.py
============
Template: CNN Model Definition (PyTorch)

Includes:
  - A configurable custom CNN (ConvBlock + classifier head)
  - A transfer learning wrapper (swap backbone with any torchvision model)
  - Weight initialization utility
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# ─── Building Block ────────────────────────────────────────────────────────────

class ConvBlock(nn.Module):
    """Conv → BN → ReLU (→ optional MaxPool)."""

    def __init__(self, in_ch: int, out_ch: int, pool: bool = False):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


# ─── Custom CNN ────────────────────────────────────────────────────────────────

class CustomCNN(nn.Module):
    """
    Configurable CNN for image classification.

    Args:
        in_channels:  Input image channels (1=grayscale, 3=RGB).
        num_classes:  Number of output classes.
        base_filters: Feature map depth at first conv layer (doubles each block).
        dropout:      Dropout rate before final FC layer.

    Example:
        model = CustomCNN(in_channels=3, num_classes=10)
    """

    def __init__(
        self,
        in_channels:  int = 3,
        num_classes:  int = 10,
        base_filters: int = 32,
        dropout:      float = 0.5,
    ):
        super().__init__()
        f = base_filters

        self.features = nn.Sequential(
            ConvBlock(in_channels, f,     pool=True),   # /2
            ConvBlock(f,           f * 2, pool=True),   # /4
            ConvBlock(f * 2,       f * 4, pool=True),   # /8
            ConvBlock(f * 4,       f * 8, pool=False),  # keeps spatial size
        )

        self.pool = nn.AdaptiveAvgPool2d((4, 4))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(f * 8 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

        self._init_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = self.classifier(x)
        return x

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)


# ─── Transfer Learning Wrapper ─────────────────────────────────────────────────

class TransferModel(nn.Module):
    """
    Wraps a pretrained torchvision backbone with a custom head.

    Args:
        backbone:    Any torchvision model name ('resnet18', 'efficientnet_b0', etc.)
        num_classes: Number of output classes.
        freeze:      If True, freezes backbone weights (feature extraction mode).

    Example:
        model = TransferModel('resnet18', num_classes=4, freeze=False)
    """

    BACKBONE_OUT = {
        'resnet18':        512,
        'resnet50':        2048,
        'efficientnet_b0': 1280,
        'densenet121':     1024,
    }

    def __init__(self, backbone: str = 'resnet18', num_classes: int = 10, freeze: bool = False):
        super().__init__()
        self.backbone_name = backbone

        # Load pretrained backbone
        weights_attr = f'{backbone.capitalize()}_Weights' if hasattr(models, f'{backbone.capitalize()}_Weights') else None
        self.backbone = getattr(models, backbone)(pretrained=True)

        # Remove original classifier head
        if hasattr(self.backbone, 'fc'):            # ResNets
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        elif hasattr(self.backbone, 'classifier'):  # EfficientNet, DenseNet
            if isinstance(self.backbone.classifier, nn.Sequential):
                in_features = self.backbone.classifier[-1].in_features
            else:
                in_features = self.backbone.classifier.in_features
            self.backbone.classifier = nn.Identity()
        else:
            raise ValueError(f"Unknown backbone architecture: {backbone}")

        if freeze:
            for param in self.backbone.parameters():
                param.requires_grad = False

        self.head = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)


# ─── Utilities ─────────────────────────────────────────────────────────────────

def count_parameters(model: nn.Module) -> int:
    """Returns total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ─── Quick Check ──────────────────────────────────────────────────────────────

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dummy = torch.randn(4, 3, 224, 224).to(device)

    # Custom CNN
    cnn = CustomCNN(in_channels=3, num_classes=10).to(device)
    out = cnn(dummy)
    print(f"CustomCNN   output: {out.shape}  | params: {count_parameters(cnn):,}")

    # Transfer model
    tl = TransferModel('resnet18', num_classes=10, freeze=False).to(device)
    out = tl(dummy)
    print(f"TransferModel output: {out.shape}  | params: {count_parameters(tl):,}")
