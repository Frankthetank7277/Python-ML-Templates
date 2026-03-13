"""
config.py
=========
Template: Config Management (argparse + YAML)

Covers:
  - Hierarchical YAML config files
  - CLI overrides via argparse
  - Reproducibility seeding (torch, numpy, random, cudnn)
  - Config save/load (versioning experiments)
  - Auto-generated run directory with timestamp

Usage:
    # Run with default config
    python config.py --config configs/default.yaml

    # Override specific keys from CLI
    python config.py --config configs/default.yaml --lr 0.001 --batch_size 64

    # Use a saved config to reproduce a run
    python config.py --config runs/2024-01-15_14-30-00/config.yaml

Dependencies:
    pip install pyyaml
"""

import os
import random
import argparse
import yaml
import torch
import numpy as np
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import Optional


# ─── Config Dataclass ─────────────────────────────────────────────────────────

@dataclass
class Config:
    """
    Central config object. All hyperparameters live here.
    Add, remove, or rename fields to match your project.
    """

    # --- Data ---
    data_dir:       str   = './data'
    num_classes:    int   = 10
    in_channels:    int   = 3
    image_size:     int   = 224
    val_split:      float = 0.2
    num_workers:    int   = 4

    # --- Model ---
    model:          str   = 'custom_cnn'   # 'custom_cnn' | 'resnet18' | 'efficientnet_b0'
    base_filters:   int   = 32
    dropout:        float = 0.5
    pretrained:     bool  = True
    freeze_backbone:bool  = False

    # --- Training ---
    epochs:         int   = 50
    batch_size:     int   = 32
    lr:             float = 1e-3
    weight_decay:   float = 1e-4
    patience:       int   = 7            # early stopping
    lr_factor:      float = 0.5          # ReduceLROnPlateau factor
    lr_patience:    int   = 3            # ReduceLROnPlateau patience

    # --- Augmentation ---
    use_augmentation: bool  = True
    aug_hflip:        float = 0.5
    aug_vflip:        float = 0.0
    aug_brightness:   float = 0.2
    aug_contrast:     float = 0.2

    # --- Reproducibility ---
    seed:           int   = 42

    # --- I/O ---
    run_dir:        str   = ''           # auto-set at runtime
    checkpoint_dir: str   = 'checkpoints'
    log_dir:        str   = 'logs'
    save_best_only: bool  = True

    # --- Misc ---
    device:         str   = 'auto'       # 'auto' | 'cuda' | 'cpu'
    tags:           list  = field(default_factory=list)   # e.g. ['baseline', 'run1']
    notes:          str   = ''


# ─── YAML I/O ─────────────────────────────────────────────────────────────────

def load_yaml(path: str) -> dict:
    with open(path, 'r') as f:
        return yaml.safe_load(f) or {}


def save_yaml(data: dict, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)


def config_from_yaml(path: str) -> Config:
    """Load a Config from a YAML file."""
    data = load_yaml(path)
    return Config(**{k: v for k, v in data.items() if k in Config.__dataclass_fields__})


def config_to_yaml(cfg: Config, path: str):
    """Save a Config to a YAML file."""
    save_yaml(asdict(cfg), path)
    print(f"Config saved → {path}")


# ─── CLI Parsing ──────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """
    Parse CLI arguments. Each arg mirrors a Config field.
    Add entries here as you add fields to Config.
    """
    parser = argparse.ArgumentParser(description='Training config')

    # Config file (loaded first, then overridden by CLI args)
    parser.add_argument('--config', type=str, default=None,
                        help='Path to YAML config file')

    # Data
    parser.add_argument('--data_dir',    type=str)
    parser.add_argument('--num_classes', type=int)
    parser.add_argument('--image_size',  type=int)
    parser.add_argument('--val_split',   type=float)

    # Model
    parser.add_argument('--model',       type=str,
                        choices=['custom_cnn', 'resnet18', 'resnet50', 'efficientnet_b0'])
    parser.add_argument('--base_filters', type=int)
    parser.add_argument('--dropout',     type=float)

    # Training
    parser.add_argument('--epochs',      type=int)
    parser.add_argument('--batch_size',  type=int)
    parser.add_argument('--lr',          type=float)
    parser.add_argument('--weight_decay',type=float)
    parser.add_argument('--patience',    type=int)

    # Reproducibility
    parser.add_argument('--seed',        type=int)

    # Misc
    parser.add_argument('--device',      type=str, choices=['auto', 'cuda', 'cpu'])
    parser.add_argument('--notes',       type=str)
    parser.add_argument('--tags',        type=str, nargs='+')

    return parser.parse_args()


def build_config(args: argparse.Namespace = None) -> Config:
    """
    Build a Config by merging (in order of priority):
      1. Config defaults
      2. YAML file (if --config provided)
      3. CLI args (highest priority)

    Args:
        args: parsed argparse Namespace. If None, calls parse_args().

    Returns:
        Fully resolved Config.
    """
    if args is None:
        args = parse_args()

    # Start from defaults
    cfg = Config()

    # Layer in YAML if provided
    if args.config:
        yaml_cfg = config_from_yaml(args.config)
        for field_name in Config.__dataclass_fields__:
            yaml_val = getattr(yaml_cfg, field_name)
            setattr(cfg, field_name, yaml_val)

    # Layer in CLI overrides (only if the arg was explicitly provided)
    cli_dict = {k: v for k, v in vars(args).items()
                if v is not None and k != 'config'}
    for k, v in cli_dict.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)

    return cfg


# ─── Run Directory ────────────────────────────────────────────────────────────

def setup_run_dir(cfg: Config, base: str = 'runs') -> Config:
    """
    Create a timestamped run directory and save the config inside it.
    Sets cfg.run_dir, cfg.checkpoint_dir, cfg.log_dir.
    """
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    run_dir   = Path(base) / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg.run_dir        = str(run_dir)
    cfg.checkpoint_dir = str(run_dir / 'checkpoints')
    cfg.log_dir        = str(run_dir / 'logs')

    Path(cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.log_dir).mkdir(parents=True, exist_ok=True)

    config_to_yaml(cfg, str(run_dir / 'config.yaml'))
    print(f"Run directory: {run_dir}")
    return cfg


# ─── Reproducibility ──────────────────────────────────────────────────────────

def set_seed(seed: int):
    """
    Seed everything for reproducibility.
    Call this before creating any models, datasets, or DataLoaders.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Deterministic cuDNN (slightly slower, but fully reproducible)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

    print(f"Seed set: {seed}")


def resolve_device(cfg: Config) -> str:
    """Resolve 'auto' to the actual device string and update cfg."""
    if cfg.device == 'auto':
        cfg.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {cfg.device}")
    return cfg.device


# ─── Config Summary ───────────────────────────────────────────────────────────

def print_config(cfg: Config):
    """Pretty-print the active config."""
    print(f"\n{'='*50}")
    print("Active configuration")
    print(f"{'='*50}")
    for section, keys in {
        'Data':            ['data_dir', 'num_classes', 'in_channels', 'image_size', 'val_split'],
        'Model':           ['model', 'base_filters', 'dropout', 'pretrained', 'freeze_backbone'],
        'Training':        ['epochs', 'batch_size', 'lr', 'weight_decay', 'patience'],
        'Augmentation':    ['use_augmentation', 'aug_hflip', 'aug_brightness'],
        'Reproducibility': ['seed'],
        'I/O':             ['run_dir', 'checkpoint_dir', 'log_dir'],
        'Misc':            ['device', 'tags', 'notes'],
    }.items():
        print(f"\n  [{section}]")
        for k in keys:
            print(f"    {k:<22} {getattr(cfg, k)}")
    print(f"{'='*50}\n")


# ─── Example Default YAML ─────────────────────────────────────────────────────

DEFAULT_YAML = """\
# configs/default.yaml
# Edit this file to configure your experiment.
# CLI args override any value set here.

# Data
data_dir:       ./data
num_classes:    10
in_channels:    3
image_size:     224
val_split:      0.2
num_workers:    4

# Model
model:          custom_cnn      # custom_cnn | resnet18 | efficientnet_b0
base_filters:   32
dropout:        0.5
pretrained:     true
freeze_backbone: false

# Training
epochs:         50
batch_size:     32
lr:             0.001
weight_decay:   0.0001
patience:       7

# Augmentation
use_augmentation: true
aug_hflip:      0.5
aug_vflip:      0.0
aug_brightness: 0.2
aug_contrast:   0.2

# Reproducibility
seed:           42

# Misc
device:         auto
notes:          ""
tags:           []
"""


def write_default_yaml(path: str = 'configs/default.yaml'):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        f.write(DEFAULT_YAML)
    print(f"Default config written → {path}")


# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == '__main__':
    # Write default config if it doesn't exist
    if not Path('configs/default.yaml').exists():
        write_default_yaml()

    # Build config from YAML + CLI
    cfg = build_config()
    cfg = setup_run_dir(cfg)

    # Seed and device
    set_seed(cfg.seed)
    resolve_device(cfg)

    # Print summary
    print_config(cfg)

    # ── From here, pass cfg into your training script ──
    # Example:
    #   from training_loop import train
    #   from cnn_model import CustomCNN
    #   from custom_dataset import get_dataloaders
    #
    #   train_loader, val_loader, class_map = get_dataloaders(
    #       cfg.data_dir, val_split=cfg.val_split, batch_size=cfg.batch_size)
    #   model = CustomCNN(cfg.in_channels, cfg.num_classes,
    #                     cfg.base_filters, cfg.dropout)
    #   history = train(model, train_loader, val_loader, num_epochs=cfg.epochs)
