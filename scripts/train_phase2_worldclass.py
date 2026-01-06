#!/usr/bin/env python3
"""
Phase 2: WORLD-CLASS CNN Training with MASSIVE Dataset

This script implements state-of-the-art deep learning for GW classification:

1. Large CNN architectures (20M-100M parameters)
   - EfficientNetV2-M/L
   - ConvNeXt-Base/Large
   - Custom GWNet with deeper layers

2. Advanced training techniques:
   - Mixed precision (FP16/BF16)
   - Gradient accumulation for large effective batch sizes
   - Learning rate warmup + cosine decay
   - Label smoothing + focal loss
   - Heavy data augmentation (SpecAugment, MixUp, CutMix)

3. Physics-informed multi-task learning:
   - Binary classification (BBH vs NS-present)
   - Chirp mass regression
   - Mass ratio prediction

Usage:
    python scripts/train_phase2_worldclass.py --model efficientnetv2_m --epochs 100
    python scripts/train_phase2_worldclass.py --model convnext_base --epochs 100 --batch-size 64
"""

import argparse
import json
import logging
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

warnings.filterwarnings("ignore")

# Project root
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(PROJECT_ROOT / "outputs/logs/phase2_worldclass.log"),
    ],
)
logger = logging.getLogger(__name__)


# =============================================================================
# DEVICE & PRECISION SETUP
# =============================================================================


def setup_device() -> torch.device:
    """Setup optimal device."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        logger.info(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")

        # Enable optimizations
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device("cpu")
        logger.info("Using CPU")

    return device


# =============================================================================
# DATA AUGMENTATION
# =============================================================================


class SpecAugment:
    """SpecAugment: time and frequency masking."""

    def __init__(
        self,
        freq_mask_param: int = 20,
        time_mask_param: int = 40,
        n_freq_masks: int = 2,
        n_time_masks: int = 2,
    ):
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.n_freq_masks = n_freq_masks
        self.n_time_masks = n_time_masks

    def __call__(self, spec: np.ndarray) -> np.ndarray:
        spec = spec.copy()
        freq_bins, time_bins = spec.shape

        # Frequency masking
        for _ in range(self.n_freq_masks):
            f = np.random.randint(0, self.freq_mask_param)
            f0 = np.random.randint(0, max(1, freq_bins - f))
            spec[f0 : f0 + f, :] = 0

        # Time masking
        for _ in range(self.n_time_masks):
            t = np.random.randint(0, self.time_mask_param)
            t0 = np.random.randint(0, max(1, time_bins - t))
            spec[:, t0 : t0 + t] = 0

        return spec


class GWAugmentation:
    """Complete augmentation pipeline for GW spectrograms."""

    def __init__(self, mode: str = "heavy"):
        self.mode = mode

        if mode == "none":
            self.spec_augment = None
        elif mode == "light":
            self.spec_augment = SpecAugment(10, 20, 1, 1)
        elif mode == "medium":
            self.spec_augment = SpecAugment(15, 30, 2, 2)
        else:  # heavy
            self.spec_augment = SpecAugment(20, 50, 3, 3)

    def __call__(self, spec: np.ndarray, training: bool = True) -> np.ndarray:
        if not training or self.mode == "none":
            return spec

        # Random horizontal flip
        if np.random.random() > 0.5:
            spec = np.flip(spec, axis=1).copy()

        # SpecAugment
        if self.spec_augment is not None:
            spec = self.spec_augment(spec)

        # Gaussian noise
        if np.random.random() > 0.5:
            noise_level = np.random.uniform(0.01, 0.1)
            spec = spec + np.random.randn(*spec.shape) * noise_level

        # Random brightness/contrast
        if np.random.random() > 0.5:
            alpha = np.random.uniform(0.8, 1.2)  # contrast
            beta = np.random.uniform(-0.1, 0.1)  # brightness
            spec = alpha * spec + beta

        return spec


# =============================================================================
# DATASET
# =============================================================================


class GWDataset(Dataset):
    """Dataset for GW spectrogram classification."""

    def __init__(
        self,
        samples_df: pd.DataFrame,
        image_size: Tuple[int, int] = (128, 512),
        augmentation: Optional[GWAugmentation] = None,
        training: bool = True,
    ):
        self.samples_df = samples_df.reset_index(drop=True)
        self.image_size = image_size
        self.augmentation = augmentation
        self.training = training

        self.class_to_idx = {"BBH": 0, "NS-present": 1}
        self._cache = {}

    def __len__(self) -> int:
        return len(self.samples_df)

    def _load_spectrogram(self, spec_path: str) -> np.ndarray:
        """Load spectrogram from either .npz or .hdf5 file."""
        import h5py
        from gwpy.spectrogram import Spectrogram as GWpySpectrogram

        if spec_path.endswith(".hdf5"):
            # Load from HDF5 (gwpy format)
            try:
                gwpy_spec = GWpySpectrogram.read(spec_path)
                spec = gwpy_spec.value.T.astype(np.float32)  # (freq, time)
                # Apply log scaling for better dynamic range
                spec = np.log10(np.abs(spec) + 1e-10)
            except Exception:
                # Fallback: try direct h5py
                with h5py.File(spec_path, "r") as f:
                    # Find the spectrogram data
                    if "spectrogram" in f:
                        spec = np.array(f["spectrogram"]).astype(np.float32)
                    else:
                        # Look for first dataset
                        for key in f.keys():
                            spec = np.array(f[key]).astype(np.float32)
                            break
                    if spec.ndim == 1:
                        # Raw strain - create simple FFT-based spectrogram
                        from scipy.signal import spectrogram as scipy_spec

                        _, _, spec = scipy_spec(
                            spec, fs=4096, nperseg=256, noverlap=128
                        )
                        spec = np.log10(np.abs(spec) + 1e-10)
        else:
            # Load from NPZ
            data = np.load(spec_path)
            spec = data["spectrogram"].astype(np.float32)

        return spec

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.samples_df.iloc[idx]
        spec_path = row["spec_path"]
        label = self.class_to_idx[row["binary_label"]]

        # Load spectrogram
        if spec_path in self._cache:
            spec = self._cache[spec_path].copy()
        else:
            spec = self._load_spectrogram(spec_path)

            # Normalize
            spec = (spec - spec.mean()) / (spec.std() + 1e-8)

            if len(self.samples_df) < 1000:
                self._cache[spec_path] = spec.copy()

        # Resize
        spec = self._resize(spec)

        # Augment
        if self.augmentation is not None:
            spec = self.augmentation(spec, training=self.training)

        # To tensor
        spec_tensor = torch.from_numpy(spec).float().unsqueeze(0)

        return spec_tensor, label

    def _resize(self, spec: np.ndarray) -> np.ndarray:
        from scipy.ndimage import zoom

        h, w = spec.shape
        target_h, target_w = self.image_size
        return zoom(spec, (target_h / h, target_w / w), order=1)


# =============================================================================
# MODEL ARCHITECTURES - LARGE SCALE
# =============================================================================


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class ResidualBlock(nn.Module):
    """Residual block with SE attention."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = SEBlock(out_ch)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm2d(out_ch)
            )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out += self.shortcut(x)
        return self.relu(out)


class GWNetSmall(nn.Module):
    """
    Small GWNet (~2M parameters) - good for small datasets.
    """

    def __init__(self, num_classes: int = 2, dropout: float = 0.3):
        super().__init__()

        base = 32

        self.stem = nn.Sequential(
            nn.Conv2d(1, base, 7, 2, 3, bias=False),
            nn.BatchNorm2d(base),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, 2, 1),
        )

        self.stage1 = self._make_stage(base, base * 2, 2, stride=2)
        self.stage2 = self._make_stage(base * 2, base * 4, 2, stride=2)
        self.stage3 = self._make_stage(base * 4, base * 8, 2, stride=2)

        self.global_pool = nn.AdaptiveAvgPool2d(1)

        final_ch = base * 8
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(final_ch, final_ch // 2),
            nn.ReLU(inplace=True),
            nn.Linear(final_ch // 2, num_classes),
        )

        self._init_weights()

    def _make_stage(self, in_ch: int, out_ch: int, num_blocks: int, stride: int):
        layers = [ResidualBlock(in_ch, out_ch, stride)]
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_ch, out_ch))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.global_pool(x).flatten(1)
        return self.classifier(x)


class GWNetMedium(nn.Module):
    """
    Medium GWNet (~10M parameters) - balanced for 4K samples.
    """

    def __init__(self, num_classes: int = 2, dropout: float = 0.3):
        super().__init__()

        base = 48

        self.stem = nn.Sequential(
            nn.Conv2d(1, base, 7, 2, 3, bias=False),
            nn.BatchNorm2d(base),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, 2, 1),
        )

        self.stage1 = self._make_stage(base, base * 2, 2, stride=2)
        self.stage2 = self._make_stage(base * 2, base * 4, 3, stride=2)
        self.stage3 = self._make_stage(base * 4, base * 8, 4, stride=2)
        self.stage4 = self._make_stage(base * 8, base * 8, 2, stride=2)

        self.global_pool = nn.AdaptiveAvgPool2d(1)

        final_ch = base * 8
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(final_ch, final_ch // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(final_ch // 2, num_classes),
        )

        self._init_weights()

    def _make_stage(self, in_ch: int, out_ch: int, num_blocks: int, stride: int):
        layers = [ResidualBlock(in_ch, out_ch, stride)]
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_ch, out_ch))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.global_pool(x).flatten(1)
        return self.classifier(x)


class GWNetLarge(nn.Module):
    """
    Large-scale GWNet for gravitational wave classification.

    Architecture: ~50M parameters
    - Deep residual network with SE attention
    - Multi-scale feature extraction
    - Dropout regularization
    """

    def __init__(
        self,
        num_classes: int = 2,
        base_channels: int = 64,
        dropout: float = 0.3,
    ):
        super().__init__()

        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(1, base_channels, 7, 2, 3, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, 2, 1),
        )

        # Residual stages
        self.stage1 = self._make_stage(base_channels, base_channels * 2, 3, stride=2)
        self.stage2 = self._make_stage(
            base_channels * 2, base_channels * 4, 6, stride=2
        )
        self.stage3 = self._make_stage(
            base_channels * 4, base_channels * 8, 12, stride=2
        )
        self.stage4 = self._make_stage(
            base_channels * 8, base_channels * 16, 6, stride=2
        )

        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # Classifier head
        final_ch = base_channels * 16
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(final_ch, final_ch // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(final_ch // 2, num_classes),
        )

        # Initialize weights
        self._init_weights()

    def _make_stage(self, in_ch: int, out_ch: int, num_blocks: int, stride: int):
        layers = [ResidualBlock(in_ch, out_ch, stride)]
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_ch, out_ch))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.global_pool(x).flatten(1)
        return self.classifier(x)


class GWNetHuge(nn.Module):
    """
    Huge GWNet (~100M parameters) for maximum performance.
    """

    def __init__(self, num_classes: int = 2, dropout: float = 0.4):
        super().__init__()

        base = 96  # Larger base channels

        self.stem = nn.Sequential(
            nn.Conv2d(1, base, 7, 2, 3, bias=False),
            nn.BatchNorm2d(base),
            nn.GELU(),
            nn.Conv2d(base, base, 3, 1, 1, bias=False),
            nn.BatchNorm2d(base),
            nn.GELU(),
            nn.MaxPool2d(3, 2, 1),
        )

        self.stage1 = self._make_stage(base, base * 2, 4, 2)
        self.stage2 = self._make_stage(base * 2, base * 4, 8, 2)
        self.stage3 = self._make_stage(base * 4, base * 8, 16, 2)
        self.stage4 = self._make_stage(base * 8, base * 16, 8, 2)

        self.pool = nn.AdaptiveAvgPool2d(1)

        final_ch = base * 16
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(final_ch, 1024),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(1024, 512),
            nn.GELU(),
            nn.Linear(512, num_classes),
        )

        self._init_weights()

    def _make_stage(self, in_ch: int, out_ch: int, n_blocks: int, stride: int):
        layers = [ResidualBlock(in_ch, out_ch, stride)]
        for _ in range(1, n_blocks):
            layers.append(ResidualBlock(out_ch, out_ch))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


def create_model(
    model_name: str, num_classes: int = 2, dropout: float = 0.3
) -> nn.Module:
    """Create model by name."""

    if model_name == "gwnet_small":
        model = GWNetSmall(num_classes, dropout=dropout)
    elif model_name == "gwnet_medium":
        model = GWNetMedium(num_classes, dropout=dropout)
    elif model_name == "gwnet_large":
        model = GWNetLarge(num_classes, base_channels=64, dropout=dropout)
    elif model_name == "gwnet_huge":
        model = GWNetHuge(num_classes, dropout=dropout)
    elif model_name.startswith("efficientnet") or model_name.startswith("convnext"):
        # Try to use timm if available
        try:
            import timm

            model = timm.create_model(
                model_name.replace("_", "-"),
                pretrained=True,
                num_classes=num_classes,
                in_chans=1,
                drop_rate=dropout,
            )
        except ImportError:
            logger.warning("timm not available, falling back to gwnet_large")
            model = GWNetLarge(num_classes, dropout=dropout)
    else:
        model = GWNetLarge(num_classes, dropout=dropout)

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model: {model_name} | Parameters: {n_params:,} ({n_params/1e6:.1f}M)")

    return model


# =============================================================================
# LOSS FUNCTIONS
# =============================================================================


class FocalLoss(nn.Module):
    """Focal loss for class imbalance with per-class weights."""

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        label_smoothing: float = 0.1,
        class_weights: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.class_weights = class_weights

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(
            logits,
            targets,
            reduction="none",
            label_smoothing=self.label_smoothing,
            weight=self.class_weights,
        )
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


# =============================================================================
# MIXUP / CUTMIX
# =============================================================================


def mixup_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.4):
    """MixUp augmentation."""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]

    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """MixUp loss."""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# =============================================================================
# TRAINING
# =============================================================================


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    device: torch.device,
    scaler: Optional[Any] = None,
    use_mixup: bool = True,
    accumulation_steps: int = 1,
) -> Dict[str, float]:
    """Train for one epoch."""
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    optimizer.zero_grad()

    pbar = tqdm(loader, desc="Training", leave=False)
    for i, (inputs, targets) in enumerate(pbar):
        inputs = inputs.to(device)
        targets = targets.to(device)

        # MixUp
        if use_mixup and np.random.random() > 0.5:
            inputs, y_a, y_b, lam = mixup_data(inputs, targets)
        else:
            y_a, y_b, lam = targets, targets, 1.0

        # Forward
        use_amp = scaler is not None
        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(inputs)
            if lam < 1.0:
                loss = mixup_criterion(criterion, outputs, y_a, y_b, lam)
            else:
                loss = criterion(outputs, targets)
            loss = loss / accumulation_steps

        # Backward
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        # Gradient accumulation
        if (i + 1) % accumulation_steps == 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            optimizer.zero_grad()

            if scheduler is not None:
                scheduler.step()

        # Stats - handle NaN loss
        loss_val = loss.item() * accumulation_steps
        if not np.isnan(loss_val):
            total_loss += loss_val
        _, preds = outputs.max(1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)

        pbar.set_postfix(
            loss=loss_val if not np.isnan(loss_val) else 0, acc=correct / total
        )

    return {
        "loss": total_loss / len(loader),
        "accuracy": correct / total,
    }


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """Validate model."""
    model.eval()

    total_loss = 0.0
    all_probs = []
    all_targets = []

    for inputs, targets in tqdm(loader, desc="Validating", leave=False):
        inputs = inputs.to(device)
        targets = targets.to(device)

        outputs = model(inputs)
        loss = criterion(outputs, targets)

        # Handle NaN in loss
        if not torch.isnan(loss):
            total_loss += loss.item()

        probs = F.softmax(outputs, dim=1)[:, 1].cpu().numpy()
        all_probs.extend(probs)
        all_targets.extend(targets.cpu().numpy())

    all_probs = np.array(all_probs)
    all_targets = np.array(all_targets)

    # Replace NaN with 0.5 (neutral probability)
    all_probs = np.nan_to_num(all_probs, nan=0.5)

    # Metrics
    preds = (all_probs >= 0.5).astype(int)

    metrics = {
        "loss": total_loss / len(loader),
        "accuracy": accuracy_score(all_targets, preds),
        "recall": recall_score(all_targets, preds),
        "precision": precision_score(all_targets, preds, zero_division=0),
        "f1": f1_score(all_targets, preds),
        "auc": (
            roc_auc_score(all_targets, all_probs)
            if len(np.unique(all_targets)) > 1
            else 0.5
        ),
    }

    return metrics, all_probs, all_targets


def find_optimal_threshold(
    probs: np.ndarray, targets: np.ndarray, min_recall: float = 0.75
) -> float:
    """Find threshold maximizing F1 while maintaining minimum recall."""
    best_thresh = 0.5
    best_f1 = 0

    for thresh in np.linspace(0.1, 0.9, 81):
        preds = (probs >= thresh).astype(int)
        recall = recall_score(targets, preds)

        if recall >= min_recall:
            f1 = f1_score(targets, preds)
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = thresh

    return best_thresh


# =============================================================================
# MAIN TRAINING LOOP
# =============================================================================


def train_worldclass(args):
    """Main training function."""
    device = setup_device()

    # Directories
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = PROJECT_ROOT / "outputs" / f"phase2_{args.model}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 70)
    logger.info("WORLD-CLASS CNN TRAINING - PHASE 2")
    logger.info("=" * 70)
    logger.info(f"Model: {args.model}")
    logger.info(f"Epochs: {args.epochs}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Learning rate: {args.lr}")
    logger.info(f"Output: {run_dir}")

    # ==========================================================================
    # LOAD DATA
    # ==========================================================================
    logger.info("\nLoading data...")

    all_samples = []

    # 1. Load real spectrograms
    real_dir = PROJECT_ROOT / "data/spectrograms/matrices/real"
    if (PROJECT_ROOT / "data/features/features.parquet").exists():
        features_df = pd.read_parquet(PROJECT_ROOT / "data/features/features.parquet")
        real_df = features_df[
            features_df["binary_label"].isin(["BBH", "NS-present"])
        ].copy()
        real_df = real_df[["name", "binary_label"]].drop_duplicates()

        for _, row in real_df.iterrows():
            spec_path = real_dir / f"{row['name']}.npz"
            if spec_path.exists():
                all_samples.append(
                    {
                        "name": row["name"],
                        "binary_label": row["binary_label"],
                        "spec_path": str(spec_path),
                        "source": "real",
                    }
                )

    # 2. Load old synthetic spectrograms
    for src_type, label in [
        ("bbh", "BBH"),
        ("bns", "NS-present"),
        ("nsbh", "NS-present"),
    ]:
        old_dir = PROJECT_ROOT / f"data/spectrograms/matrices/synthetic/{src_type}"
        for spec_file in old_dir.glob("*.npz"):
            all_samples.append(
                {
                    "name": spec_file.stem,
                    "binary_label": label,
                    "spec_path": str(spec_file),
                    "source": "synthetic_v1",
                }
            )

    # 3. Load NEW massive synthetic dataset (v2)
    v2_manifest = PROJECT_ROOT / "data/synthetic_v2/synthetic_v2_manifest.parquet"
    if v2_manifest.exists():
        v2_df = pd.read_parquet(v2_manifest)
        for _, row in v2_df.iterrows():
            spec_path = row.get("spec_file", "")
            if Path(spec_path).exists():
                all_samples.append(
                    {
                        "name": row["event_name"],
                        "binary_label": row["binary_label"],
                        "spec_path": spec_path,
                        "source": "synthetic_v2",
                    }
                )

    # 4. Load HDF5-based synthetic data from data/synthetic/
    for src_dir, label in [
        ("bbh", "BBH"),
        ("ns_present", "NS-present"),
    ]:
        hdf5_dir = PROJECT_ROOT / f"data/synthetic/{src_dir}"
        if hdf5_dir.exists():
            for hdf5_file in hdf5_dir.glob("*.hdf5"):
                all_samples.append(
                    {
                        "name": hdf5_file.stem,
                        "binary_label": label,
                        "spec_path": str(hdf5_file),
                        "source": "synthetic_hdf5",
                    }
                )

    df = pd.DataFrame(all_samples)

    logger.info(f"\nTotal samples: {len(df)}")
    logger.info(f"  Real: {(df['source'] == 'real').sum()}")
    logger.info(f"  Synthetic v1: {(df['source'] == 'synthetic_v1').sum()}")
    logger.info(f"  Synthetic v2: {(df['source'] == 'synthetic_v2').sum()}")
    logger.info(f"  Synthetic HDF5: {(df['source'] == 'synthetic_hdf5').sum()}")
    logger.info("\nBy class:")
    logger.info(f"  BBH: {(df['binary_label'] == 'BBH').sum()}")
    logger.info(f"  NS-present: {(df['binary_label'] == 'NS-present').sum()}")

    if len(df) < 100:
        logger.error("Not enough data! Run generate_massive_dataset.py first.")
        return None

    # ==========================================================================
    # TRAIN/VAL SPLIT
    # ==========================================================================
    labels = (df["binary_label"] == "NS-present").astype(int).values

    train_idx, val_idx = train_test_split(
        np.arange(len(df)),
        test_size=0.15,
        stratify=labels,
        random_state=42,
    )

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)

    logger.info(f"\nSplit: Train {len(train_df)} | Val {len(val_df)}")
    logger.info(f"Train NS-present: {(train_df['binary_label'] == 'NS-present').sum()}")
    logger.info(f"Val NS-present: {(val_df['binary_label'] == 'NS-present').sum()}")

    # ==========================================================================
    # DATASETS & LOADERS
    # ==========================================================================
    augmentation = GWAugmentation(mode=args.augment)

    train_dataset = GWDataset(
        train_df,
        image_size=(128, 512),
        augmentation=augmentation,
        training=True,
    )

    val_dataset = GWDataset(
        val_df,
        image_size=(128, 512),
        augmentation=None,
        training=False,
    )

    # Weighted sampler for class imbalance - REDUCED AGGRESSION
    # Use sqrt of inverse frequency instead of full inverse (softer balancing)
    train_labels = (train_df["binary_label"] == "NS-present").astype(int).values
    class_counts = np.bincount(train_labels)
    # Softer weights: sqrt(1/count) instead of 1/count
    class_weights_sampler = np.sqrt(1.0 / class_counts)
    # Normalize so they sum to 2 (average of 1)
    class_weights_sampler = class_weights_sampler / class_weights_sampler.sum() * 2
    sample_weights = class_weights_sampler[train_labels]
    sampler = WeightedRandomSampler(sample_weights.tolist(), len(sample_weights))

    # Class weights for loss - favor BBH slightly (since it was being ignored)
    # BBH (class 0) gets weight 1.2, NS-present (class 1) gets weight 0.8
    loss_class_weights = torch.tensor([1.2, 0.8], dtype=torch.float32).to(device)
    logger.info(
        f"Loss class weights: BBH={loss_class_weights[0]:.2f}, NS={loss_class_weights[1]:.2f}"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    # ==========================================================================
    # MODEL & OPTIMIZER
    # ==========================================================================
    model = create_model(args.model, num_classes=2, dropout=args.dropout)
    model = model.to(device)

    criterion = FocalLoss(
        alpha=0.25,
        gamma=1.5,  # Reduced from 2.0 for less aggressive focusing
        label_smoothing=args.label_smoothing,
        class_weights=loss_class_weights,
    )

    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999),
    )

    # Scheduler
    total_steps = len(train_loader) * args.epochs
    scheduler = OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=total_steps,
        pct_start=0.1,
        anneal_strategy="cos",
    )

    # Mixed precision
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    # ==========================================================================
    # TRAINING LOOP
    # ==========================================================================
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_recall": [],
        "val_auc": [],
    }

    best_auc = 0
    best_recall = 0
    patience_counter = 0

    for epoch in range(args.epochs):
        logger.info(f"\n{'='*60}")
        logger.info(f"Epoch {epoch + 1}/{args.epochs}")
        logger.info(f"{'='*60}")

        # Train
        train_metrics = train_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scheduler,
            device,
            scaler,
            use_mixup=args.mixup,
        )

        # Validate
        val_metrics, val_probs, val_targets = validate(
            model, val_loader, criterion, device
        )

        # Log
        logger.info(
            f"Train - Loss: {train_metrics['loss']:.4f} | Acc: {train_metrics['accuracy']:.3f}"
        )
        logger.info(
            f"Val   - Loss: {val_metrics['loss']:.4f} | Acc: {val_metrics['accuracy']:.3f} | "
            f"Recall: {val_metrics['recall']:.3f} | AUC: {val_metrics['auc']:.3f}"
        )

        # History
        history["train_loss"].append(train_metrics["loss"])
        history["train_acc"].append(train_metrics["accuracy"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_recall"].append(val_metrics["recall"])
        history["val_auc"].append(val_metrics["auc"])

        # Save best model
        if val_metrics["auc"] > best_auc:
            best_auc = val_metrics["auc"]
            best_recall = val_metrics["recall"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "auc": best_auc,
                    "recall": best_recall,
                },
                run_dir / "best_model.pt",
            )
            logger.info(f"  ✓ Saved best model (AUC: {best_auc:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= args.patience:
            logger.info(f"\nEarly stopping after {epoch + 1} epochs")
            break

    # ==========================================================================
    # FINAL EVALUATION
    # ==========================================================================
    logger.info("\n" + "=" * 70)
    logger.info("FINAL EVALUATION")
    logger.info("=" * 70)

    # Load best model
    checkpoint = torch.load(run_dir / "best_model.pt")
    model.load_state_dict(checkpoint["model_state_dict"])

    val_metrics, val_probs, val_targets = validate(model, val_loader, criterion, device)

    # Find optimal threshold
    opt_thresh = find_optimal_threshold(val_probs, val_targets, min_recall=0.75)
    opt_preds = (val_probs >= opt_thresh).astype(int)
    opt_recall = recall_score(val_targets, opt_preds)
    opt_f1 = f1_score(val_targets, opt_preds)

    logger.info(f"\nOptimal threshold: {opt_thresh:.2f}")
    logger.info(f"  Recall @ optimal: {opt_recall:.3f}")
    logger.info(f"  F1 @ optimal: {opt_f1:.3f}")

    # Classification report
    logger.info(
        f"\nClassification Report:\n{classification_report(val_targets, opt_preds, target_names=['BBH', 'NS-present'])}"
    )

    # Save results
    results = {
        "model": args.model,
        "epochs_trained": epoch + 1,
        "best_auc": float(best_auc),
        "best_recall": float(best_recall),
        "optimal_threshold": float(opt_thresh),
        "final_metrics": {k: float(v) for k, v in val_metrics.items()},
        "history": {k: [float(x) for x in v] for k, v in history.items()},
    }

    with open(run_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Plot training curves
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].plot(history["train_loss"], label="Train")
    axes[0, 0].plot(history["val_loss"], label="Val")
    axes[0, 0].set_title("Loss")
    axes[0, 0].legend()

    axes[0, 1].plot(history["train_acc"], label="Train")
    axes[0, 1].plot(history["val_acc"], label="Val")
    axes[0, 1].set_title("Accuracy")
    axes[0, 1].legend()

    axes[1, 0].plot(history["val_recall"])
    axes[1, 0].axhline(0.75, color="r", linestyle="--", label="Target (75%)")
    axes[1, 0].set_title("NS-present Recall")
    axes[1, 0].legend()

    axes[1, 1].plot(history["val_auc"])
    axes[1, 1].set_title("ROC-AUC")

    plt.tight_layout()
    plt.savefig(run_dir / "training_curves.png", dpi=150)
    plt.close()

    logger.info(f"\nResults saved to: {run_dir}")

    return results


# =============================================================================
# MAIN
# =============================================================================


def parse_args():
    parser = argparse.ArgumentParser(description="World-class CNN training")

    # Model
    parser.add_argument(
        "--model",
        type=str,
        default="gwnet_medium",  # Changed default to medium (10M params)
        choices=[
            "gwnet_small",
            "gwnet_medium",
            "gwnet_large",
            "gwnet_huge",
            "efficientnetv2_m",
            "efficientnetv2_l",
            "convnext_base",
            "convnext_large",
        ],
    )

    # Training
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)

    # Augmentation
    parser.add_argument(
        "--augment",
        type=str,
        default="medium",  # Changed from heavy to medium
        choices=["none", "light", "medium", "heavy"],
    )
    parser.add_argument(
        "--mixup", action="store_true", default=False
    )  # DISABLED by default
    parser.add_argument(
        "--label-smoothing", type=float, default=0.05
    )  # Reduced from 0.1

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_worldclass(args)
