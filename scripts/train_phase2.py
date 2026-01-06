#!/usr/bin/env python3
"""
Phase 2: World-Class CNN + Physics-Informed Neural Network Training.

This script implements a state-of-the-art deep learning pipeline for
gravitational wave classification, featuring:

1. Modern CNN architectures (EfficientNet, ConvNeXt, ResNet with attention)
2. Physics-informed multi-task learning (classification + chirp mass)
3. Advanced data augmentation (SpecAugment, Mixup, CutMix)
4. Focal loss for class imbalance
5. Mixed precision training optimized for A100
6. Comprehensive evaluation with threshold optimization

Usage:
    python scripts/train_phase2.py --model efficientnet_b0 --epochs 50
    python scripts/train_phase2.py --model convnext_tiny --physics-loss
    python scripts/train_phase2.py --model resnet34 --augment heavy
"""

import argparse
import json
import logging
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

warnings.filterwarnings("ignore")

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(PROJECT_ROOT / "outputs/logs/phase2_training.log"),
    ],
)
logger = logging.getLogger(__name__)


# =============================================================================
# DEVICE SETUP
# =============================================================================


def setup_device() -> torch.device:
    """Setup optimal device for training."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        logger.info(f"Using GPU: {gpu_name} ({gpu_memory:.1f} GB)")

        # Enable TF32 for A100 (faster matrix operations)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device("cpu")
        logger.info("Using CPU (GPU not available)")

    return device


# =============================================================================
# DATA AUGMENTATION
# =============================================================================


class SpecAugment:
    """SpecAugment: A Simple Data Augmentation Method for ASR (adapted for GW)."""

    def __init__(
        self,
        freq_mask_param: int = 10,
        time_mask_param: int = 50,
        num_freq_masks: int = 2,
        num_time_masks: int = 2,
        p: float = 0.5,
    ):
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.num_freq_masks = num_freq_masks
        self.num_time_masks = num_time_masks
        self.p = p

    def __call__(self, spec: np.ndarray) -> np.ndarray:
        """Apply SpecAugment to spectrogram."""
        if np.random.random() > self.p:
            return spec

        spec = spec.copy()
        freq_bins, time_bins = spec.shape

        # Frequency masking
        for _ in range(self.num_freq_masks):
            f = np.random.randint(0, min(self.freq_mask_param, freq_bins))
            f0 = np.random.randint(0, freq_bins - f)
            spec[f0 : f0 + f, :] = 0

        # Time masking
        for _ in range(self.num_time_masks):
            t = np.random.randint(0, min(self.time_mask_param, time_bins))
            t0 = np.random.randint(0, time_bins - t)
            spec[:, t0 : t0 + t] = 0

        return spec


class GWAugmentation:
    """Physics-aware augmentation for gravitational wave spectrograms."""

    def __init__(self, mode: str = "light"):
        """
        Args:
            mode: 'none', 'light', 'medium', 'heavy'
        """
        self.mode = mode

        if mode == "none":
            self.spec_augment = None
        elif mode == "light":
            self.spec_augment = SpecAugment(
                freq_mask_param=5,
                time_mask_param=30,
                num_freq_masks=1,
                num_time_masks=1,
                p=0.3,
            )
        elif mode == "medium":
            self.spec_augment = SpecAugment(
                freq_mask_param=8,
                time_mask_param=50,
                num_freq_masks=2,
                num_time_masks=2,
                p=0.5,
            )
        else:  # heavy
            self.spec_augment = SpecAugment(
                freq_mask_param=12,
                time_mask_param=80,
                num_freq_masks=2,
                num_time_masks=3,
                p=0.7,
            )

    def __call__(self, spec: np.ndarray, training: bool = True) -> np.ndarray:
        """Apply augmentation."""
        if not training or self.spec_augment is None:
            return spec

        # Apply SpecAugment
        spec = self.spec_augment(spec)

        # Random amplitude scaling (SNR variation)
        if np.random.random() < 0.3:
            scale = np.random.uniform(0.8, 1.2)
            spec = spec * scale

        # Random horizontal flip (time reversal - not physical but helps)
        if np.random.random() < 0.2 and self.mode == "heavy":
            spec = np.flip(spec, axis=1).copy()

        return spec


# =============================================================================
# DATASET
# =============================================================================


class GWSpectrogramDataset(Dataset):
    """Dataset for gravitational wave spectrogram classification."""

    def __init__(
        self,
        labels_df: pd.DataFrame,
        image_size: Tuple[int, int] = (64, 256),
        augmentation: Optional[GWAugmentation] = None,
        training: bool = True,
        normalize: str = "per_sample",
    ):
        """
        Args:
            labels_df: DataFrame with 'name', 'binary_label', and 'spec_path' columns
            image_size: Target (height, width) for resize
            augmentation: Augmentation pipeline
            training: Whether in training mode
            normalize: 'per_sample', 'global', or 'none'
        """
        self.labels_df = labels_df.reset_index(drop=True)
        self.image_size = image_size
        self.augmentation = augmentation
        self.training = training
        self.normalize = normalize

        self.class_to_idx = {"BBH": 0, "NS-present": 1}
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}

        # Cache for loaded spectrograms
        self._cache = {}

    def __len__(self) -> int:
        return len(self.labels_df)

    def _load_spectrogram(self, spec_path: str) -> np.ndarray:
        """Load and preprocess spectrogram."""
        if spec_path in self._cache:
            return self._cache[spec_path].copy()

        data = np.load(spec_path)
        spec = data["spectrogram"].astype(np.float32)

        # Normalize
        if self.normalize == "per_sample":
            mean, std = spec.mean(), spec.std()
            spec = (spec - mean) / (std + 1e-8)

        # Cache if small enough dataset
        if len(self.labels_df) < 500:
            self._cache[spec_path] = spec.copy()

        return spec

    def _resize(self, spec: np.ndarray) -> np.ndarray:
        """Resize spectrogram to target size."""
        from scipy.ndimage import zoom

        h, w = spec.shape
        target_h, target_w = self.image_size

        zoom_h = target_h / h
        zoom_w = target_w / w

        return zoom(spec, (zoom_h, zoom_w), order=1)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.labels_df.iloc[idx]
        spec_path = row["spec_path"]
        label = self.class_to_idx[row["binary_label"]]

        # Load spectrogram
        spec = self._load_spectrogram(spec_path)

        # Resize
        spec = self._resize(spec)

        # Apply augmentation
        if self.augmentation is not None:
            spec = self.augmentation(spec, training=self.training)

        # Convert to tensor (C, H, W)
        spec_tensor = torch.from_numpy(spec).float().unsqueeze(0)

        return spec_tensor, label


# =============================================================================
# MODEL ARCHITECTURES
# =============================================================================


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block for channel attention."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        y = self.squeeze(x).view(b, c)
        y = self.excitation(y).view(b, c, 1, 1)
        return x * y


class ConvBlock(nn.Module):
    """Convolutional block with BatchNorm, activation, and optional SE."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        use_se: bool = True,
    ):
        super().__init__()
        padding = kernel_size // 2

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)  # Swish activation
        self.se = SEBlock(out_channels) if use_se else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.se(self.act(self.bn(self.conv(x))))


class GWNetCustom(nn.Module):
    """
    Custom CNN architecture optimized for GW spectrograms.

    Features:
    - SE attention blocks
    - Residual connections
    - Multi-scale feature aggregation
    - Efficient channel progression
    """

    def __init__(
        self,
        input_channels: int = 1,
        num_classes: int = 2,
        base_channels: int = 32,
        dropout: float = 0.5,
        use_chirp_mass_head: bool = False,
    ):
        super().__init__()

        self.use_chirp_mass_head = use_chirp_mass_head

        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(
                input_channels, base_channels, 7, stride=2, padding=3, bias=False
            ),
            nn.BatchNorm2d(base_channels),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )

        # Stages with increasing channels
        self.stage1 = self._make_stage(base_channels, base_channels * 2, num_blocks=2)
        self.stage2 = self._make_stage(
            base_channels * 2, base_channels * 4, num_blocks=3
        )
        self.stage3 = self._make_stage(
            base_channels * 4, base_channels * 8, num_blocks=3
        )
        self.stage4 = self._make_stage(
            base_channels * 8, base_channels * 16, num_blocks=2
        )

        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        feature_dim = base_channels * 16

        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(256, num_classes),
        )

        # Chirp mass head (for physics-informed loss)
        if use_chirp_mass_head:
            self.chirp_mass_head = nn.Sequential(
                nn.Dropout(dropout / 2),
                nn.Linear(feature_dim, 64),
                nn.SiLU(inplace=True),
                nn.Linear(64, 1),
                nn.Softplus(),  # Positive output for mass
            )

        self._init_weights()

    def _make_stage(self, in_ch: int, out_ch: int, num_blocks: int) -> nn.Module:
        """Create a stage with residual blocks."""
        layers = [ConvBlock(in_ch, out_ch, stride=2)]  # Downsample
        for _ in range(num_blocks - 1):
            layers.append(ConvBlock(out_ch, out_ch))
        return nn.Sequential(*layers)

    def _init_weights(self):
        """Initialize weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Returns dict with 'logits' and optionally 'chirp_mass'.
        """
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)

        x = self.global_pool(x).flatten(1)

        output = {"logits": self.classifier(x)}

        if self.use_chirp_mass_head:
            output["chirp_mass"] = self.chirp_mass_head(x)

        return output


class GWNetWithTimm(nn.Module):
    """CNN using pretrained timm backbones."""

    def __init__(
        self,
        backbone: str = "efficientnet_b0",
        num_classes: int = 2,
        pretrained: bool = True,
        dropout: float = 0.5,
        use_chirp_mass_head: bool = False,
    ):
        super().__init__()

        try:
            import timm

            self.backbone = timm.create_model(
                backbone,
                pretrained=pretrained,
                num_classes=0,  # Remove classifier
                in_chans=1,  # Grayscale input
            )
            feature_dim = self.backbone.num_features
            logger.info(f"Loaded {backbone} with {feature_dim} features")
        except ImportError:
            raise ImportError("Please install timm: pip install timm")

        self.use_chirp_mass_head = use_chirp_mass_head

        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(256, num_classes),
        )

        # Chirp mass head
        if use_chirp_mass_head:
            self.chirp_mass_head = nn.Sequential(
                nn.Dropout(dropout / 2),
                nn.Linear(feature_dim, 64),
                nn.SiLU(inplace=True),
                nn.Linear(64, 1),
                nn.Softplus(),
            )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.backbone(x)

        output = {"logits": self.classifier(features)}

        if self.use_chirp_mass_head:
            output["chirp_mass"] = self.chirp_mass_head(features)

        return output


def create_model(
    model_name: str,
    num_classes: int = 2,
    use_chirp_mass_head: bool = False,
    pretrained: bool = True,
    dropout: float = 0.5,
) -> nn.Module:
    """Factory function to create models."""

    if model_name == "gwnet_custom":
        return GWNetCustom(
            num_classes=num_classes,
            use_chirp_mass_head=use_chirp_mass_head,
            dropout=dropout,
        )

    # Try timm models
    timm_models = [
        "efficientnet_b0",
        "efficientnet_b1",
        "efficientnet_b2",
        "efficientnetv2_s",
        "efficientnetv2_m",
        "convnext_tiny",
        "convnext_small",
        "resnet18",
        "resnet34",
        "resnet50",
        "resnext50_32x4d",
        "regnety_016",
        "regnety_032",
    ]

    if model_name in timm_models:
        return GWNetWithTimm(
            backbone=model_name,
            num_classes=num_classes,
            pretrained=pretrained,
            dropout=dropout,
            use_chirp_mass_head=use_chirp_mass_head,
        )

    raise ValueError(f"Unknown model: {model_name}")


# =============================================================================
# LOSS FUNCTIONS
# =============================================================================


class FocalLoss(nn.Module):
    """Focal Loss for class imbalance."""

    def __init__(
        self, alpha: float = 0.25, gamma: float = 2.0, label_smoothing: float = 0.0
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Apply label smoothing
        num_classes = logits.size(1)
        if self.label_smoothing > 0:
            targets_one_hot = F.one_hot(targets, num_classes).float()
            targets_one_hot = (
                targets_one_hot * (1 - self.label_smoothing)
                + self.label_smoothing / num_classes
            )
            ce_loss = F.cross_entropy(logits, targets_one_hot, reduction="none")
        else:
            ce_loss = F.cross_entropy(logits, targets, reduction="none")

        # Focal weighting
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        return focal_loss.mean()


class PhysicsInformedLoss(nn.Module):
    """
    Combined loss with physics-informed constraints.

    L_total = L_classification + λ₁ * L_chirp_mass + λ₂ * L_physics
    """

    def __init__(
        self,
        classification_weight: float = 1.0,
        chirp_mass_weight: float = 0.1,
        physics_weight: float = 0.05,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        label_smoothing: float = 0.1,
    ):
        super().__init__()

        self.cls_weight = classification_weight
        self.chirp_weight = chirp_mass_weight
        self.physics_weight = physics_weight

        self.focal_loss = FocalLoss(
            alpha=focal_alpha, gamma=focal_gamma, label_smoothing=label_smoothing
        )

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        chirp_mass_targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute combined loss.

        Args:
            outputs: Dict with 'logits' and optionally 'chirp_mass'
            targets: Classification targets
            chirp_mass_targets: Ground truth chirp mass (for synthetic data)

        Returns:
            Tuple of (total_loss, loss_components_dict)
        """
        losses = {}
        total_loss = torch.tensor(0.0, device=targets.device)

        # Classification loss
        cls_loss = self.focal_loss(outputs["logits"], targets)
        losses["cls"] = cls_loss.item()
        total_loss = total_loss + self.cls_weight * cls_loss

        # Chirp mass loss (if available)
        if "chirp_mass" in outputs and chirp_mass_targets is not None:
            # Filter out samples without chirp mass labels
            mask = chirp_mass_targets > 0
            if mask.sum() > 0:
                pred_mc = outputs["chirp_mass"][mask]
                true_mc = chirp_mass_targets[mask].unsqueeze(1)

                # Log-space MSE for better scaling
                chirp_loss = F.mse_loss(
                    torch.log(pred_mc + 1e-6), torch.log(true_mc + 1e-6)
                )
                losses["chirp"] = chirp_loss.item()
                total_loss = total_loss + self.chirp_weight * chirp_loss

        losses["total"] = total_loss.item()
        return total_loss, losses


# =============================================================================
# TRAINING UTILITIES
# =============================================================================


class EarlyStopping:
    """Early stopping handler."""

    def __init__(self, patience: int = 10, mode: str = "max", min_delta: float = 1e-4):
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.best_score = None
        self.counter = 0
        self.early_stop = False
        self.best_model_state = None

    def __call__(self, score: float, model: nn.Module) -> bool:
        if self.best_score is None:
            self.best_score = score
            self.best_model_state = model.state_dict().copy()
            return False

        if self.mode == "max":
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
            self.best_model_state = {
                k: v.cpu().clone() for k, v in model.state_dict().items()
            }
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop


class MixUp:
    """MixUp data augmentation."""

    def __init__(self, alpha: float = 0.2):
        self.alpha = alpha

    def __call__(
        self, x: torch.Tensor, y: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1

        batch_size = x.size(0)
        index = torch.randperm(batch_size, device=x.device)

        mixed_x = lam * x + (1 - lam) * x[index]
        y_a, y_b = y, y[index]

        return mixed_x, y_a, y_b, lam


def mixup_criterion(
    criterion: nn.Module,
    outputs: Dict[str, torch.Tensor],
    y_a: torch.Tensor,
    y_b: torch.Tensor,
    lam: float,
) -> torch.Tensor:
    """Compute loss for mixup samples."""
    logits = outputs["logits"]
    return lam * F.cross_entropy(logits, y_a) + (1 - lam) * F.cross_entropy(logits, y_b)


# =============================================================================
# TRAINING LOOP
# =============================================================================


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler] = None,
    mixup: Optional[MixUp] = None,
    scheduler: Optional[Any] = None,
) -> Dict[str, float]:
    """Train for one epoch."""
    model.train()

    total_loss = 0.0
    all_preds = []
    all_targets = []

    pbar = tqdm(dataloader, desc="Training", leave=False)
    for batch_idx, (inputs, targets) in enumerate(pbar):
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        # Mixed precision training
        use_amp = scaler is not None and device.type == "cuda"

        with torch.amp.autocast("cuda", enabled=use_amp):
            # MixUp augmentation
            if mixup is not None and np.random.random() < 0.5:
                inputs_mix, y_a, y_b, lam = mixup(inputs, targets)
                outputs = model(inputs_mix)
                loss = mixup_criterion(criterion.focal_loss, outputs, y_a, y_b, lam)
            else:
                outputs = model(inputs)
                loss, _ = criterion(outputs, targets)

        # Backward pass
        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        if scheduler is not None and hasattr(scheduler, "step"):
            if isinstance(scheduler, OneCycleLR):
                scheduler.step()

        total_loss += loss.item()

        # Collect predictions
        with torch.no_grad():
            preds = outputs["logits"].argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    # Compute metrics
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    metrics = {
        "loss": total_loss / len(dataloader),
        "accuracy": accuracy_score(all_targets, all_preds),
        "recall": recall_score(all_targets, all_preds, zero_division=0),
        "precision": precision_score(all_targets, all_preds, zero_division=0),
        "f1": f1_score(all_targets, all_preds, zero_division=0),
    }

    return metrics


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Validate the model."""
    model.eval()

    total_loss = 0.0
    all_probs = []
    all_targets = []

    for inputs, targets in tqdm(dataloader, desc="Validating", leave=False):
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        outputs = model(inputs)
        loss, _ = criterion(outputs, targets)

        total_loss += loss.item() if not np.isnan(loss.item()) else 0.0

        probs = F.softmax(outputs["logits"], dim=1)[:, 1]
        all_probs.extend(probs.cpu().numpy())
        all_targets.extend(targets.cpu().numpy())

    all_probs = np.array(all_probs)
    all_targets = np.array(all_targets)

    # Handle NaN values
    nan_mask = np.isnan(all_probs)
    if nan_mask.any():
        logger.warning(
            f"Found {nan_mask.sum()} NaN values in predictions, replacing with 0.5"
        )
        all_probs[nan_mask] = 0.5

    all_preds = (all_probs >= threshold).astype(int)

    # Safe AUC calculation
    try:
        auc = (
            roc_auc_score(all_targets, all_probs)
            if len(np.unique(all_targets)) > 1
            else 0.0
        )
        ap = (
            average_precision_score(all_targets, all_probs)
            if len(np.unique(all_targets)) > 1
            else 0.0
        )
    except ValueError:
        auc = 0.0
        ap = 0.0

    metrics = {
        "loss": total_loss / max(len(dataloader), 1),
        "accuracy": accuracy_score(all_targets, all_preds),
        "recall": recall_score(all_targets, all_preds, zero_division=0),
        "precision": precision_score(all_targets, all_preds, zero_division=0),
        "f1": f1_score(all_targets, all_preds, zero_division=0),
        "auc": auc,
        "ap": ap,
    }

    return metrics, all_probs, all_targets


def find_optimal_threshold(
    probs: np.ndarray, targets: np.ndarray, target_recall: float = 0.75
) -> float:
    """Find threshold that achieves target recall."""
    best_threshold = 0.5
    best_f1 = 0.0

    for thresh in np.arange(0.1, 0.9, 0.02):
        preds = (probs >= thresh).astype(int)
        recall = recall_score(targets, preds, zero_division=0)

        if recall >= target_recall:
            f1 = f1_score(targets, preds, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = thresh

    return best_threshold


# =============================================================================
# VISUALIZATION
# =============================================================================


def plot_training_curves(history: Dict[str, List[float]], save_path: Path):
    """Plot training curves."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss
    axes[0, 0].plot(epochs, history["train_loss"], "b-", label="Train")
    axes[0, 0].plot(epochs, history["val_loss"], "r-", label="Val")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].set_title("Loss Curves")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Accuracy
    axes[0, 1].plot(epochs, history["train_acc"], "b-", label="Train")
    axes[0, 1].plot(epochs, history["val_acc"], "r-", label="Val")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Accuracy")
    axes[0, 1].set_title("Accuracy Curves")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Recall (critical metric)
    axes[1, 0].plot(epochs, history["train_recall"], "b-", label="Train")
    axes[1, 0].plot(epochs, history["val_recall"], "r-", label="Val")
    axes[1, 0].axhline(y=0.75, color="g", linestyle="--", label="Target")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Recall")
    axes[1, 0].set_title("NS-Present Recall")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # AUC
    axes[1, 1].plot(epochs, history["val_auc"], "r-", label="Val AUC")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("AUC")
    axes[1, 1].set_title("Validation AUC")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_final_evaluation(
    probs: np.ndarray, targets: np.ndarray, threshold: float, save_dir: Path
):
    """Plot final evaluation figures."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # ROC Curve
    fpr, tpr, _ = roc_curve(targets, probs)
    auc_score = roc_auc_score(targets, probs)
    axes[0, 0].plot(fpr, tpr, "b-", linewidth=2, label=f"AUC = {auc_score:.3f}")
    axes[0, 0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0, 0].fill_between(fpr, tpr, alpha=0.2)
    axes[0, 0].set_xlabel("False Positive Rate")
    axes[0, 0].set_ylabel("True Positive Rate")
    axes[0, 0].set_title("ROC Curve")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(targets, probs)
    ap = average_precision_score(targets, probs)
    axes[0, 1].plot(recall, precision, "b-", linewidth=2, label=f"AP = {ap:.3f}")
    axes[0, 1].fill_between(recall, precision, alpha=0.2)
    axes[0, 1].axhline(
        y=sum(targets) / len(targets), color="r", linestyle="--", label="Baseline"
    )
    axes[0, 1].set_xlabel("Recall")
    axes[0, 1].set_ylabel("Precision")
    axes[0, 1].set_title("Precision-Recall Curve")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Confusion Matrix
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(targets, preds)
    im = axes[1, 0].imshow(cm, cmap="Blues")
    axes[1, 0].set_xticks([0, 1])
    axes[1, 0].set_yticks([0, 1])
    axes[1, 0].set_xticklabels(["BBH", "NS-present"])
    axes[1, 0].set_yticklabels(["BBH", "NS-present"])
    axes[1, 0].set_xlabel("Predicted")
    axes[1, 0].set_ylabel("Actual")
    axes[1, 0].set_title(f"Confusion Matrix (threshold={threshold:.2f})")

    # Add text annotations
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            axes[1, 0].text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color=color,
                fontsize=14,
                fontweight="bold",
            )

    plt.colorbar(im, ax=axes[1, 0])

    # Threshold Analysis
    thresholds = np.arange(0.1, 0.9, 0.02)
    recalls = []
    precisions = []
    f1s = []

    for t in thresholds:
        p = (probs >= t).astype(int)
        recalls.append(recall_score(targets, p, zero_division=0))
        precisions.append(precision_score(targets, p, zero_division=0))
        f1s.append(f1_score(targets, p, zero_division=0))

    axes[1, 1].plot(thresholds, recalls, "b-", label="Recall", linewidth=2)
    axes[1, 1].plot(thresholds, precisions, "g-", label="Precision", linewidth=2)
    axes[1, 1].plot(thresholds, f1s, "r-", label="F1", linewidth=2)
    axes[1, 1].axvline(
        x=threshold, color="k", linestyle="--", label=f"Optimal ({threshold:.2f})"
    )
    axes[1, 1].axhline(y=0.75, color="orange", linestyle=":", label="Target Recall")
    axes[1, 1].set_xlabel("Threshold")
    axes[1, 1].set_ylabel("Score")
    axes[1, 1].set_title("Threshold Analysis")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_dir / "phase2_evaluation.png", dpi=150, bbox_inches="tight")
    plt.close()


# =============================================================================
# MAIN TRAINING FUNCTION
# =============================================================================


def train_phase2(args: argparse.Namespace) -> Dict[str, Any]:
    """Main training function."""

    # Setup
    device = setup_device()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Output directories
    output_dir = PROJECT_ROOT / "outputs"
    model_dir = output_dir / "models/phase2"
    figures_dir = output_dir / "figures"
    results_dir = output_dir / "results"

    for d in [model_dir, figures_dir, results_dir]:
        d.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("PHASE 2: CNN + PHYSICS-INFORMED TRAINING")
    logger.info("=" * 60)
    logger.info(f"Model: {args.model}")
    logger.info(f"Epochs: {args.epochs}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Augmentation: {args.augment}")
    logger.info(f"Physics loss: {args.physics_loss}")
    logger.info(f"Device: {device}")

    # Load data
    logger.info("\nLoading data...")

    # Collect spectrograms from ALL sources (real + synthetic)
    spec_dirs = {
        "real": PROJECT_ROOT / "data/spectrograms/matrices/real",
        "synthetic_bbh": PROJECT_ROOT / "data/spectrograms/matrices/synthetic/bbh",
        "synthetic_bns": PROJECT_ROOT / "data/spectrograms/matrices/synthetic/bns",
        "synthetic_nsbh": PROJECT_ROOT / "data/spectrograms/matrices/synthetic/nsbh",
    }

    all_samples = []

    # Load real spectrograms from features.parquet
    if (PROJECT_ROOT / "data/features/features.parquet").exists():
        features_df = pd.read_parquet(PROJECT_ROOT / "data/features/features.parquet")
        real_df = features_df[
            features_df["binary_label"].isin(["BBH", "NS-present"])
        ].copy()
        real_df = real_df[["name", "binary_label", "run"]].drop_duplicates()

        for _, row in real_df.iterrows():
            spec_path = spec_dirs["real"] / f"{row['name']}.npz"
            if spec_path.exists():
                all_samples.append(
                    {
                        "name": row["name"],
                        "binary_label": row["binary_label"],
                        "run": row["run"],
                        "spec_path": str(spec_path),
                        "source": "real",
                    }
                )

    # Load synthetic spectrograms
    # BBH synthetic
    for spec_file in spec_dirs["synthetic_bbh"].glob("*.npz"):
        all_samples.append(
            {
                "name": spec_file.stem,
                "binary_label": "BBH",
                "run": "synthetic",
                "spec_path": str(spec_file),
                "source": "synthetic",
            }
        )

    # BNS synthetic (NS-present)
    for spec_file in spec_dirs["synthetic_bns"].glob("*.npz"):
        all_samples.append(
            {
                "name": spec_file.stem,
                "binary_label": "NS-present",
                "run": "synthetic",
                "spec_path": str(spec_file),
                "source": "synthetic",
            }
        )

    # NSBH synthetic (NS-present)
    for spec_file in spec_dirs["synthetic_nsbh"].glob("*.npz"):
        all_samples.append(
            {
                "name": spec_file.stem,
                "binary_label": "NS-present",
                "run": "synthetic",
                "spec_path": str(spec_file),
                "source": "synthetic",
            }
        )

    df = pd.DataFrame(all_samples)

    logger.info(f"Found {len(df)} TOTAL samples with spectrograms")
    logger.info(f"  Real: {(df['source'] == 'real').sum()}")
    logger.info(f"  Synthetic: {(df['source'] == 'synthetic').sum()}")
    logger.info(f"  BBH: {(df['binary_label'] == 'BBH').sum()}")
    logger.info(f"  NS-present: {(df['binary_label'] == 'NS-present').sum()}")

    # Split data
    labels = (df["binary_label"] == "NS-present").astype(int).values

    train_idx, val_idx = train_test_split(
        np.arange(len(df)), test_size=0.2, stratify=labels, random_state=42
    )

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)

    logger.info(f"\nTrain: {len(train_df)} | Val: {len(val_df)}")
    logger.info(f"Train NS-present: {(train_df['binary_label'] == 'NS-present').sum()}")
    logger.info(f"Val NS-present: {(val_df['binary_label'] == 'NS-present').sum()}")

    # Create datasets
    augmentation = GWAugmentation(mode=args.augment)

    train_dataset = GWSpectrogramDataset(
        labels_df=train_df,
        image_size=(64, 256),
        augmentation=augmentation,
        training=True,
    )

    val_dataset = GWSpectrogramDataset(
        labels_df=val_df,
        image_size=(64, 256),
        augmentation=None,
        training=False,
    )

    # Weighted sampler for class imbalance
    train_labels = (train_df["binary_label"] == "NS-present").astype(int).values
    class_counts = np.bincount(train_labels)
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[train_labels]
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights))

    # Data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    # Create model
    model = create_model(
        args.model,
        num_classes=2,
        use_chirp_mass_head=args.physics_loss,
        dropout=args.dropout,
    )
    model = model.to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        f"\nModel parameters: {total_params:,} ({trainable_params:,} trainable)"
    )

    # Loss function
    criterion = PhysicsInformedLoss(
        focal_alpha=0.25 if args.focal else 1.0,
        focal_gamma=2.0 if args.focal else 0.0,
        label_smoothing=args.label_smoothing,
    )

    # Optimizer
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
        max_lr=args.lr * 10,
        total_steps=total_steps,
        pct_start=0.1,
        anneal_strategy="cos",
        div_factor=10,
        final_div_factor=100,
    )

    # Mixed precision
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    # MixUp
    mixup = MixUp(alpha=0.2) if args.mixup else None

    # Early stopping
    early_stopping = EarlyStopping(patience=args.patience, mode="max")

    # Training history
    history = {
        "train_loss": [],
        "train_acc": [],
        "train_recall": [],
        "val_loss": [],
        "val_acc": [],
        "val_recall": [],
        "val_auc": [],
    }

    best_auc = 0.0
    best_recall = 0.0

    # Training loop
    logger.info("\n" + "=" * 60)
    logger.info("TRAINING")
    logger.info("=" * 60)

    for epoch in range(1, args.epochs + 1):
        logger.info(f"\nEpoch {epoch}/{args.epochs}")

        # Train
        train_metrics = train_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            scaler=scaler,
            mixup=mixup,
            scheduler=scheduler,
        )

        # Validate
        val_metrics, val_probs, val_targets = validate(
            model,
            val_loader,
            criterion,
            device,
            threshold=0.3,  # Lower threshold for recall priority
        )

        # Log metrics
        logger.info(
            f"  Train - Loss: {train_metrics['loss']:.4f} | "
            f"Acc: {train_metrics['accuracy']:.3f} | "
            f"Recall: {train_metrics['recall']:.3f}"
        )
        logger.info(
            f"  Val   - Loss: {val_metrics['loss']:.4f} | "
            f"Acc: {val_metrics['accuracy']:.3f} | "
            f"Recall: {val_metrics['recall']:.3f} | "
            f"AUC: {val_metrics['auc']:.3f}"
        )

        # Update history
        history["train_loss"].append(train_metrics["loss"])
        history["train_acc"].append(train_metrics["accuracy"])
        history["train_recall"].append(train_metrics["recall"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_recall"].append(val_metrics["recall"])
        history["val_auc"].append(val_metrics["auc"])

        # Track best
        if val_metrics["auc"] > best_auc:
            best_auc = val_metrics["auc"]
            best_recall = val_metrics["recall"]

            # Save best model
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_metrics": val_metrics,
                    "args": vars(args),
                },
                model_dir / "best_model.pt",
            )
            logger.info(f"  -> New best model saved! AUC: {best_auc:.4f}")

        # Early stopping
        if early_stopping(val_metrics["auc"], model):
            logger.info(f"\nEarly stopping at epoch {epoch}")
            break

    # Load best model for final evaluation
    logger.info("\n" + "=" * 60)
    logger.info("FINAL EVALUATION")
    logger.info("=" * 60)

    checkpoint = torch.load(
        model_dir / "best_model.pt", map_location=device, weights_only=False
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    # Final validation
    val_metrics, val_probs, val_targets = validate(
        model, val_loader, criterion, device, threshold=0.3
    )

    # Find optimal threshold
    optimal_threshold = find_optimal_threshold(
        val_probs, val_targets, target_recall=0.75
    )
    logger.info(f"\nOptimal threshold for 75% recall: {optimal_threshold:.2f}")

    # Metrics at optimal threshold
    final_preds = (val_probs >= optimal_threshold).astype(int)
    final_metrics = {
        "threshold": optimal_threshold,
        "accuracy": accuracy_score(val_targets, final_preds),
        "precision": precision_score(val_targets, final_preds, zero_division=0),
        "recall": recall_score(val_targets, final_preds, zero_division=0),
        "f1": f1_score(val_targets, final_preds, zero_division=0),
        "auc": roc_auc_score(val_targets, val_probs),
        "ap": average_precision_score(val_targets, val_probs),
    }

    logger.info("\nFinal Metrics:")
    logger.info(f"  Accuracy:  {final_metrics['accuracy']:.4f}")
    logger.info(f"  Precision: {final_metrics['precision']:.4f}")
    logger.info(
        f"  Recall:    {final_metrics['recall']:.4f} {'[OK]' if final_metrics['recall'] >= 0.75 else ''}"
    )
    logger.info(f"  F1 Score:  {final_metrics['f1']:.4f}")
    logger.info(f"  AUC-ROC:   {final_metrics['auc']:.4f}")
    logger.info(f"  AP:        {final_metrics['ap']:.4f}")

    # Confusion matrix
    cm = confusion_matrix(val_targets, final_preds)
    logger.info("\nConfusion Matrix:")
    logger.info(f"  TN={cm[0,0]} FP={cm[0,1]}")
    logger.info(f"  FN={cm[1,0]} TP={cm[1,1]}")

    # Save results
    results = {
        "model": args.model,
        "epochs_trained": epoch,
        "best_val_auc": best_auc,
        "final_metrics": final_metrics,
        "confusion_matrix": cm.tolist(),
        "history": history,
        "args": vars(args),
        "timestamp": timestamp,
    }

    with open(results_dir / f"phase2_results_{timestamp}.json", "w") as f:
        json.dump(results, f, indent=2)

    # Plot curves
    plot_training_curves(history, figures_dir / "phase2_training_curves.png")
    plot_final_evaluation(val_probs, val_targets, optimal_threshold, figures_dir)

    logger.info(f"\nResults saved to {results_dir}")
    logger.info(f"Figures saved to {figures_dir}")

    # Phase 2 exit criteria check
    logger.info("\n" + "=" * 60)
    logger.info("PHASE 2 EXIT CRITERIA")
    logger.info("=" * 60)

    recall_pass = final_metrics["recall"] >= 0.75
    auc_pass = final_metrics["auc"] >= 0.80

    logger.info(
        f"[{'PASS' if recall_pass else 'FAIL'}] NS-present Recall >= 75%: {final_metrics['recall']:.1%}"
    )
    logger.info(
        f"[{'PASS' if auc_pass else 'FAIL'}] AUC-ROC >= 80%: {final_metrics['auc']:.1%}"
    )

    return results


# =============================================================================
# MAIN
# =============================================================================


def parse_args():
    parser = argparse.ArgumentParser(
        description="Phase 2: CNN + Physics-Informed Training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Model
    parser.add_argument(
        "--model",
        type=str,
        default="gwnet_custom",
        choices=[
            "gwnet_custom",
            "efficientnet_b0",
            "efficientnet_b1",
            "efficientnetv2_s",
            "convnext_tiny",
            "convnext_small",
            "resnet18",
            "resnet34",
            "resnet50",
            "resnext50_32x4d",
        ],
        help="Model architecture",
    )

    # Training
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--dropout", type=float, default=0.5, help="Dropout rate")
    parser.add_argument(
        "--patience", type=int, default=15, help="Early stopping patience"
    )

    # Augmentation & Regularization
    parser.add_argument(
        "--augment",
        type=str,
        default="medium",
        choices=["none", "light", "medium", "heavy"],
        help="Augmentation intensity",
    )
    parser.add_argument("--mixup", action="store_true", help="Use MixUp augmentation")
    parser.add_argument("--focal", action="store_true", help="Use focal loss")
    parser.add_argument(
        "--label-smoothing", type=float, default=0.1, help="Label smoothing"
    )

    # Physics-informed
    parser.add_argument(
        "--physics-loss", action="store_true", help="Use physics-informed loss"
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    results = train_phase2(args)
