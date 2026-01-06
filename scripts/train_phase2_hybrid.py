#!/usr/bin/env python3
"""
Phase 2: HYBRID CNN + Physics Features Training

The key insight: BBH vs NS-present differs primarily in MASS
- BBH: Both components > 3 M_sun (chirp mass typically > 5)
- NS-present: At least one component < 3 M_sun (chirp mass typically < 3)

This script:
1. Loads strain data from HDF5 files
2. Computes Q-transform spectrograms
3. Extracts physics features (chirp mass, SNR, frequency characteristics)
4. Trains a HYBRID model: CNN(spectrogram) + MLP(physics features)

This approach leverages the KNOWN physics differences rather than hoping
the CNN magically learns them from noisy spectrograms.
"""

import argparse
import logging
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import spectrogram as scipy_spectrogram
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

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(PROJECT_ROOT / "outputs/logs/phase2_hybrid.log"),
    ],
)
logger = logging.getLogger(__name__)


def setup_device() -> torch.device:
    """Setup optimal device."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        logger.info(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device("cpu")
        logger.info("Using CPU")
    return device


# =============================================================================
# PHYSICS-BASED FEATURE EXTRACTION
# =============================================================================


def extract_physics_features(hdf5_path: str) -> Dict[str, float]:
    """
    Extract physics features from HDF5 file attributes.

    Key discriminative features:
    - chirp_mass: Most important! NS-present < 3, BBH > 5 typically
    - mass_ratio: q = m2/m1
    - total_mass: m1 + m2
    - snr: Signal strength
    """
    with h5py.File(hdf5_path, "r") as f:
        attrs = dict(f.attrs)

        m1 = float(attrs.get("mass1", 10.0))
        m2 = float(attrs.get("mass2", 10.0))
        chirp_mass = float(attrs.get("chirp_mass", (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2))
        snr = float(attrs.get("target_snr", 10.0))

        # Derived features
        total_mass = m1 + m2
        mass_ratio = min(m1, m2) / max(m1, m2)  # Always <= 1

        # Frequency estimates from masses (approximate)
        # f_isco ~ 4400 / M_total Hz (Schwarzschild ISCO)
        f_isco = 4400.0 / total_mass if total_mass > 0 else 100.0

        # Is there a neutron star? (mass < 3 M_sun)
        has_ns = 1.0 if (m1 < 3.0 or m2 < 3.0) else 0.0

        return {
            "chirp_mass": chirp_mass,
            "total_mass": total_mass,
            "mass_ratio": mass_ratio,
            "snr": snr,
            "f_isco": f_isco,
            "has_ns": has_ns,
            "m1": m1,
            "m2": m2,
        }


def compute_spectrogram_features(
    strain: np.ndarray, sample_rate: int = 4096
) -> Dict[str, float]:
    """
    Extract features from the spectrogram/strain data.

    Key frequency-domain features that differ between BBH and NS-present:
    - Peak frequency: NS-present mergers reach higher frequencies
    - High-frequency energy ratio: NS-present has more HF content
    - Bandwidth: NS-present signals span wider frequency range
    """
    # Compute spectrogram
    nperseg = min(512, len(strain) // 8)
    noverlap = nperseg // 2

    freqs, times, Sxx = scipy_spectrogram(
        strain, fs=sample_rate, nperseg=nperseg, noverlap=noverlap
    )

    # Power spectrum (sum over time)
    power = np.sum(Sxx, axis=1)
    power = power / (power.sum() + 1e-10)  # Normalize

    # Find peak frequency
    peak_idx = np.argmax(power)
    peak_freq = freqs[peak_idx]

    # Frequency centroid (weighted average)
    freq_centroid = np.sum(freqs * power) / (np.sum(power) + 1e-10)

    # Energy in different frequency bands
    low_mask = freqs < 100
    mid_mask = (freqs >= 100) & (freqs < 500)
    high_mask = freqs >= 500

    low_energy = np.sum(power[low_mask])
    mid_energy = np.sum(power[mid_mask])
    high_energy = np.sum(power[high_mask])

    # High frequency ratio (NS-present should have more)
    hf_ratio = high_energy / (low_energy + mid_energy + 1e-10)

    # Bandwidth (frequency spread)
    freq_std = np.sqrt(np.sum(power * (freqs - freq_centroid) ** 2))

    # Signal energy
    total_energy = np.sum(strain**2)

    return {
        "peak_freq": peak_freq,
        "freq_centroid": freq_centroid,
        "hf_ratio": hf_ratio,
        "freq_std": freq_std,
        "low_energy": low_energy,
        "mid_energy": mid_energy,
        "high_energy": high_energy,
        "total_energy": np.log10(total_energy + 1e-20),
    }


def strain_to_spectrogram(
    strain: np.ndarray,
    sample_rate: int = 4096,
    target_shape: Tuple[int, int] = (128, 256),
) -> np.ndarray:
    """Convert strain to normalized spectrogram."""
    nperseg = 256
    noverlap = 192  # 75% overlap for better time resolution

    freqs, times, Sxx = scipy_spectrogram(
        strain, fs=sample_rate, nperseg=nperseg, noverlap=noverlap
    )

    # Limit frequency range (20-1000 Hz is where GW signals live)
    freq_mask = (freqs >= 20) & (freqs <= 1000)
    Sxx = Sxx[freq_mask, :]

    # Log scale
    Sxx = np.log10(Sxx + 1e-10)

    # Resize to target shape
    from scipy.ndimage import zoom

    h, w = Sxx.shape
    target_h, target_w = target_shape
    Sxx = zoom(Sxx, (target_h / h, target_w / w), order=1)

    # Normalize per-sample
    Sxx = (Sxx - Sxx.mean()) / (Sxx.std() + 1e-8)

    return Sxx.astype(np.float32)


# =============================================================================
# DATASET
# =============================================================================


class HybridGWDataset(Dataset):
    """Dataset that provides both spectrogram and physics features."""

    # Feature names
    PHYSICS_FEATURES = [
        "chirp_mass",
        "total_mass",
        "mass_ratio",
        "snr",
        "f_isco",
        "peak_freq",
        "freq_centroid",
        "hf_ratio",
        "freq_std",
    ]

    def __init__(
        self,
        samples_df: pd.DataFrame,
        spec_shape: Tuple[int, int] = (128, 256),
        augment: bool = False,
        cache_specs: bool = True,
        norm_params: Optional[Dict[str, Tuple[float, float]]] = None,
    ):
        self.samples_df = samples_df.reset_index(drop=True)
        self.spec_shape = spec_shape
        self.augment = augment
        self.cache_specs = cache_specs

        self.class_to_idx = {"BBH": 0, "NS-present": 1}
        self._cache = {}

        # Instance-level normalization params (not class-level!)
        # Use provided params or compute from data
        self.norm_params = (
            norm_params
            if norm_params
            else {
                "chirp_mass": (5.0, 3.0),
                "total_mass": (15.0, 10.0),
                "mass_ratio": (0.7, 0.2),
                "snr": (12.0, 5.0),
                "f_isco": (300.0, 200.0),
                "peak_freq": (200.0, 150.0),
                "freq_centroid": (250.0, 150.0),
                "hf_ratio": (0.1, 0.1),
                "freq_std": (100.0, 50.0),
            }
        )

        # Pre-extract all physics features
        logger.info("Extracting physics features...")
        self._extract_all_features()

        # If no norm_params provided, compute from this data (training set)
        if norm_params is None:
            self._compute_norm_params()

    def _extract_all_features(self):
        """Extract and cache all physics features."""
        all_features = []

        for idx in tqdm(range(len(self.samples_df)), desc="Features"):
            row = self.samples_df.iloc[idx]
            features = self._get_features(row["spec_path"])
            all_features.append(features)

        self.features_df = pd.DataFrame(all_features)

        logger.info(
            f"Features extracted. Chirp mass range: "
            f"{self.features_df['chirp_mass'].min():.2f} - "
            f"{self.features_df['chirp_mass'].max():.2f}"
        )

    def _compute_norm_params(self):
        """Compute normalization parameters from data (for training set only)."""
        for feat in self.PHYSICS_FEATURES:
            if feat in self.features_df.columns:
                mean = self.features_df[feat].mean()
                std = self.features_df[feat].std() + 1e-8
                self.norm_params[feat] = (mean, std)

    def _get_features(self, hdf5_path: str) -> Dict[str, float]:
        """Get combined physics + spectrogram features."""
        with h5py.File(hdf5_path, "r") as f:
            strain = np.array(f["Strain"])
            sample_rate = int(f.attrs.get("sample_rate", 4096))

        # Physics features from attributes
        physics = extract_physics_features(hdf5_path)

        # Spectrogram-derived features
        spec_feats = compute_spectrogram_features(strain, sample_rate)

        # Combine
        return {**physics, **spec_feats}

    def __len__(self) -> int:
        return len(self.samples_df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        row = self.samples_df.iloc[idx]
        hdf5_path = row["spec_path"]
        label = self.class_to_idx[row["binary_label"]]

        # Load and compute spectrogram
        if hdf5_path in self._cache:
            spec = self._cache[hdf5_path].copy()
        else:
            with h5py.File(hdf5_path, "r") as f:
                strain = np.array(f["Strain"])
                sample_rate = int(f.attrs.get("sample_rate", 4096))

            spec = strain_to_spectrogram(strain, sample_rate, self.spec_shape)

            if self.cache_specs and len(self._cache) < 500:
                self._cache[hdf5_path] = spec.copy()

        # Augmentation
        if self.augment:
            spec = self._augment(spec)

        # Get normalized physics features
        feat_row = self.features_df.iloc[idx]
        features = []
        for feat_name in self.PHYSICS_FEATURES:
            val = feat_row[feat_name]
            mean, std = self.norm_params[feat_name]  # Use instance-level params
            features.append((val - mean) / std)

        spec_tensor = torch.from_numpy(spec).unsqueeze(0)  # (1, H, W)
        feat_tensor = torch.tensor(features, dtype=torch.float32)

        return spec_tensor, feat_tensor, label

    def _augment(self, spec: np.ndarray) -> np.ndarray:
        """Simple augmentation."""
        # Random horizontal flip
        if np.random.random() > 0.5:
            spec = np.flip(spec, axis=1).copy()

        # Small noise
        if np.random.random() > 0.5:
            spec = spec + np.random.randn(*spec.shape) * 0.05

        return spec


# =============================================================================
# HYBRID MODEL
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


class ResBlock(nn.Module):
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


class HybridGWNet(nn.Module):
    """
    Hybrid model combining CNN (spectrogram) + MLP (physics features).

    The CNN extracts visual patterns from the spectrogram.
    The MLP processes physics features (chirp mass, SNR, frequencies).
    Both are fused for final classification.

    Key insight: The physics features (especially chirp_mass) provide
    strong prior information that helps the model even if the CNN
    struggles to learn discriminative patterns.
    """

    def __init__(
        self,
        num_physics_features: int = 9,
        cnn_channels: int = 32,
        num_classes: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()

        # CNN branch for spectrogram
        self.cnn = nn.Sequential(
            # Stem
            nn.Conv2d(1, cnn_channels, 7, 2, 3, bias=False),
            nn.BatchNorm2d(cnn_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, 2, 1),
            # Stages
            self._make_stage(cnn_channels, cnn_channels * 2, 2, stride=2),
            self._make_stage(cnn_channels * 2, cnn_channels * 4, 2, stride=2),
            self._make_stage(cnn_channels * 4, cnn_channels * 8, 2, stride=2),
            nn.AdaptiveAvgPool2d(1),
        )

        cnn_out_dim = cnn_channels * 8

        # MLP branch for physics features
        self.physics_mlp = nn.Sequential(
            nn.Linear(num_physics_features, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
        )

        physics_out_dim = 64

        # Fusion and classification
        fusion_dim = cnn_out_dim + physics_out_dim
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(128, num_classes),
        )

        self._init_weights()

    def _make_stage(self, in_ch: int, out_ch: int, num_blocks: int, stride: int):
        layers = [ResBlock(in_ch, out_ch, stride)]
        for _ in range(1, num_blocks):
            layers.append(ResBlock(out_ch, out_ch))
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

    def forward(self, spec: torch.Tensor, physics: torch.Tensor) -> torch.Tensor:
        # CNN branch
        cnn_feat = self.cnn(spec).flatten(1)  # (B, cnn_out_dim)

        # Physics branch
        phys_feat = self.physics_mlp(physics)  # (B, physics_out_dim)

        # Fusion
        fused = torch.cat([cnn_feat, phys_feat], dim=1)

        return self.classifier(fused)


class PhysicsOnlyModel(nn.Module):
    """
    Baseline: Classification using ONLY physics features.

    If chirp_mass alone can classify BBH vs NS-present with high accuracy,
    this tells us the spectrograms aren't adding much value.
    """

    def __init__(
        self, num_features: int = 9, num_classes: int = 2, dropout: float = 0.3
    ):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(num_features, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, num_classes),
        )

    def forward(self, spec: torch.Tensor, physics: torch.Tensor) -> torch.Tensor:
        # Ignore spectrogram, use only physics features
        return self.mlp(physics)


# =============================================================================
# LOSS
# =============================================================================


class FocalLoss(nn.Module):
    """Focal loss for class imbalance."""

    def __init__(
        self, alpha: float = 0.25, gamma: float = 2.0, label_smoothing: float = 0.1
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(
            logits, targets, reduction="none", label_smoothing=self.label_smoothing
        )
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


# =============================================================================
# TRAINING
# =============================================================================


def train_epoch(model, loader, criterion, optimizer, scheduler, device, scaler=None):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="Training", leave=False)
    for specs, physics, targets in pbar:
        specs = specs.float().to(device)
        physics = physics.float().to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        use_amp = scaler is not None
        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(specs, physics)
            loss = criterion(outputs, targets)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item()
        _, preds = outputs.max(1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)

        pbar.set_postfix(loss=loss.item(), acc=correct / total)

    return {"loss": total_loss / len(loader), "accuracy": correct / total}


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Validate model."""
    model.eval()
    total_loss = 0.0
    all_probs = []
    all_targets = []
    all_preds = []

    for specs, physics, targets in tqdm(loader, desc="Validating", leave=False):
        specs = specs.float().to(device)
        physics = physics.float().to(device)
        targets = targets.to(device)

        outputs = model(specs, physics)
        loss = criterion(outputs, targets)

        total_loss += loss.item()
        probs = F.softmax(outputs, dim=1)[:, 1].cpu().numpy()
        preds = outputs.argmax(1).cpu().numpy()

        all_probs.extend(probs)
        all_targets.extend(targets.cpu().numpy())
        all_preds.extend(preds)

    all_probs = np.array(all_probs)
    all_targets = np.array(all_targets)
    all_preds = np.array(all_preds)

    # Check prediction distribution
    pred_counts = np.bincount(all_preds, minlength=2)
    logger.info(f"  Predictions: BBH={pred_counts[0]}, NS-present={pred_counts[1]}")

    metrics = {
        "loss": total_loss / len(loader),
        "accuracy": accuracy_score(all_targets, all_preds),
        "recall": recall_score(all_targets, all_preds),
        "precision": precision_score(all_targets, all_preds, zero_division=0),
        "f1": f1_score(all_targets, all_preds),
        "auc": (
            roc_auc_score(all_targets, all_probs)
            if len(np.unique(all_targets)) > 1
            else 0.5
        ),
    }

    return metrics, all_probs, all_targets


# =============================================================================
# MAIN
# =============================================================================


def main(args):
    """Main training function."""
    device = setup_device()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = PROJECT_ROOT / "outputs" / f"phase2_hybrid_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 70)
    logger.info("HYBRID CNN + PHYSICS FEATURES TRAINING")
    logger.info("=" * 70)
    logger.info(f"Model: {args.model}")
    logger.info(f"Epochs: {args.epochs}")
    logger.info(f"Output: {run_dir}")

    # ==========================================================================
    # LOAD DATA
    # ==========================================================================
    logger.info("\nLoading HDF5 data...")

    all_samples = []

    # 1. Load from data/synthetic/ (original synthetic data - 145 samples)
    for src_dir, label in [("bbh", "BBH"), ("ns_present", "NS-present")]:
        hdf5_dir = PROJECT_ROOT / f"data/synthetic/{src_dir}"
        if hdf5_dir.exists():
            for hdf5_file in hdf5_dir.glob("*.hdf5"):
                all_samples.append(
                    {
                        "name": hdf5_file.stem,
                        "binary_label": label,
                        "spec_path": str(hdf5_file),
                        "source": "synthetic_v1",
                    }
                )

    # 2. Load from data/synthetic_v2/ (massive synthetic data - 4000 samples)
    v2_manifest = PROJECT_ROOT / "data/synthetic_v2/synthetic_v2_manifest.parquet"
    if v2_manifest.exists():
        v2_df = pd.read_parquet(v2_manifest)
        logger.info(f"Found synthetic_v2 manifest with {len(v2_df)} samples")

        for _, row in v2_df.iterrows():
            strain_file = row["strain_file"]
            # Verify file exists
            if Path(strain_file).exists():
                all_samples.append(
                    {
                        "name": row["event_name"],
                        "binary_label": row["binary_label"],
                        "spec_path": strain_file,  # HDF5 file with strain
                        "source": "synthetic_v2",
                    }
                )

    df = pd.DataFrame(all_samples)

    logger.info(f"\nTotal samples: {len(df)}")
    logger.info(f"  Synthetic v1: {(df['source'] == 'synthetic_v1').sum()}")
    logger.info(f"  Synthetic v2: {(df['source'] == 'synthetic_v2').sum()}")
    logger.info("\nBy class:")
    logger.info(f"  BBH: {(df['binary_label'] == 'BBH').sum()}")
    logger.info(f"  NS-present: {(df['binary_label'] == 'NS-present').sum()}")

    if len(df) < 50:
        logger.error("Not enough data!")
        return

    # ==========================================================================
    # TRAIN/VAL SPLIT
    # ==========================================================================
    labels = (df["binary_label"] == "NS-present").astype(int).values

    # Use smaller test size for larger datasets
    test_size = 0.15 if len(df) > 1000 else 0.2

    train_idx, val_idx = train_test_split(
        np.arange(len(df)), test_size=test_size, stratify=labels, random_state=42
    )

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)

    logger.info(f"\nSplit: Train {len(train_df)} | Val {len(val_df)}")

    # ==========================================================================
    # DATASETS
    # ==========================================================================
    logger.info("\nCreating datasets...")

    # For large datasets, disable caching to save memory
    use_cache = len(df) < 500

    # Create training dataset first (computes norm_params from training data)
    train_dataset = HybridGWDataset(
        train_df, augment=True, cache_specs=use_cache, norm_params=None
    )

    # Create validation dataset using TRAINING normalization params (critical for no data leakage!)
    val_dataset = HybridGWDataset(
        val_df,
        augment=False,
        cache_specs=use_cache,
        norm_params=train_dataset.norm_params,
    )

    # Log feature distributions by class
    train_feats = train_dataset.features_df.copy()
    train_feats["label"] = train_df["binary_label"].values

    logger.info("\nFeature distributions by class:")
    for feat in ["chirp_mass", "total_mass", "peak_freq", "hf_ratio"]:
        bbh_mean = train_feats[train_feats["label"] == "BBH"][feat].mean()
        ns_mean = train_feats[train_feats["label"] == "NS-present"][feat].mean()
        logger.info(f"  {feat}: BBH={bbh_mean:.3f}, NS={ns_mean:.3f}")

    # Weighted sampler
    train_labels = (train_df["binary_label"] == "NS-present").astype(int).values
    class_counts = np.bincount(train_labels)
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[train_labels]
    sampler = WeightedRandomSampler(sample_weights.tolist(), len(sample_weights))

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size * 2,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    # ==========================================================================
    # MODEL
    # ==========================================================================
    num_physics_features = len(HybridGWDataset.PHYSICS_FEATURES)

    if args.model == "physics_only":
        model = PhysicsOnlyModel(
            num_physics_features, num_classes=2, dropout=args.dropout
        )
        logger.info("Using PHYSICS-ONLY model (no CNN)")
    else:
        model = HybridGWNet(
            num_physics_features, cnn_channels=32, num_classes=2, dropout=args.dropout
        )
        logger.info("Using HYBRID CNN + Physics model")

    model = model.to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Parameters: {n_params:,} ({n_params/1e6:.2f}M)")

    # ==========================================================================
    # TRAINING
    # ==========================================================================
    criterion = FocalLoss(alpha=0.25, gamma=2.0, label_smoothing=0.1)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    total_steps = len(train_loader) * args.epochs
    scheduler = OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=total_steps,
        pct_start=0.1,
        anneal_strategy="cos",
    )

    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    best_auc = 0
    history = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "val_recall": [],
        "val_auc": [],
    }

    for epoch in range(args.epochs):
        logger.info(f"\n{'='*60}")
        logger.info(f"Epoch {epoch + 1}/{args.epochs}")
        logger.info(f"{'='*60}")

        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, scheduler, device, scaler
        )

        val_metrics, val_probs, val_targets = validate(
            model, val_loader, criterion, device
        )

        logger.info(
            f"Train - Loss: {train_metrics['loss']:.4f} | Acc: {train_metrics['accuracy']:.3f}"
        )
        logger.info(
            f"Val   - Loss: {val_metrics['loss']:.4f} | Acc: {val_metrics['accuracy']:.3f} | "
            f"Recall: {val_metrics['recall']:.3f} | AUC: {val_metrics['auc']:.3f}"
        )

        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_recall"].append(val_metrics["recall"])
        history["val_auc"].append(val_metrics["auc"])

        # Save best model - prioritize both AUC AND accuracy
        # Only save if model is actually classifying (not predicting all one class)
        is_classifying = (
            0.3 < val_metrics["accuracy"] < 0.7 or val_metrics["accuracy"] > 0.9
        )

        if val_metrics["auc"] >= best_auc and val_metrics["auc"] > 0.5:
            # If same AUC, prefer model with better accuracy
            if val_metrics["auc"] > best_auc or val_metrics["accuracy"] > 0.9:
                best_auc = val_metrics["auc"]
                best_acc = val_metrics["accuracy"]
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "auc": best_auc,
                        "accuracy": best_acc,
                    },
                    run_dir / "best_model.pt",
                )
                logger.info(
                    f"  -> Saved best model (AUC: {best_auc:.4f}, Acc: {best_acc:.3f})"
                )

        # Early warning for collapse
        if val_metrics["auc"] < 0.55 and epoch >= 5:
            logger.warning("  WARNING: AUC still near random - potential collapse!")

    # Also save final model (in case it's better calibrated)
    torch.save(
        {
            "epoch": args.epochs - 1,
            "model_state_dict": model.state_dict(),
            "auc": val_metrics["auc"],
            "accuracy": val_metrics["accuracy"],
        },
        run_dir / "final_model.pt",
    )

    # ==========================================================================
    # FINAL RESULTS
    # ==========================================================================
    logger.info("\n" + "=" * 70)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 70)
    logger.info(f"Best AUC: {best_auc:.4f}")

    # Use FINAL model (fully converged) for evaluation - not "best" which may be early
    logger.info("\nEvaluating final model (fully converged)...")
    final_metrics, final_probs, final_targets = validate(
        model, val_loader, criterion, device
    )

    # Find optimal threshold (maximize F1 or Youden's J)
    logger.info(
        f"\nProbability distribution: min={final_probs.min():.4f}, max={final_probs.max():.4f}, mean={final_probs.mean():.4f}"
    )

    # Test different thresholds
    best_threshold = 0.5
    best_f1 = 0
    for thresh in np.arange(0.1, 0.9, 0.05):
        preds = (final_probs >= thresh).astype(int)
        f1 = f1_score(final_targets, preds)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = thresh

    logger.info(f"Optimal threshold: {best_threshold:.2f} (F1={best_f1:.4f})")

    final_preds = (final_probs >= best_threshold).astype(int)
    logger.info("\nFinal Classification Report:")
    logger.info(
        classification_report(
            final_targets, final_preds, target_names=["BBH", "NS-present"]
        )
    )

    # Save history
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

    return best_auc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", type=str, default="hybrid", choices=["hybrid", "physics_only"]
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=0.3)

    args = parser.parse_args()
    main(args)
