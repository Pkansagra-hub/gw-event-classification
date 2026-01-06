#!/usr/bin/env python3
"""
Evaluate trained hybrid model on real GWOSC events.

This script tests generalization from synthetic training data to real events.
"""

import argparse
import logging
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.signal import spectrogram as scipy_spectrogram
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tqdm import tqdm

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# =============================================================================
# Configuration
# =============================================================================

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MANIFEST_PATH = PROJECT_ROOT / "manifests" / "event_manifest.parquet"

SAMPLE_RATE = 4096
SPEC_SHAPE = (128, 512)  # Match training

# Physics feature normalization (from training)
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


# =============================================================================
# Model Definition (must match training exactly)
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
    Must match architecture from train_phase2_hybrid.py exactly.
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

    def _make_stage(self, in_ch: int, out_ch: int, num_blocks: int, stride: int):
        layers = [ResBlock(in_ch, out_ch, stride)]
        for _ in range(1, num_blocks):
            layers.append(ResBlock(out_ch, out_ch))
        return nn.Sequential(*layers)

    def forward(self, spec: torch.Tensor, physics: torch.Tensor) -> torch.Tensor:
        # CNN branch
        cnn_feat = self.cnn(spec).flatten(1)  # (B, cnn_out_dim)

        # Physics branch
        phys_feat = self.physics_mlp(physics)  # (B, physics_out_dim)

        # Fusion
        fused = torch.cat([cnn_feat, phys_feat], dim=1)

        return self.classifier(fused)


# =============================================================================
# Feature Extraction
# =============================================================================


def strain_to_spectrogram(
    strain: np.ndarray, sample_rate: int, shape: tuple
) -> np.ndarray:
    """Convert strain to normalized spectrogram."""
    nperseg = 256
    noverlap = nperseg // 2

    freqs, times, Sxx = scipy_spectrogram(
        strain, fs=sample_rate, nperseg=nperseg, noverlap=noverlap
    )

    # Focus on GW frequency band (20-500 Hz)
    freq_mask = (freqs >= 20) & (freqs <= 500)
    Sxx = Sxx[freq_mask, :]

    # Log scale
    Sxx = np.log10(Sxx + 1e-10)

    # Normalize
    Sxx = (Sxx - Sxx.mean()) / (Sxx.std() + 1e-8)

    # Resize to target shape
    from scipy.ndimage import zoom

    zoom_factors = (shape[0] / Sxx.shape[0], shape[1] / Sxx.shape[1])
    Sxx = zoom(Sxx, zoom_factors, order=1)

    return Sxx.astype(np.float32)


def extract_physics_features(
    row: pd.Series, strain: np.ndarray, sample_rate: int
) -> dict:
    """Extract physics features from manifest and strain data."""
    # From manifest (GWOSC catalog values)
    chirp_mass = row.get("chirp_mass_source", np.nan)
    mass1 = row.get("mass_1_source", np.nan)
    mass2 = row.get("mass_2_source", np.nan)
    snr = row.get("network_snr", np.nan)

    # Derived parameters
    if pd.notna(mass1) and pd.notna(mass2):
        total_mass = mass1 + mass2
        mass_ratio = (
            min(mass1, mass2) / max(mass1, mass2) if max(mass1, mass2) > 0 else 0
        )
    else:
        total_mass = np.nan
        mass_ratio = np.nan

    # f_ISCO from total mass
    if pd.notna(total_mass) and total_mass > 0:
        G = 6.674e-11
        c = 3e8
        M_sun = 1.989e30
        M_kg = total_mass * M_sun
        f_isco = (c**3) / (6**1.5 * np.pi * G * M_kg)
    else:
        f_isco = np.nan

    # Spectral features from strain
    nperseg = 256
    noverlap = nperseg // 2
    freqs, times, Sxx = scipy_spectrogram(
        strain, fs=sample_rate, nperseg=nperseg, noverlap=noverlap
    )

    # GW band
    freq_mask = (freqs >= 20) & (freqs <= 500)
    Sxx_gw = Sxx[freq_mask, :]
    freqs_gw = freqs[freq_mask]

    power = Sxx_gw.sum(axis=1)
    if power.sum() > 0:
        peak_idx = np.argmax(power)
        peak_freq = freqs_gw[peak_idx]
        freq_centroid = np.sum(freqs_gw * power) / np.sum(power)
        hf_ratio = power[freqs_gw > 100].sum() / (power.sum() + 1e-10)
        freq_std = np.sqrt(
            np.sum(power * (freqs_gw - freq_centroid) ** 2) / np.sum(power)
        )
    else:
        peak_freq = 0
        freq_centroid = 0
        hf_ratio = 0
        freq_std = 0

    return {
        "chirp_mass": chirp_mass,
        "total_mass": total_mass,
        "mass_ratio": mass_ratio,
        "snr": snr if pd.notna(snr) else 10.0,  # Default SNR
        "f_isco": f_isco,
        "peak_freq": peak_freq,
        "freq_centroid": freq_centroid,
        "hf_ratio": hf_ratio,
        "freq_std": freq_std,
    }


def find_strain_file(event_name: str, data_dir: Path) -> Path | None:
    """Find the strain HDF5 file for an event."""
    # Search in all observing run folders
    for run_dir in ["O1", "O2", "O3", "O3a", "O3b", "O4a"]:
        run_path = data_dir / "raw" / run_dir
        if not run_path.exists():
            continue

        # Look for matching file
        for hdf5_file in run_path.glob("*.hdf5"):
            if event_name in hdf5_file.stem:
                return hdf5_file

    return None


# =============================================================================
# Evaluation
# =============================================================================


def evaluate_model(
    model: nn.Module,
    manifest: pd.DataFrame,
    data_dir: Path,
    device: torch.device,
    norm_params: dict,
) -> dict:
    """Evaluate model on real GWOSC events."""
    model.eval()

    results = []

    # Filter to events with known class and chirp mass
    valid_events = manifest[
        (manifest["label_binary"].isin(["BBH", "NS-present"]))
        & (manifest["chirp_mass_source"].notna())
    ].copy()

    logger.info(f"Evaluating on {len(valid_events)} real events with known parameters")

    for idx, row in tqdm(
        valid_events.iterrows(), total=len(valid_events), desc="Evaluating"
    ):
        event_name = row["event_name"]
        true_label = 1 if row["label_binary"] == "NS-present" else 0

        # Find strain file
        strain_file = find_strain_file(event_name, data_dir)
        if strain_file is None:
            logger.warning(f"No strain file found for {event_name}")
            continue

        try:
            # Load strain (handle different GWOSC formats)
            with h5py.File(strain_file, "r") as f:
                # Check for nested structure (O3/O4) vs flat (O1/O2)
                if "strain" in f.keys() and "Strain" in f["strain"].keys():
                    strain = np.array(f["strain"]["Strain"])
                elif "Strain" in f.keys():
                    strain = np.array(f["Strain"])
                else:
                    logger.warning(
                        f"Unknown file format for {event_name}: keys={list(f.keys())}"
                    )
                    continue

            # Extract features
            spec = strain_to_spectrogram(strain, SAMPLE_RATE, SPEC_SHAPE)
            physics = extract_physics_features(row, strain, SAMPLE_RATE)

            # Check for NaN physics features
            physics_valid = all(pd.notna(v) for v in physics.values())
            if not physics_valid:
                logger.warning(f"Missing physics features for {event_name}, skipping")
                continue

            # Normalize physics features
            physics_normalized = []
            for feat in PHYSICS_FEATURES:
                val = physics[feat]
                mean = norm_params["means"].get(feat, 0)
                std = norm_params["stds"].get(feat, 1)
                physics_normalized.append((val - mean) / (std + 1e-8))

            # Convert to tensors
            spec_tensor = torch.tensor(spec).unsqueeze(0).unsqueeze(0).to(device)
            physics_tensor = (
                torch.tensor(physics_normalized, dtype=torch.float32)
                .unsqueeze(0)
                .to(device)
            )

            # Inference
            with torch.no_grad():
                logits = model(spec_tensor, physics_tensor)
                probs = torch.softmax(logits, dim=1)
                pred_prob = probs[0, 1].item()  # NS-present probability
                pred_label = 1 if pred_prob > 0.5 else 0

            results.append(
                {
                    "event_name": event_name,
                    "true_label": true_label,
                    "true_class": row["label_binary"],
                    "pred_label": pred_label,
                    "pred_prob": pred_prob,
                    "chirp_mass": physics["chirp_mass"],
                    "total_mass": physics["total_mass"],
                    "snr": physics["snr"],
                }
            )

        except Exception as e:
            logger.error(f"Error processing {event_name}: {e}")
            continue

    return results


def compute_metrics(results: list) -> dict:
    """Compute evaluation metrics."""
    if not results:
        return {}

    df = pd.DataFrame(results)

    # Filter out any NaN predictions
    df = df.dropna(subset=["pred_prob"])

    if len(df) == 0:
        return {}

    y_true = np.array(df["true_label"].values)
    y_pred = np.array(df["pred_label"].values)
    y_prob = np.array(df["pred_prob"].values)

    # Compute AUC only if we have both classes
    if len(np.unique(y_true)) > 1:
        auc = roc_auc_score(y_true, y_prob)
    else:
        auc = 0.0

    metrics = {
        "n_samples": len(df),
        "n_bbh": int((df["true_class"] == "BBH").sum()),
        "n_ns_present": int((df["true_class"] == "NS-present").sum()),
        "accuracy": accuracy_score(y_true, y_pred),
        "ns_recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "ns_precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "auc": auc,
    }

    return metrics


def print_results(results: list, metrics: dict):
    """Print evaluation results."""
    df = pd.DataFrame(results)

    print("\n" + "=" * 70)
    print("REAL GWOSC EVENT EVALUATION RESULTS")
    print("=" * 70)

    print(f"\n📊 Dataset: {metrics['n_samples']} events")
    print(f"   - BBH: {metrics['n_bbh']}")
    print(f"   - NS-present: {metrics['n_ns_present']}")

    print("\n📈 Metrics:")
    print(f"   Accuracy:     {metrics['accuracy']:.1%}")
    print(f"   NS Recall:    {metrics['ns_recall']:.1%}")
    print(f"   NS Precision: {metrics['ns_precision']:.1%}")
    print(f"   F1 Score:     {metrics['f1']:.3f}")
    print(f"   AUC:          {metrics['auc']:.3f}")

    # Confusion matrix
    print("\n📋 Confusion Matrix:")
    y_true = df["true_label"].values
    y_pred = df["pred_label"].values
    cm = confusion_matrix(y_true, y_pred)
    print("                    Predicted")
    print("                  BBH    NS-present")
    print(f"   Actual BBH     {cm[0,0]:3d}       {cm[0,1]:3d}")
    print(f"   Actual NS      {cm[1,0]:3d}       {cm[1,1]:3d}")

    # Per-event results
    print("\n📝 Detailed Results:")
    print("-" * 70)

    # NS-present events (most important)
    ns_events = df[df["true_class"] == "NS-present"].sort_values(
        "pred_prob", ascending=False
    )
    print("\nNS-PRESENT EVENTS:")
    for _, row in ns_events.iterrows():
        status = "✅" if row["pred_label"] == 1 else "❌"
        print(
            f"  {status} {row['event_name']:20s} | M_chirp={row['chirp_mass']:5.2f} | P(NS)={row['pred_prob']:.3f}"
        )

    # Misclassified BBH (false positives)
    fp_events = df[(df["true_class"] == "BBH") & (df["pred_label"] == 1)]
    if len(fp_events) > 0:
        print(f"\nFALSE POSITIVES (BBH predicted as NS-present): {len(fp_events)}")
        for _, row in fp_events.iterrows():
            print(
                f"  ⚠️  {row['event_name']:20s} | M_chirp={row['chirp_mass']:5.2f} | P(NS)={row['pred_prob']:.3f}"
            )

    # Correctly classified BBH samples
    tn_events = df[(df["true_class"] == "BBH") & (df["pred_label"] == 0)]
    print(f"\nCORRECTLY CLASSIFIED BBH: {len(tn_events)}")

    print("\n" + "=" * 70)


# =============================================================================
# Main
# =============================================================================


def main(args):
    """Main evaluation function."""
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Load manifest
    manifest = pd.read_parquet(MANIFEST_PATH)
    logger.info(f"Loaded manifest with {len(manifest)} events")

    # Load model
    model_path = Path(args.model_path)
    if not model_path.exists():
        logger.error(f"Model not found: {model_path}")
        sys.exit(1)

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    logger.info(f"Loaded model from {model_path}")
    logger.info(f"  Training epoch: {checkpoint.get('epoch', 'unknown')}")
    logger.info(f"  Training AUC: {checkpoint.get('auc', 'unknown')}")
    logger.info(f"  Training Acc: {checkpoint.get('accuracy', 'unknown')}")

    # Initialize model (must match training config)
    model = HybridGWNet(
        num_physics_features=len(PHYSICS_FEATURES),
        cnn_channels=32,
        num_classes=2,
        dropout=0.3,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    # Normalization parameters from training
    # These should ideally be saved with the model, but we'll compute reasonable defaults
    # based on expected ranges for synthetic data
    norm_params = {
        "means": {
            "chirp_mass": 8.0,  # Mix of BBH (~15) and NS (~2)
            "total_mass": 20.0,
            "mass_ratio": 0.7,
            "snr": 15.0,
            "f_isco": 100.0,
            "peak_freq": 35.0,
            "freq_centroid": 100.0,
            "hf_ratio": 0.3,
            "freq_std": 50.0,
        },
        "stds": {
            "chirp_mass": 10.0,
            "total_mass": 25.0,
            "mass_ratio": 0.25,
            "snr": 10.0,
            "f_isco": 100.0,
            "peak_freq": 30.0,
            "freq_centroid": 80.0,
            "hf_ratio": 0.3,
            "freq_std": 40.0,
        },
    }

    # If norm params are in checkpoint, use those
    if "norm_params" in checkpoint:
        norm_params = checkpoint["norm_params"]
        logger.info("Using normalization parameters from checkpoint")
    else:
        logger.warning("Using default normalization parameters (not from training)")

    # Evaluate
    results = evaluate_model(model, manifest, DATA_DIR, device, norm_params)

    if not results:
        logger.error("No valid results! Check data paths.")
        sys.exit(1)

    # Compute and print metrics
    metrics = compute_metrics(results)
    print_results(results, metrics)

    # Save results
    output_dir = model_path.parent
    results_df = pd.DataFrame(results)
    results_path = output_dir / "real_event_results.csv"
    results_df.to_csv(results_path, index=False)
    logger.info(f"Results saved to {results_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate on real GWOSC events")
    parser.add_argument(
        "--model-path",
        type=str,
        default="outputs/phase2_hybrid_20260103_180051/best_model.pt",
        help="Path to trained model checkpoint",
    )
    args = parser.parse_args()
    main(args)
