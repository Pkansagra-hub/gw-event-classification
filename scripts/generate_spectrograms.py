#!/usr/bin/env python
"""
SPECTROGRAM GENERATION PIPELINE
================================
Generate spectrograms from all strain data for Phase 1 ML training.

Outputs:
- data/spectrograms/matrices/{type}/{name}.npz  (numpy arrays)
- data/spectrograms/images/{type}/{name}.png    (visualizations)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
import warnings

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from scipy import signal
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ============================================================================
# CONFIGURATION
# ============================================================================

PROJECT_ROOT = Path(__file__).parent.parent

# Input paths
MANIFESTS_DIR = PROJECT_ROOT / "manifests"

# Output paths
MATRICES_DIR = PROJECT_ROOT / "data" / "spectrograms" / "matrices"
IMAGES_DIR = PROJECT_ROOT / "data" / "spectrograms" / "images"

# Spectrogram parameters (from ADR-006)
SAMPLE_RATE = 4096
NPERSEG = 512  # ~125ms window
NOVERLAP = 480  # 93.75% overlap for smooth spectrograms
FREQ_MIN = 20  # Hz - below this is seismic noise
FREQ_MAX = 500  # Hz - captures BBH mergers fully
WINDOW_SECONDS = 4.0  # ±2s around merger for focused view

# Image parameters
FIGSIZE = (12, 8)
DPI = 150
CMAP = "inferno"

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)


# ============================================================================
# DATA LOADING
# ============================================================================


def load_manifests():
    """Load all manifest files."""
    manifests = {}
    for name in ["event_manifest", "synthetic_manifest", "noise_manifest"]:
        path = MANIFESTS_DIR / f"{name}.parquet"
        if path.exists():
            manifests[name] = pd.read_parquet(path)
            logger.info(f"Loaded {name}: {len(manifests[name])} rows")
    return manifests


def get_file_path(row, manifest_type):
    """Get HDF5 file path from manifest row."""
    if manifest_type == "event":
        event_name = row["event_name"]
        run = row["run"]
        return PROJECT_ROOT / "data" / "raw" / run / f"{event_name}_L1_4096Hz_32s.hdf5"
    elif manifest_type == "synthetic":
        if "file" in row:
            fp = Path(row["file"])
            return PROJECT_ROOT / fp if not fp.is_absolute() else fp
    elif manifest_type == "noise":
        if "file" in row:
            return Path(row["file"])
    return None


def load_strain(filepath):
    """Load strain data from HDF5 file."""
    if not filepath or not Path(filepath).exists():
        return None, None

    try:
        with h5py.File(filepath, "r") as f:
            # Try different HDF5 structures
            for key in ["Strain", "strain/Strain", "strain"]:
                if key in f:
                    obj = f[key]
                    if hasattr(obj, "shape") and len(obj.shape) > 0:
                        strain = obj[:]
                        sr = f.attrs.get("sample_rate", SAMPLE_RATE)
                        return strain, float(sr)

            # Check nested strain
            if "strain" in f:
                strain_grp = f["strain"]
                for det in ["L1_strain", "H1_strain", "Strain"]:
                    if det in strain_grp:
                        strain = strain_grp[det][:]
                        sr = f.attrs.get("sample_rate", SAMPLE_RATE)
                        return strain, float(sr)

        return None, None
    except Exception as e:
        logger.warning(f"Error loading {filepath}: {e}")
        return None, None


# ============================================================================
# SIGNAL PROCESSING
# ============================================================================


def preprocess_strain(strain, sample_rate):
    """Preprocess strain data: bandpass filter and normalize."""
    if strain is None or len(strain) == 0:
        return None

    # Bandpass filter
    nyq = sample_rate / 2
    low = FREQ_MIN / nyq
    high = min(FREQ_MAX / nyq, 0.99)

    try:
        sos = signal.butter(4, [low, high], btype="band", output="sos")
        filtered = signal.sosfiltfilt(sos, strain)
    except Exception:
        filtered = strain

    # Normalize to unit variance (critical for consistent spectrograms!)
    std = np.std(filtered)
    if std > 0:
        filtered = filtered / std

    return filtered


def compute_spectrogram(strain, sample_rate):
    """
    Compute spectrogram from strain data.

    Returns:
        f: frequency array
        t: time array
        Sxx: power spectral density (freq x time)
    """
    if strain is None:
        return None, None, None

    # Preprocess
    processed = preprocess_strain(strain, sample_rate)
    if processed is None:
        return None, None, None

    # Compute spectrogram
    f, t, Sxx = signal.spectrogram(
        processed,
        fs=sample_rate,
        nperseg=NPERSEG,
        noverlap=NOVERLAP,
        window="hann",
        scaling="density",
    )

    # Crop to frequency range
    freq_mask = (f >= FREQ_MIN) & (f <= FREQ_MAX)
    f = f[freq_mask]
    Sxx = Sxx[freq_mask, :]

    # Light smoothing
    Sxx = gaussian_filter(Sxx, sigma=1.0)

    return f, t, Sxx


def extract_center_window(f, t, Sxx, window_sec=WINDOW_SECONDS):
    """Extract a centered time window around merger."""
    if Sxx is None:
        return f, t, Sxx

    t_center = t[len(t) // 2]
    half = window_sec / 2
    mask = (t >= t_center - half) & (t <= t_center + half)

    return f, t[mask] - t_center, Sxx[:, mask]


# ============================================================================
# SAVING FUNCTIONS
# ============================================================================


def save_spectrogram_matrix(f, t, Sxx, output_path):
    """Save spectrogram as compressed numpy archive."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_path,
        frequencies=f,
        times=t,
        spectrogram=Sxx.astype(np.float32),  # Save as float32 to reduce size
    )


def save_spectrogram_image(f, t, Sxx, output_path, title=""):
    """Save spectrogram as PNG image."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=FIGSIZE)
    fig.patch.set_facecolor("#0D0D0D")
    ax.set_facecolor("#0D0D0D")

    # Color normalization
    positive = Sxx[Sxx > 0]
    if len(positive) > 0:
        vmin = np.percentile(positive, 2)
        vmax = np.percentile(positive, 99)
        vmin = max(vmin, 1e-10)
        if vmin >= vmax:
            vmax = vmin * 100
    else:
        vmin, vmax = 1e-10, 1e-2

    # Plot
    im = ax.pcolormesh(
        t, f, Sxx, cmap=CMAP, shading="gouraud", norm=LogNorm(vmin=vmin, vmax=vmax)
    )

    # Merger line
    ax.axvline(0, color="white", linestyle="--", linewidth=1.5, alpha=0.7)

    # Labels
    ax.set_xlabel("Time from Merger (s)", fontsize=12, color="white")
    ax.set_ylabel("Frequency (Hz)", fontsize=12, color="white")
    ax.set_title(title, fontsize=14, color="white", fontweight="bold")
    ax.tick_params(colors="white")

    # Colorbar
    cbar = plt.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Power", color="white", fontsize=10)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="white")

    plt.tight_layout()
    fig.savefig(
        output_path, dpi=DPI, facecolor="#0D0D0D", edgecolor="none", bbox_inches="tight"
    )
    plt.close(fig)


# ============================================================================
# PROCESSING FUNCTIONS
# ============================================================================


def process_single_event(row, manifest_type, save_images=True):
    """Process a single event and save outputs."""
    # Get identifiers
    if manifest_type == "event":
        name = row["event_name"]
        class_label = row.get("class_label", "unknown")
        subdir = "real"
    elif manifest_type == "synthetic":
        name = row.get("name", Path(row.get("file", "unknown")).stem)
        class_label = row.get("class_label", "unknown")
        subdir = f"synthetic/{class_label.lower().replace('-', '_')}"
    else:  # noise
        name = row.get("name", f"noise_{row.name}")
        class_label = "noise"
        subdir = "noise"

    # Get file path
    filepath = get_file_path(row, manifest_type)
    if filepath is None or not filepath.exists():
        return {"name": name, "status": "file_missing"}

    # Load strain
    strain, sr = load_strain(filepath)
    if strain is None:
        return {"name": name, "status": "load_failed"}

    # Compute spectrogram
    f, t, Sxx = compute_spectrogram(strain, sr)
    if Sxx is None:
        return {"name": name, "status": "spectrogram_failed"}

    # Extract center window
    f, t, Sxx = extract_center_window(f, t, Sxx)

    # Save matrix
    matrix_path = MATRICES_DIR / subdir / f"{name}.npz"
    save_spectrogram_matrix(f, t, Sxx, matrix_path)

    # Save image
    if save_images:
        image_path = IMAGES_DIR / subdir / f"{name}.png"
        title = f"{name} ({class_label})"
        save_spectrogram_image(f, t, Sxx, image_path, title)

    return {
        "name": name,
        "status": "success",
        "class_label": class_label,
        "shape": Sxx.shape,
        "freq_range": (f.min(), f.max()),
        "time_range": (t.min(), t.max()),
    }


def process_manifest(df, manifest_type, desc, save_images=True):
    """Process all events in a manifest."""
    results = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc=desc):
        result = process_single_event(row, manifest_type, save_images)
        results.append(result)

    return results


# ============================================================================
# MAIN
# ============================================================================


def main():
    print("=" * 70)
    print("SPECTROGRAM GENERATION PIPELINE")
    print("=" * 70)

    # Create output directories
    MATRICES_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    # Load manifests
    manifests = load_manifests()

    all_results = []

    # Process real events
    if "event_manifest" in manifests:
        print("\n" + "=" * 50)
        print("PROCESSING REAL EVENTS")
        print("=" * 50)
        results = process_manifest(manifests["event_manifest"], "event", "Real Events")
        all_results.extend(results)
        success = sum(1 for r in results if r["status"] == "success")
        print(f"✓ Processed {success}/{len(results)} real events")

    # Process synthetic events
    if "synthetic_manifest" in manifests:
        print("\n" + "=" * 50)
        print("PROCESSING SYNTHETIC EVENTS")
        print("=" * 50)
        results = process_manifest(
            manifests["synthetic_manifest"], "synthetic", "Synthetic Events"
        )
        all_results.extend(results)
        success = sum(1 for r in results if r["status"] == "success")
        print(f"✓ Processed {success}/{len(results)} synthetic events")

    # Process noise segments
    if "noise_manifest" in manifests:
        print("\n" + "=" * 50)
        print("PROCESSING NOISE SEGMENTS")
        print("=" * 50)
        results = process_manifest(
            manifests["noise_manifest"], "noise", "Noise Segments"
        )
        all_results.extend(results)
        success = sum(1 for r in results if r["status"] == "success")
        print(f"✓ Processed {success}/{len(results)} noise segments")

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    total = len(all_results)
    success = sum(1 for r in all_results if r["status"] == "success")
    failed = total - success

    print(f"Total processed: {total}")
    print(f"  ✓ Success: {success}")
    print(f"  ✗ Failed: {failed}")

    if failed > 0:
        print("\nFailed events:")
        for r in all_results:
            if r["status"] != "success":
                print(f"  - {r['name']}: {r['status']}")

    # Save processing log
    log_df = pd.DataFrame(all_results)
    log_path = PROJECT_ROOT / "manifests" / "spectrogram_log.parquet"
    log_df.to_parquet(log_path)
    print(f"\n✓ Processing log saved to: {log_path}")

    # Show output locations
    print(f"\n📁 Matrices saved to: {MATRICES_DIR}")
    print(f"🖼️  Images saved to: {IMAGES_DIR}")

    print("\n" + "=" * 70)
    print("DONE!")
    print("=" * 70)


if __name__ == "__main__":
    main()
    main()
    main()
