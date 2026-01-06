#!/usr/bin/env python
"""
WORLD-CLASS SPECTROGRAM VISUALIZATION
======================================
Publication-quality, large, stunning time-frequency representations.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import warnings

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from scipy import signal
from scipy.ndimage import gaussian_filter

warnings.filterwarnings("ignore")

# ============================================================================
# CONFIGURATION - BIG, BOLD VISUALS
# ============================================================================

PROJECT_ROOT = Path(__file__).parent.parent
OUTPUT_DIR = PROJECT_ROOT / "exploration" / "spectrograms"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {
    "BBH": "#00D4FF",  # Cyan
    "BNS": "#FF006E",  # Magenta
    "NSBH": "#8338EC",  # Purple
    "NS-present": "#FF5400",  # Orange
    "Noise": "#6B7280",  # Gray
}

# Use inferno - great contrast for spectrograms
CMAP = "inferno"

# Big fonts for posters
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 16,
        "axes.labelsize": 20,
        "axes.titlesize": 24,
        "axes.titleweight": "bold",
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 16,
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": "#0D0D0D",
        "axes.facecolor": "#0D0D0D",
        "axes.edgecolor": "#FFFFFF",
        "axes.linewidth": 2,
        "axes.grid": False,
        "figure.facecolor": "#0D0D0D",
        "text.color": "white",
        "axes.labelcolor": "white",
        "xtick.color": "white",
        "ytick.color": "white",
    }
)


# ============================================================================
# DATA LOADING
# ============================================================================


def load_all_manifests():
    """Load all manifest files."""
    manifests = {}
    manifests_dir = PROJECT_ROOT / "manifests"
    for name in ["event_manifest", "synthetic_manifest", "noise_manifest"]:
        path = manifests_dir / f"{name}.parquet"
        if path.exists():
            manifests[name] = pd.read_parquet(path)
    return manifests


def get_file_path(row, manifest_type):
    """Get file path from manifest row."""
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


def find_valid_event(df, manifest_type, class_label=None):
    """Find first event with an existing file."""
    if class_label and "class_label" in df.columns:
        subset = df[df["class_label"] == class_label]
    else:
        subset = df
    for _, row in subset.iterrows():
        fp = get_file_path(row, manifest_type)
        if fp and fp.exists():
            return row
    return None


def load_strain(filepath):
    """Load strain data from HDF5."""
    if not filepath or not Path(filepath).exists():
        return None, None
    try:
        with h5py.File(filepath, "r") as f:
            for key in ["Strain", "strain/Strain", "strain"]:
                if key in f and hasattr(f[key], "shape") and len(f[key].shape) > 0:
                    strain = f[key][:]
                    sr = f.attrs.get("sample_rate", 4096.0)
                    return strain, float(sr)
        return None, None
    except Exception as e:
        print(f"  Error: {e}")
        return None, None


# ============================================================================
# SIGNAL PROCESSING
# ============================================================================


def bandpass(data, fs, low=20, high=500):
    """Bandpass filter."""
    if data is None:
        return None
    nyq = 0.5 * fs
    sos = signal.butter(
        4, [low / nyq, min(high / nyq, 0.99)], btype="band", output="sos"
    )
    return signal.sosfiltfilt(sos, data)


def normalize(data):
    """Normalize to unit variance - CRITICAL for visualization!"""
    if data is None:
        return None
    std = np.std(data)
    return data / std if std > 0 else data


def compute_spectrogram(data, fs, nperseg=512, noverlap=500, fmax=500):
    """Compute spectrogram with normalization."""
    if data is None:
        return None, None, None

    # NORMALIZE FIRST!
    data_norm = normalize(data)

    f, t, Sxx = signal.spectrogram(
        data_norm,
        fs=fs,
        nperseg=nperseg,
        noverlap=noverlap,
        window="hann",
        scaling="density",
    )

    # Limit frequency
    mask = f <= fmax
    f, Sxx = f[mask], Sxx[mask, :]

    # Smooth
    Sxx = gaussian_filter(Sxx, sigma=1.5)

    return f, t, Sxx


# ============================================================================
# PLOTTING HELPERS
# ============================================================================


def plot_spectrogram(ax, strain, sr, title, window=2.0, show_colorbar=True):
    """Plot a single spectrogram with great styling."""
    if strain is None:
        ax.text(
            0.5,
            0.5,
            "NO DATA",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=24,
            color="red",
            fontweight="bold",
        )
        ax.set_facecolor("#0D0D0D")
        ax.set_title(title, color="white", fontsize=20, fontweight="bold", pad=15)
        return None

    # Filter and compute spectrogram
    filtered = bandpass(strain, sr)
    f, t, Sxx = compute_spectrogram(filtered, sr)

    if Sxx is None:
        return None

    # Center window
    t_center = t[len(t) // 2]
    mask = (t >= t_center - window) & (t <= t_center + window)
    t_plot = t[mask] - t_center
    Sxx_plot = Sxx[:, mask]

    # Color normalization
    positive = Sxx_plot[Sxx_plot > 0]
    if len(positive) > 0:
        vmin = np.percentile(positive, 2)
        vmax = np.percentile(positive, 99.5)
        vmin = max(vmin, 1e-10)
        if vmin >= vmax:
            vmax = vmin * 100
    else:
        vmin, vmax = 1e-10, 1e-2

    # Plot
    im = ax.pcolormesh(
        t_plot,
        f,
        Sxx_plot,
        cmap=CMAP,
        shading="gouraud",
        norm=LogNorm(vmin=vmin, vmax=vmax),
    )

    # Merger line
    ax.axvline(0, color="white", linestyle="--", linewidth=2, alpha=0.8)

    # Labels
    ax.set_xlabel("Time from Merger (s)", fontsize=18)
    ax.set_ylabel("Frequency (Hz)", fontsize=18)
    ax.set_title(title, color="white", fontsize=22, fontweight="bold", pad=15)
    ax.set_facecolor("#0D0D0D")
    ax.tick_params(colors="white", labelsize=14)

    # Colorbar
    if show_colorbar:
        cbar = plt.colorbar(im, ax=ax, pad=0.02, fraction=0.046)
        cbar.set_label("Power", color="white", fontsize=14)
        cbar.ax.yaxis.set_tick_params(color="white")
        plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="white")

    return im


def save_fig(fig, name):
    """Save figure."""
    path = OUTPUT_DIR / f"{name}.png"
    fig.savefig(
        path, dpi=300, facecolor="#0D0D0D", edgecolor="none", bbox_inches="tight"
    )
    plt.close(fig)
    print(f"  ✓ Saved: {name}.png")


# ============================================================================
# VISUALIZATION FUNCTIONS - BIG FIGURES!
# ============================================================================


def plot_hero_spectrogram(manifests):
    """Single HUGE hero spectrogram - the main visual."""
    print("\n1. Hero Spectrogram (BBH Event)...")

    fig, ax = plt.subplots(figsize=(24, 12))
    fig.patch.set_facecolor("#0D0D0D")

    # Find best BBH event
    if "synthetic_manifest" in manifests:
        row = find_valid_event(manifests["synthetic_manifest"], "synthetic", "BBH")
        if row is not None:
            fp = get_file_path(row, "synthetic")
            strain, sr = load_strain(fp)
            plot_spectrogram(
                ax,
                strain,
                sr,
                "Binary Black Hole Merger - Gravitational Wave Spectrogram",
                window=3.0,
            )

    plt.tight_layout()
    save_fig(fig, "01_hero_bbh_spectrogram")


def plot_class_comparison(manifests):
    """Large 2x3 grid comparing all classes."""
    print("\n2. Class Comparison Grid...")

    fig, axes = plt.subplots(2, 3, figsize=(30, 20))
    fig.patch.set_facecolor("#0D0D0D")

    configs = [
        ("BBH (Real)", "event_manifest", "event", "BBH"),
        ("NS-present (Real)", "event_manifest", "event", "NS-present"),
        ("BBH (Synthetic)", "synthetic_manifest", "synthetic", "BBH"),
        ("BNS (Synthetic)", "synthetic_manifest", "synthetic", "BNS"),
        ("NSBH (Synthetic)", "synthetic_manifest", "synthetic", "NSBH"),
        ("Pure Noise", "noise_manifest", "noise", None),
    ]

    for idx, (title, mname, mtype, cls) in enumerate(configs):
        ax = axes.flat[idx]

        if mname in manifests:
            row = find_valid_event(manifests[mname], mtype, cls)
            if row is not None:
                fp = get_file_path(row, mtype)
                strain, sr = load_strain(fp)
                plot_spectrogram(ax, strain, sr, title, window=2.0)
            else:
                ax.text(
                    0.5,
                    0.5,
                    "No Data",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=20,
                    color="gray",
                )
                ax.set_facecolor("#0D0D0D")
                ax.set_title(title, color="white")
        else:
            ax.set_visible(False)

    fig.suptitle(
        "Gravitational Wave Event Classes - Time-Frequency Analysis",
        fontsize=32,
        fontweight="bold",
        color="white",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig, "02_class_comparison_grid")


def plot_chirp_evolution(manifests):
    """Show chirp mass effect on spectrogram - 1 row, 4 columns."""
    print("\n3. Chirp Mass Evolution...")

    fig, axes = plt.subplots(1, 4, figsize=(32, 8))
    fig.patch.set_facecolor("#0D0D0D")

    if "synthetic_manifest" not in manifests:
        return

    df = manifests["synthetic_manifest"]

    # Sort by chirp mass
    bbh = df[df["class_label"] == "BBH"].copy()
    if "chirp_mass_source" in bbh.columns:
        bbh = bbh.sort_values("chirp_mass_source")

    # Pick 4 spread across range
    n = len(bbh)
    if n < 4:
        return

    indices = [0, n // 3, 2 * n // 3, n - 1]

    for i, idx in enumerate(indices):
        row = bbh.iloc[idx]
        fp = get_file_path(row, "synthetic")
        strain, sr = load_strain(fp)

        chirp = row.get("chirp_mass_source", 0)
        title = f"Chirp Mass: {chirp:.1f} M☉"

        plot_spectrogram(axes[i], strain, sr, title, window=1.5)

    fig.suptitle(
        "Chirp Mass Evolution - How Mass Affects the Signal",
        fontsize=28,
        fontweight="bold",
        color="white",
        y=1.02,
    )
    plt.tight_layout()
    save_fig(fig, "03_chirp_mass_evolution")


def plot_signal_vs_noise(manifests):
    """Direct comparison: Signal vs Noise - 1x2 HUGE."""
    print("\n4. Signal vs Noise...")

    fig, axes = plt.subplots(1, 2, figsize=(28, 12))
    fig.patch.set_facecolor("#0D0D0D")

    # Signal
    if "synthetic_manifest" in manifests:
        row = find_valid_event(manifests["synthetic_manifest"], "synthetic", "BBH")
        if row is not None:
            fp = get_file_path(row, "synthetic")
            strain, sr = load_strain(fp)
            plot_spectrogram(axes[0], strain, sr, "🔊 BBH SIGNAL", window=2.5)

    # Noise
    if "noise_manifest" in manifests:
        row = find_valid_event(manifests["noise_manifest"], "noise", None)
        if row is not None:
            fp = get_file_path(row, "noise")
            strain, sr = load_strain(fp)
            plot_spectrogram(axes[1], strain, sr, "📡 DETECTOR NOISE", window=2.5)

    fig.suptitle(
        "The Challenge: Detecting Signals in Noise",
        fontsize=32,
        fontweight="bold",
        color="white",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, "04_signal_vs_noise")


def plot_ns_comparison(manifests):
    """Compare neutron star events - BNS vs NSBH."""
    print("\n5. Neutron Star Comparison...")

    fig, axes = plt.subplots(1, 2, figsize=(28, 12))
    fig.patch.set_facecolor("#0D0D0D")

    if "synthetic_manifest" not in manifests:
        return

    # BNS
    row = find_valid_event(manifests["synthetic_manifest"], "synthetic", "BNS")
    if row is not None:
        fp = get_file_path(row, "synthetic")
        strain, sr = load_strain(fp)
        plot_spectrogram(axes[0], strain, sr, "Binary Neutron Star (BNS)", window=3.0)

    # NSBH
    row = find_valid_event(manifests["synthetic_manifest"], "synthetic", "NSBH")
    if row is not None:
        fp = get_file_path(row, "synthetic")
        strain, sr = load_strain(fp)
        plot_spectrogram(
            axes[1], strain, sr, "Neutron Star - Black Hole (NSBH)", window=3.0
        )

    fig.suptitle(
        "Neutron Star Events - Higher Frequency Content",
        fontsize=32,
        fontweight="bold",
        color="white",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, "05_neutron_star_comparison")


def plot_real_event_showcase(manifests):
    """Showcase real LIGO events."""
    print("\n6. Real LIGO Events...")

    fig, axes = plt.subplots(1, 2, figsize=(28, 12))
    fig.patch.set_facecolor("#0D0D0D")

    if "event_manifest" not in manifests:
        return

    df = manifests["event_manifest"]

    # Real BBH
    row = find_valid_event(df, "event", "BBH")
    if row is not None:
        fp = get_file_path(row, "event")
        strain, sr = load_strain(fp)
        name = row.get("event_name", "BBH")
        plot_spectrogram(axes[0], strain, sr, f"Real BBH: {name}", window=2.0)

    # Real NS-present
    row = find_valid_event(df, "event", "NS-present")
    if row is not None:
        fp = get_file_path(row, "event")
        strain, sr = load_strain(fp)
        name = row.get("event_name", "NS-present")
        plot_spectrogram(axes[1], strain, sr, f"Real NS-present: {name}", window=2.0)

    fig.suptitle(
        "Real LIGO/Virgo Detections",
        fontsize=32,
        fontweight="bold",
        color="white",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, "06_real_events")


# ============================================================================
# MAIN
# ============================================================================


def main():
    print("=" * 70)
    print("SPECTROGRAM VISUALIZATION - WORLD CLASS EDITION")
    print("=" * 70)

    manifests = load_all_manifests()
    print(f"\nLoaded: {list(manifests.keys())}")
    for k, v in manifests.items():
        print(f"  • {k}: {len(v)} rows")

    # Generate all visualizations
    plot_hero_spectrogram(manifests)
    plot_class_comparison(manifests)
    plot_chirp_evolution(manifests)
    plot_signal_vs_noise(manifests)
    plot_ns_comparison(manifests)
    plot_real_event_showcase(manifests)

    print("\n" + "=" * 70)
    print(f"✓ ALL DONE! Files in: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
    main()
    main()
