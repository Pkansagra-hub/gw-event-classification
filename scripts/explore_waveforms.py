#!/usr/bin/env python
"""
Waveform Visualization Module
=============================
Publication-quality gravitational wave waveform visualizations.
Designed for scientific presentations and trifold posters.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import warnings

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

warnings.filterwarnings("ignore")

# ============================================================================
# WORLD-CLASS STYLE CONFIGURATION
# ============================================================================

COLORS = {
    "BBH": "#1E88E5",
    "BNS": "#D81B60",
    "NSBH": "#8E24AA",
    "NS-present": "#E53935",
    "Real": "#2196F3",
    "Synthetic": "#FF7043",
    "Noise": "#78909C",
    "H1": "#1565C0",
    "L1": "#C62828",
    "V1": "#2E7D32",
    "accent": "#FFC107",
    "grid": "#E0E0E0",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.labelsize": 14,
        "axes.titlesize": 16,
        "axes.titleweight": "bold",
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "figure.dpi": 150,
        "figure.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
        "axes.facecolor": "#FAFAFA",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 1.2,
        "axes.grid": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": "#E0E0E0",
        "grid.linewidth": 0.8,
        "grid.alpha": 0.7,
        "legend.frameon": True,
        "legend.framealpha": 0.95,
    }
)

PROJECT_ROOT = Path(__file__).parent.parent
OUTPUT_DIR = PROJECT_ROOT / "exploration" / "waveforms"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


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
        data_dir = PROJECT_ROOT / "data" / "raw"
        event_name = row["event_name"]
        run = row["run"]
        # Files are named with detector and sample rate suffix
        filename = f"{event_name}_L1_4096Hz_32s.hdf5"
        return data_dir / run / filename
    elif manifest_type == "synthetic":
        if "file" in row:
            file_path = Path(row["file"])
            # Handle relative paths
            if not file_path.is_absolute():
                return PROJECT_ROOT / file_path
            return file_path
        return None
    elif manifest_type == "noise":
        if "file" in row:
            return Path(row["file"])
        return None
    return None


def find_valid_event(df, manifest_type, class_label=None):
    """Find first event with an existing file."""
    if class_label is not None:
        subset = df[df["class_label"] == class_label]
    else:
        subset = df

    for _, row in subset.iterrows():
        filepath = get_file_path(row, manifest_type)
        if filepath and filepath.exists():
            return row
    return None


def load_strain_data(filepath, detector="L1", max_duration=32.0):
    """Load strain data from HDF5 file."""
    if not filepath or not Path(filepath).exists():
        return None, None

    try:
        with h5py.File(filepath, "r") as f:
            # Try multiple format keys
            strain_key = None
            for key in [
                "Strain",
                "strain/Strain",
                f"strain/{detector}_strain",
                f"strain/{detector}",
                "strain",
            ]:
                if key in f:
                    obj = f[key]
                    # Make sure it's a dataset, not a group
                    if hasattr(obj, "shape") and len(obj.shape) > 0:
                        strain_key = key
                        break

            if strain_key is None:
                return None, None

            strain = f[strain_key][:]

            # Get sample rate
            if "sample_rate" in f.attrs:
                sample_rate = float(f.attrs["sample_rate"])
            elif "meta" in f and "sample_rate" in f["meta"].attrs:
                sample_rate = float(f["meta"].attrs["sample_rate"])
            else:
                sample_rate = 4096.0

            # Handle long files
            max_samples = int(max_duration * sample_rate)
            if len(strain) > max_samples:
                center = len(strain) // 2
                half = max_samples // 2
                strain = strain[center - half : center + half]

            return strain, sample_rate
    except Exception as e:
        print(f"  Error loading {filepath}: {e}")
        return None, None


def bandpass_filter(data, fs, lowcut=30, highcut=400, order=4):
    """Apply Butterworth bandpass filter."""
    if data is None or len(data) == 0:
        return data
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = min(highcut / nyq, 0.99)
    sos = signal.butter(order, [low, high], btype="band", output="sos")
    return signal.sosfiltfilt(sos, data)


def whiten(data, fs, fft_duration=4.0):
    """Whiten data using PSD estimation."""
    if data is None or len(data) < fs * fft_duration:
        return data
    nperseg = int(fs * fft_duration)
    freqs, psd = signal.welch(data, fs=fs, nperseg=nperseg)

    # Avoid division by zero
    psd = np.maximum(psd, np.median(psd) * 1e-6)

    # Interpolate PSD to data length
    fft_data = np.fft.rfft(data)
    fft_freqs = np.fft.rfftfreq(len(data), 1 / fs)
    psd_interp = np.interp(fft_freqs, freqs, psd)

    # Whiten
    whitened = np.fft.irfft(fft_data / np.sqrt(psd_interp), n=len(data))
    return whitened


def add_watermark(fig):
    """Add subtle watermark."""
    fig.text(
        0.99,
        0.01,
        "GW Event Classification",
        fontsize=8,
        color="#CCCCCC",
        ha="right",
        va="bottom",
        alpha=0.5,
        style="italic",
    )


def save_figure(fig, output_path):
    """Save figure in multiple formats."""
    fig.savefig(output_path, dpi=300, facecolor="white", edgecolor="none")
    fig.savefig(
        output_path.with_suffix(".jpg"), dpi=200, facecolor="white", edgecolor="none"
    )
    plt.close(fig)
    print(f"  ✓ Saved: {output_path.name}")


def plot_single_waveform(
    strain, sample_rate, title, ax, color="#1E88E5", window=1.0, show_filtered=True
):
    """Plot a single waveform with professional styling."""
    if strain is None:
        ax.text(
            0.5,
            0.5,
            "Data unavailable",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=14,
            color="#999999",
        )
        ax.set_title(title, pad=10)
        return

    n_samples = len(strain)
    duration = n_samples / sample_rate

    # Center around merger (assume center of data)
    center_time = duration / 2
    t = np.linspace(-center_time, duration - center_time, n_samples)

    # Window around center
    mask = (t >= -window) & (t <= window)
    t_win = t[mask]
    strain_win = strain[mask]

    # Plot raw strain
    ax.plot(t_win, strain_win, color=color, alpha=0.4, linewidth=0.8, label="Raw")

    if show_filtered:
        filtered = bandpass_filter(strain, sample_rate)
        if filtered is not None:
            filtered_win = filtered[mask]
            ax.plot(
                t_win,
                filtered_win,
                color=color,
                linewidth=1.5,
                label="Filtered (30-400 Hz)",
            )

    ax.set_xlabel("Time relative to merger (s)")
    ax.set_ylabel("Strain (dimensionless)")
    ax.set_title(title, pad=10)
    ax.axvline(0, color="#333333", linestyle="--", alpha=0.5, linewidth=1)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_xlim(-window, window)

    # Add time annotation
    ax.annotate(
        "Merger",
        xy=(0, ax.get_ylim()[0]),
        xytext=(0.1, 0.1),
        textcoords="axes fraction",
        fontsize=9,
        color="#666666",
        arrowprops=dict(arrowstyle="->", color="#666666", lw=0.8),
    )


def plot_waveform_comparison(manifests, output_path):
    """Create comprehensive waveform comparison across classes."""
    fig = plt.figure(figsize=(20, 16))
    fig.patch.set_facecolor("white")

    # Create grid: 3 rows (Real, Synthetic, Processed) x 4 cols (BBH, BNS/NS, NSBH, Noise)
    gs = fig.add_gridspec(3, 4, hspace=0.35, wspace=0.25)

    examples = []

    # Get examples from each category
    if "event_manifest" in manifests:
        event_df = manifests["event_manifest"]

        # Real BBH
        row = find_valid_event(event_df, "event", "BBH")
        if row is not None:
            examples.append(("Real BBH", row, "event", COLORS["BBH"]))

        # Real NS-present
        row = find_valid_event(event_df, "event", "NS-present")
        if row is not None:
            examples.append(("Real NS-present", row, "event", COLORS["NS-present"]))

    if "synthetic_manifest" in manifests:
        synth_df = manifests["synthetic_manifest"]

        for cls, color in [
            ("BBH", COLORS["BBH"]),
            ("BNS", COLORS["BNS"]),
            ("NSBH", COLORS["NSBH"]),
        ]:
            row = find_valid_event(synth_df, "synthetic", cls)
            if row is not None:
                examples.append((f"Synthetic {cls}", row, "synthetic", color))

    if "noise_manifest" in manifests:
        noise_df = manifests["noise_manifest"]
        row = find_valid_event(noise_df, "noise", None)
        if row is not None:
            examples.append(("Noise", row, "noise", COLORS["Noise"]))

    # Plot each example
    for idx, (label, row, manifest_type, color) in enumerate(examples[:4]):
        filepath = get_file_path(row, manifest_type)
        strain, sr = load_strain_data(filepath)

        col = idx

        # Row 1: Raw waveform
        ax1 = fig.add_subplot(gs[0, col])
        if strain is not None:
            n = len(strain)
            t = np.linspace(-n / (2 * sr), n / (2 * sr), n)
            ax1.plot(t, strain, color=color, alpha=0.7, linewidth=0.5)
            ax1.set_xlim(-0.5, 0.5)
        ax1.set_title(f"{label}\n(Raw)", fontsize=12)
        ax1.set_xlabel("Time (s)")
        ax1.set_ylabel("Strain")

        # Row 2: Filtered waveform
        ax2 = fig.add_subplot(gs[1, col])
        if strain is not None:
            filtered = bandpass_filter(strain, sr)
            if filtered is not None:
                ax2.plot(t, filtered, color=color, linewidth=1.0)
                ax2.set_xlim(-0.5, 0.5)
        ax2.set_title("Bandpass Filtered\n(30-400 Hz)", fontsize=12)
        ax2.set_xlabel("Time (s)")
        ax2.set_ylabel("Strain")

        # Row 3: Whitened waveform
        ax3 = fig.add_subplot(gs[2, col])
        if strain is not None:
            whitened = whiten(bandpass_filter(strain, sr), sr)
            if whitened is not None:
                ax3.plot(t, whitened, color=color, linewidth=1.0)
                ax3.set_xlim(-0.5, 0.5)
        ax3.set_title("Whitened", fontsize=12)
        ax3.set_xlabel("Time (s)")
        ax3.set_ylabel("Normalized Strain")

    fig.suptitle(
        "Gravitational Wave Strain: Processing Pipeline",
        fontsize=20,
        fontweight="bold",
        y=0.98,
    )
    add_watermark(fig)
    save_figure(fig, output_path)


def plot_class_comparison_grid(manifests, output_path):
    """Create side-by-side class comparison with multiple examples."""
    fig = plt.figure(figsize=(20, 12))
    fig.patch.set_facecolor("white")

    # 5 columns: BBH, BNS, NSBH, NS-present (real), Noise
    # 3 rows: 3 examples each
    gs = fig.add_gridspec(3, 5, hspace=0.4, wspace=0.25)

    class_configs = [
        ("BBH", COLORS["BBH"]),
        ("BNS", COLORS["BNS"]),
        ("NSBH", COLORS["NSBH"]),
        ("NS-present", COLORS["NS-present"]),
        ("Noise", COLORS["Noise"]),
    ]

    for col, (cls, color) in enumerate(class_configs):
        # Get examples - find files that actually exist
        examples = []

        if cls == "Noise" and "noise_manifest" in manifests:
            df = manifests["noise_manifest"]
            count = 0
            for i in range(len(df)):
                if count >= 3:
                    break
                row = df.iloc[i]
                filepath = get_file_path(row, "noise")
                if filepath and os.path.exists(filepath):
                    examples.append((row, "noise"))
                    count += 1
        elif cls == "NS-present" and "event_manifest" in manifests:
            df = manifests["event_manifest"]
            subset = df[df["class_label"] == cls]
            count = 0
            for i in range(len(subset)):
                if count >= 3:
                    break
                row = subset.iloc[i]
                filepath = get_file_path(row, "event")
                if filepath and os.path.exists(filepath):
                    examples.append((row, "event"))
                    count += 1
        elif cls == "BBH":
            # Mix real and synthetic BBH
            if "event_manifest" in manifests:
                row = find_valid_event(manifests["event_manifest"], "event", "BBH")
                if row is not None:
                    examples.append((row, "event"))
            if "synthetic_manifest" in manifests:
                df = manifests["synthetic_manifest"]
                bbh = df[df["class_label"] == "BBH"]
                count = 0
                for i in range(len(bbh)):
                    if count >= 2:
                        break
                    row = bbh.iloc[i]
                    filepath = get_file_path(row, "synthetic")
                    if filepath and os.path.exists(filepath):
                        examples.append((row, "synthetic"))
                        count += 1
        else:
            # Synthetic BNS/NSBH
            if "synthetic_manifest" in manifests:
                df = manifests["synthetic_manifest"]
                subset = df[df["class_label"] == cls]
                count = 0
                for i in range(len(subset)):
                    if count >= 3:
                        break
                    row = subset.iloc[i]
                    filepath = get_file_path(row, "synthetic")
                    if filepath and os.path.exists(filepath):
                        examples.append((row, "synthetic"))
                        count += 1

        # Plot each example
        for row in range(3):
            ax = fig.add_subplot(gs[row, col])

            if row < len(examples):
                data_row, manifest_type = examples[row]
                filepath = get_file_path(data_row, manifest_type)
                strain, sr = load_strain_data(filepath)

                if strain is not None:
                    # Apply processing
                    filtered = bandpass_filter(strain, sr)
                    whitened = whiten(filtered, sr) if filtered is not None else None

                    if whitened is not None:
                        n = len(whitened)
                        t = np.linspace(-0.5, 0.5, min(int(sr), n))
                        center = n // 2
                        half = len(t) // 2
                        plot_data = whitened[center - half : center + half]
                        if len(plot_data) == len(t):
                            ax.plot(t, plot_data, color=color, linewidth=1.2)
                            ax.axvline(0, color="#333333", linestyle="--", alpha=0.3)
                else:
                    ax.text(
                        0.5,
                        0.5,
                        "N/A",
                        ha="center",
                        va="center",
                        transform=ax.transAxes,
                        fontsize=12,
                        color="#999999",
                    )
            else:
                ax.text(
                    0.5,
                    0.5,
                    "N/A",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=12,
                    color="#999999",
                )

            if row == 0:
                ax.set_title(cls, fontsize=14, fontweight="bold", color=color, pad=10)

            ax.set_xlim(-0.5, 0.5)
            if col == 0:
                ax.set_ylabel(f"Example {row+1}", fontsize=11)
            if row == 2:
                ax.set_xlabel("Time (s)", fontsize=11)

    fig.suptitle(
        "Class Comparison: Whitened Waveforms", fontsize=20, fontweight="bold", y=0.98
    )
    add_watermark(fig)
    save_figure(fig, output_path)


def plot_chirp_evolution(manifests, output_path):
    """Visualize chirp mass evolution in waveforms."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.patch.set_facecolor("white")

    # Get events sorted by chirp mass
    if "synthetic_manifest" not in manifests:
        plt.close(fig)
        return

    df = manifests["synthetic_manifest"]
    df_sorted = df.sort_values("chirp_mass_source")

    # Select 6 examples spanning chirp mass range
    n_examples = 6
    indices = np.linspace(0, len(df_sorted) - 1, n_examples, dtype=int)

    for idx, (ax_idx, data_idx) in enumerate(zip(range(6), indices)):
        row, col = idx // 3, idx % 3
        ax = axes[row, col]

        event = df_sorted.iloc[data_idx]
        filepath = get_file_path(event, "synthetic")
        strain, sr = load_strain_data(filepath)

        chirp_mass = event["chirp_mass_source"]
        cls = event["class_label"]
        color = COLORS.get(cls, COLORS["BBH"])

        if strain is not None:
            filtered = bandpass_filter(strain, sr)
            whitened = whiten(filtered, sr) if filtered is not None else None

            if whitened is not None:
                n = len(whitened)
                t = np.linspace(-0.5, 0.5, min(int(sr), n))
                center = n // 2
                half = len(t) // 2
                plot_data = whitened[center - half : center + half]

                if len(plot_data) == len(t):
                    ax.plot(t, plot_data, color=color, linewidth=1.2)
                    ax.axvline(0, color="#333333", linestyle="--", alpha=0.3)

        ax.set_title(f"ℳ = {chirp_mass:.1f} M☉ ({cls})", fontsize=12, pad=10)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Whitened Strain")
        ax.set_xlim(-0.5, 0.5)

    fig.suptitle(
        "Chirp Mass Evolution in Gravitational Waveforms",
        fontsize=20,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    add_watermark(fig)
    save_figure(fig, output_path)


def plot_detector_comparison(manifests, output_path):
    """Compare signals across different detectors."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.patch.set_facecolor("white")

    detectors = [("H1", COLORS["H1"]), ("L1", COLORS["L1"])]

    # Get one real and one synthetic event
    events = []
    if "event_manifest" in manifests:
        row = find_valid_event(manifests["event_manifest"], "event", None)
        if row is not None:
            events.append(("Real Event", row, "event"))

    if "synthetic_manifest" in manifests:
        row = find_valid_event(manifests["synthetic_manifest"], "synthetic", None)
        if row is not None:
            events.append(("Synthetic Event", row, "synthetic"))

    for row_idx, (label, event, mtype) in enumerate(events[:2]):
        filepath = get_file_path(event, mtype)

        for col_idx, (det, color) in enumerate(detectors):
            ax = axes[row_idx, col_idx]
            strain, sr = load_strain_data(filepath, detector=det)

            if strain is not None:
                filtered = bandpass_filter(strain, sr)
                whitened = whiten(filtered, sr) if filtered is not None else None

                if whitened is not None:
                    n = len(whitened)
                    t = np.linspace(-0.5, 0.5, min(int(sr), n))
                    center = n // 2
                    half = len(t) // 2
                    plot_data = whitened[center - half : center + half]

                    if len(plot_data) == len(t):
                        ax.plot(t, plot_data, color=color, linewidth=1.2)
                        ax.fill_between(t, plot_data, alpha=0.2, color=color)

            ax.set_title(f"{label} - {det}", fontsize=12, pad=10)
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Whitened Strain")
            ax.set_xlim(-0.5, 0.5)
            ax.axvline(0, color="#333333", linestyle="--", alpha=0.3)

    fig.suptitle(
        "Multi-Detector Signal Comparison", fontsize=20, fontweight="bold", y=0.98
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    add_watermark(fig)
    save_figure(fig, output_path)


def plot_signal_anatomy(manifests, output_path):
    """Detailed anatomy of a gravitational wave signal."""
    fig = plt.figure(figsize=(18, 14))
    fig.patch.set_facecolor("white")

    gs = fig.add_gridspec(3, 2, height_ratios=[2, 1, 1], hspace=0.3, wspace=0.25)

    # Get a good BBH example
    event = None
    mtype = None
    if "synthetic_manifest" in manifests:
        df = manifests["synthetic_manifest"]
        bbh = df[df["class_label"] == "BBH"]
        if len(bbh) > 0:
            # Get one with moderate chirp mass
            bbh_sorted = bbh.sort_values("chirp_mass_source")
            event = bbh_sorted.iloc[len(bbh_sorted) // 2]
            mtype = "synthetic"

    if event is None:
        plt.close(fig)
        return

    filepath = get_file_path(event, mtype)
    strain, sr = load_strain_data(filepath)

    if strain is None:
        plt.close(fig)
        return

    # Processing pipeline
    filtered = bandpass_filter(strain, sr)
    whitened = whiten(filtered, sr)

    n = len(whitened)
    t = np.linspace(-n / (2 * sr), n / (2 * sr), n)

    # Main waveform (full view)
    ax_main = fig.add_subplot(gs[0, :])
    ax_main.plot(t, whitened, color=COLORS["BBH"], linewidth=1.0, alpha=0.8)
    ax_main.axvline(
        0, color="#E53935", linestyle="-", linewidth=2, alpha=0.7, label="Merger"
    )
    ax_main.axvspan(-0.5, -0.1, alpha=0.1, color="#FFC107", label="Inspiral")
    ax_main.axvspan(-0.1, 0.1, alpha=0.1, color="#E53935", label="Merger")
    ax_main.axvspan(0.1, 0.5, alpha=0.1, color="#4CAF50", label="Ringdown")
    ax_main.set_xlim(-1.0, 1.0)
    ax_main.set_xlabel("Time relative to merger (s)", fontsize=14)
    ax_main.set_ylabel("Whitened Strain", fontsize=14)
    ax_main.set_title(
        f"Signal Anatomy: BBH (ℳ = {event['chirp_mass_source']:.1f} M☉)",
        fontsize=16,
        pad=15,
    )
    ax_main.legend(loc="upper left", fontsize=11)

    # Inspiral zoom
    ax_insp = fig.add_subplot(gs[1, 0])
    mask_insp = (t >= -0.5) & (t <= -0.1)
    ax_insp.plot(t[mask_insp], whitened[mask_insp], color="#FFC107", linewidth=1.2)
    ax_insp.set_title("Inspiral Phase (Frequency Increasing)", fontsize=12, pad=10)
    ax_insp.set_xlabel("Time (s)")
    ax_insp.set_ylabel("Strain")
    ax_insp.annotate(
        "→ Chirp",
        xy=(0.8, 0.9),
        xycoords="axes fraction",
        fontsize=11,
        fontweight="bold",
        color="#FFC107",
    )

    # Merger + Ringdown zoom
    ax_ring = fig.add_subplot(gs[1, 1])
    mask_ring = (t >= -0.15) & (t <= 0.3)
    ax_ring.plot(t[mask_ring], whitened[mask_ring], color="#E53935", linewidth=1.2)
    ax_ring.axvline(0, color="#333333", linestyle="--", alpha=0.5)
    ax_ring.set_title("Merger & Ringdown (Maximum Amplitude)", fontsize=12, pad=10)
    ax_ring.set_xlabel("Time (s)")
    ax_ring.set_ylabel("Strain")

    # Amplitude envelope
    ax_env = fig.add_subplot(gs[2, 0])
    from scipy.signal import hilbert

    analytic = hilbert(whitened)
    envelope = np.abs(analytic)
    ax_env.plot(t, envelope, color="#7B1FA2", linewidth=1.5)
    ax_env.fill_between(t, 0, envelope, alpha=0.3, color="#7B1FA2")
    ax_env.set_xlim(-1.0, 1.0)
    ax_env.set_title("Signal Envelope (Hilbert Transform)", fontsize=12, pad=10)
    ax_env.set_xlabel("Time (s)")
    ax_env.set_ylabel("Amplitude")

    # Instantaneous frequency
    ax_freq = fig.add_subplot(gs[2, 1])
    inst_phase = np.unwrap(np.angle(analytic))
    inst_freq = np.diff(inst_phase) * sr / (2 * np.pi)
    inst_freq = np.clip(inst_freq, 0, 500)  # Physical bounds
    ax_freq.plot(t[:-1], inst_freq, color="#00796B", linewidth=1.0, alpha=0.7)
    ax_freq.axhline(30, color="#333333", linestyle="--", alpha=0.3, label="Low cutoff")
    ax_freq.axhline(
        400, color="#333333", linestyle="--", alpha=0.3, label="High cutoff"
    )
    ax_freq.set_xlim(-1.0, 1.0)
    ax_freq.set_ylim(0, 500)
    ax_freq.set_title("Instantaneous Frequency (Chirp)", fontsize=12, pad=10)
    ax_freq.set_xlabel("Time (s)")
    ax_freq.set_ylabel("Frequency (Hz)")
    ax_freq.legend(loc="upper left", fontsize=9)

    add_watermark(fig)
    save_figure(fig, output_path)


def main():
    """Generate all waveform visualizations."""
    print("=" * 70)
    print("WAVEFORM VISUALIZATION (World-Class Edition)")
    print("=" * 70)

    manifests = load_all_manifests()
    print(f"\nLoaded manifests: {list(manifests.keys())}")
    for name, df in manifests.items():
        print(f"  • {name}: {len(df)} rows")

    print("\n1. Waveform comparison (processing pipeline)...")
    plot_waveform_comparison(manifests, OUTPUT_DIR / "01_waveform_comparison.png")

    print("\n2. Class comparison grid...")
    plot_class_comparison_grid(manifests, OUTPUT_DIR / "02_class_comparison_grid.png")

    print("\n3. Chirp mass evolution...")
    plot_chirp_evolution(manifests, OUTPUT_DIR / "03_chirp_evolution.png")

    print("\n4. Detector comparison...")
    plot_detector_comparison(manifests, OUTPUT_DIR / "04_detector_comparison.png")

    print("\n5. Signal anatomy...")
    plot_signal_anatomy(manifests, OUTPUT_DIR / "05_signal_anatomy.png")

    print(f"\n{'=' * 70}")
    print(f"✓ All waveform visualizations saved to: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
