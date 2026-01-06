#!/usr/bin/env python
"""
FEATURE EXTRACTION PIPELINE FOR PHASE 1
=========================================
Extract quantitative features from spectrograms for ML classification.

Features organized into categories:
1. Ridge/Chirp Features - capture signal evolution
2. Band Power Features - frequency distribution
3. Spectral Statistics - global spectral properties
4. Temporal Features - time evolution
5. Morphological Features - shape characteristics
6. Physics-Informed Features - astrophysical priors

Output: data/features/features.parquet
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
import warnings

import numpy as np
import pandas as pd
from scipy import ndimage, signal, stats
from scipy.optimize import curve_fit
from tqdm import tqdm

warnings.filterwarnings("ignore")

# ============================================================================
# CONFIGURATION
# ============================================================================

PROJECT_ROOT = Path(__file__).parent.parent
MATRICES_DIR = PROJECT_ROOT / "data" / "spectrograms" / "matrices"
FEATURES_DIR = PROJECT_ROOT / "data" / "features"
MANIFESTS_DIR = PROJECT_ROOT / "manifests"

# Feature extraction parameters
FREQ_BANDS = [
    (20, 50),  # Low - seismic boundary
    (50, 100),  # Low-mid
    (100, 200),  # Mid - typical BBH merger
    (200, 350),  # High-mid
    (350, 500),  # High - NS mergers
]

# Ridge detection
RIDGE_PERCENTILE = 90  # Top 10% power for ridge

# Physics constants
C = 299792458  # m/s
G = 6.67430e-11  # m^3 kg^-1 s^-2
MSUN = 1.989e30  # kg

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================


def load_spectrogram(filepath):
    """Load spectrogram from .npz file."""
    try:
        data = np.load(filepath)
        return data["frequencies"], data["times"], data["spectrogram"]
    except Exception as e:
        logger.warning(f"Failed to load {filepath}: {e}")
        return None, None, None


def safe_stat(func, arr, default=0.0):
    """Safely compute statistic, return default on error."""
    try:
        arr = np.asarray(arr).flatten()
        arr = arr[np.isfinite(arr)]
        if len(arr) == 0:
            return default
        result = func(arr)
        return float(result) if np.isfinite(result) else default
    except:
        return default


# ============================================================================
# 1. RIDGE / CHIRP FEATURES
# ============================================================================


def extract_ridge(Sxx, freqs, times, percentile=RIDGE_PERCENTILE):
    """
    Extract the main chirp ridge from spectrogram.
    Returns ridge frequencies and times.
    """
    # Find ridge as max frequency at each time
    ridge_idx = np.argmax(Sxx, axis=0)
    ridge_freqs = freqs[ridge_idx]
    ridge_power = np.array([Sxx[ridge_idx[i], i] for i in range(len(times))])

    # Filter to high-power regions (actual signal)
    threshold = np.percentile(Sxx, percentile)
    mask = ridge_power > threshold

    if mask.sum() < 5:
        return None, None, None

    return ridge_freqs[mask], times[mask], ridge_power[mask]


def chirp_model(t, f0, k):
    """Simple chirp model: f(t) = f0 + k*t"""
    return f0 + k * t


def extract_ridge_features(Sxx, freqs, times):
    """Extract features from the chirp ridge."""
    features = {}

    ridge_f, ridge_t, ridge_p = extract_ridge(Sxx, freqs, times)

    if ridge_f is None or len(ridge_f) < 5:
        # No clear ridge found
        features["ridge_detected"] = 0
        features["ridge_slope"] = 0
        features["ridge_duration"] = 0
        features["ridge_freq_start"] = 0
        features["ridge_freq_end"] = 0
        features["ridge_freq_max"] = 0
        features["ridge_freq_range"] = 0
        features["ridge_freq_mean"] = 0
        features["ridge_freq_std"] = 0
        features["ridge_curvature"] = 0
        features["ridge_power_mean"] = 0
        features["ridge_power_max"] = 0
        return features

    features["ridge_detected"] = 1

    # Duration
    features["ridge_duration"] = ridge_t.max() - ridge_t.min()

    # Frequency statistics
    features["ridge_freq_start"] = ridge_f[0]
    features["ridge_freq_end"] = ridge_f[-1]
    features["ridge_freq_max"] = ridge_f.max()
    features["ridge_freq_range"] = ridge_f.max() - ridge_f.min()
    features["ridge_freq_mean"] = safe_stat(np.mean, ridge_f)
    features["ridge_freq_std"] = safe_stat(np.std, ridge_f)

    # Fit linear chirp to get slope (df/dt)
    try:
        # Shift time to start at 0 for fitting
        t_shifted = ridge_t - ridge_t.min()
        popt, _ = curve_fit(
            chirp_model, t_shifted, ridge_f, p0=[ridge_f[0], 100], maxfev=1000
        )
        features["ridge_slope"] = popt[1]  # df/dt in Hz/s
    except:
        # Fallback: simple linear regression
        if len(ridge_t) > 1:
            slope = (ridge_f[-1] - ridge_f[0]) / (ridge_t[-1] - ridge_t[0] + 1e-10)
            features["ridge_slope"] = slope
        else:
            features["ridge_slope"] = 0

    # Curvature (second derivative) - indicates chirp acceleration
    if len(ridge_f) > 10:
        df_dt = np.gradient(ridge_f, ridge_t)
        d2f_dt2 = np.gradient(df_dt, ridge_t)
        features["ridge_curvature"] = safe_stat(np.mean, np.abs(d2f_dt2))
    else:
        features["ridge_curvature"] = 0

    # Power statistics
    features["ridge_power_mean"] = safe_stat(np.mean, ridge_p)
    features["ridge_power_max"] = safe_stat(np.max, ridge_p)

    return features


# ============================================================================
# 2. BAND POWER FEATURES
# ============================================================================


def extract_band_power_features(Sxx, freqs, times):
    """Extract power in different frequency bands."""
    features = {}

    total_power = Sxx.sum() + 1e-20
    band_powers = []

    for i, (f_low, f_high) in enumerate(FREQ_BANDS):
        mask = (freqs >= f_low) & (freqs < f_high)
        if mask.sum() > 0:
            band_power = Sxx[mask, :].sum()
            band_powers.append(band_power)
            features[f"band_power_{f_low}_{f_high}"] = band_power
            features[f"band_ratio_{f_low}_{f_high}"] = band_power / total_power
        else:
            band_powers.append(0)
            features[f"band_power_{f_low}_{f_high}"] = 0
            features[f"band_ratio_{f_low}_{f_high}"] = 0

    # Cross-band ratios (important for BBH vs NS)
    if band_powers[0] > 0:
        features["high_low_ratio"] = band_powers[-1] / (band_powers[0] + 1e-20)
    else:
        features["high_low_ratio"] = 0

    if band_powers[1] > 0:
        features["high_mid_ratio"] = band_powers[-1] / (band_powers[1] + 1e-20)
    else:
        features["high_mid_ratio"] = 0

    # Band power evolution (how power moves between bands over time)
    n_time = Sxx.shape[1]
    half = n_time // 2

    for i, (f_low, f_high) in enumerate(FREQ_BANDS[:3]):  # First 3 bands
        mask = (freqs >= f_low) & (freqs < f_high)
        if mask.sum() > 0:
            early = Sxx[mask, :half].sum()
            late = Sxx[mask, half:].sum()
            features[f"band_evolution_{f_low}_{f_high}"] = (late - early) / (
                early + late + 1e-20
            )

    return features


# ============================================================================
# 3. SPECTRAL STATISTICS
# ============================================================================


def extract_spectral_features(Sxx, freqs, times):
    """Extract global spectral statistics."""
    features = {}

    # Power spectrum (marginal over time)
    power_spectrum = Sxx.sum(axis=1)
    power_spectrum = power_spectrum / (power_spectrum.sum() + 1e-20)

    # Spectral centroid (center of mass)
    features["spectral_centroid"] = safe_stat(
        lambda x: np.sum(freqs * power_spectrum), power_spectrum
    )

    # Spectral spread (standard deviation)
    centroid = features["spectral_centroid"]
    features["spectral_spread"] = safe_stat(
        lambda x: np.sqrt(np.sum(((freqs - centroid) ** 2) * power_spectrum)),
        power_spectrum,
    )

    # Spectral skewness
    spread = features["spectral_spread"] + 1e-10
    features["spectral_skewness"] = safe_stat(
        lambda x: np.sum(((freqs - centroid) ** 3) * power_spectrum) / (spread**3),
        power_spectrum,
    )

    # Spectral kurtosis
    features["spectral_kurtosis"] = safe_stat(
        lambda x: np.sum(((freqs - centroid) ** 4) * power_spectrum) / (spread**4),
        power_spectrum,
    )

    # Spectral entropy (complexity/randomness)
    ps_norm = power_spectrum + 1e-20
    ps_norm = ps_norm / ps_norm.sum()
    features["spectral_entropy"] = -np.sum(ps_norm * np.log2(ps_norm + 1e-20))

    # Spectral flatness (how noise-like)
    geometric_mean = np.exp(np.mean(np.log(power_spectrum + 1e-20)))
    arithmetic_mean = np.mean(power_spectrum) + 1e-20
    features["spectral_flatness"] = geometric_mean / arithmetic_mean

    # Spectral rolloff (frequency below which X% of power)
    cumsum = np.cumsum(power_spectrum)
    total = cumsum[-1]
    for pct, name in [(0.85, "rolloff_85"), (0.95, "rolloff_95")]:
        idx = np.searchsorted(cumsum, pct * total)
        features[f"spectral_{name}"] = freqs[min(idx, len(freqs) - 1)]

    # Peak frequency
    features["spectral_peak_freq"] = freqs[np.argmax(power_spectrum)]

    # Number of spectral peaks
    peaks, _ = signal.find_peaks(
        power_spectrum, height=np.percentile(power_spectrum, 75)
    )
    features["spectral_n_peaks"] = len(peaks)

    return features


# ============================================================================
# 4. TEMPORAL FEATURES
# ============================================================================


def extract_temporal_features(Sxx, freqs, times):
    """Extract time-evolution features."""
    features = {}

    # Power envelope (marginal over frequency)
    power_envelope = Sxx.sum(axis=0)
    power_envelope = power_envelope / (power_envelope.max() + 1e-20)

    # Temporal centroid
    total = power_envelope.sum() + 1e-20
    features["temporal_centroid"] = np.sum(times * power_envelope) / total

    # Temporal spread
    tc = features["temporal_centroid"]
    features["temporal_spread"] = np.sqrt(
        np.sum(((times - tc) ** 2) * power_envelope) / total
    )

    # Rise time (time to reach peak)
    peak_idx = np.argmax(power_envelope)
    features["temporal_rise_time"] = times[peak_idx] - times[0]

    # Decay time (time from peak to end)
    features["temporal_decay_time"] = times[-1] - times[peak_idx]

    # Rise/decay asymmetry
    rise = features["temporal_rise_time"]
    decay = features["temporal_decay_time"]
    features["temporal_asymmetry"] = (decay - rise) / (decay + rise + 1e-10)

    # Signal duration above threshold
    threshold = 0.1 * power_envelope.max()
    above_threshold = power_envelope > threshold
    features["signal_duration"] = np.sum(above_threshold) * (times[1] - times[0])

    # Time to peak power
    features["time_to_peak"] = times[peak_idx]

    # Power at merger (t=0)
    t0_idx = np.argmin(np.abs(times))
    features["power_at_merger"] = power_envelope[t0_idx]

    # Pre vs post merger power
    pre_merger = power_envelope[times < 0].sum()
    post_merger = power_envelope[times >= 0].sum()
    features["pre_post_ratio"] = pre_merger / (post_merger + 1e-20)

    return features


# ============================================================================
# 5. MORPHOLOGICAL FEATURES
# ============================================================================


def extract_morphological_features(Sxx, freqs, times):
    """Extract shape and texture features."""
    features = {}

    # Normalize spectrogram
    Sxx_norm = Sxx / (Sxx.max() + 1e-20)

    # SNR proxy (peak to median ratio)
    features["snr_proxy"] = Sxx.max() / (np.median(Sxx) + 1e-20)

    # Dynamic range
    Sxx_pos = Sxx[Sxx > 0]
    if len(Sxx_pos) > 0:
        features["dynamic_range"] = np.log10(Sxx_pos.max() / (Sxx_pos.min() + 1e-20))
    else:
        features["dynamic_range"] = 0

    # Sparsity (fraction above threshold)
    threshold = np.percentile(Sxx, 90)
    features["sparsity"] = np.sum(Sxx > threshold) / Sxx.size

    # Concentration (how localized is the power)
    sorted_power = np.sort(Sxx.flatten())[::-1]
    cumsum = np.cumsum(sorted_power)
    total = cumsum[-1]
    # Fraction of pixels containing 50% of power
    idx_50 = np.searchsorted(cumsum, 0.5 * total)
    features["concentration_50"] = idx_50 / len(sorted_power)

    # Texture: variance of local gradients
    grad_f = np.gradient(Sxx_norm, axis=0)
    grad_t = np.gradient(Sxx_norm, axis=1)
    features["texture_gradient_f"] = safe_stat(np.std, grad_f)
    features["texture_gradient_t"] = safe_stat(np.std, grad_t)

    # Blob counting (connected components above threshold)
    binary = Sxx_norm > 0.3
    labeled, n_blobs = ndimage.label(binary)
    features["n_blobs"] = n_blobs

    # Largest blob size
    if n_blobs > 0:
        blob_sizes = ndimage.sum(binary, labeled, range(1, n_blobs + 1))
        features["largest_blob_size"] = max(blob_sizes) / binary.size
    else:
        features["largest_blob_size"] = 0

    # Statistical moments of power distribution
    flat = Sxx.flatten()
    features["power_mean"] = safe_stat(np.mean, flat)
    features["power_std"] = safe_stat(np.std, flat)
    features["power_skewness"] = safe_stat(stats.skew, flat)
    features["power_kurtosis"] = safe_stat(stats.kurtosis, flat)

    return features


# ============================================================================
# 6. PHYSICS-INFORMED FEATURES
# ============================================================================


def chirp_mass_from_freq_evolution(f, df_dt):
    """
    Estimate chirp mass from frequency evolution.

    From GW theory: df/dt = (96/5) * pi^(8/3) * (G*Mc/c^3)^(5/3) * f^(11/3)
    """
    try:
        # Rearrange: Mc = c^3/G * (5/(96*pi^(8/3)) * df/dt * f^(-11/3))^(3/5)
        if f > 0 and df_dt > 0:
            factor = (5 / 96) * (1 / np.pi) ** (8 / 3)
            Mc_SI = (C**3 / G) * (factor * df_dt * f ** (-11 / 3)) ** (3 / 5)
            Mc_solar = Mc_SI / MSUN
            # Sanity check (0.5 to 200 solar masses)
            if 0.5 < Mc_solar < 200:
                return Mc_solar
    except:
        pass
    return 0


def extract_physics_features(Sxx, freqs, times):
    """Extract physics-informed features."""
    features = {}

    # Get ridge for physics calculations
    ridge_f, ridge_t, ridge_p = extract_ridge(Sxx, freqs, times)

    if ridge_f is not None and len(ridge_f) > 10:
        # Estimate df/dt from ridge
        df_dt = np.gradient(ridge_f, ridge_t)

        # Use median to be robust
        median_f = np.median(ridge_f)
        median_df_dt = np.median(df_dt[df_dt > 0]) if np.any(df_dt > 0) else 0

        # Estimated chirp mass
        features["estimated_chirp_mass"] = chirp_mass_from_freq_evolution(
            median_f, median_df_dt
        )

        # ISCO frequency estimate (f_ISCO ~ 4400 / M_total Hz for Schwarzschild)
        # For chirp mass Mc: M_total ~ 2.2 * Mc (equal mass assumption)
        if features["estimated_chirp_mass"] > 0:
            M_total_est = 2.2 * features["estimated_chirp_mass"]
            features["estimated_f_isco"] = 4400 / M_total_est
        else:
            features["estimated_f_isco"] = 0

        # Compare observed max freq to ISCO estimate
        features["freq_max_to_isco"] = ridge_f.max() / (
            features["estimated_f_isco"] + 1e-10
        )

        # Chirp rate at different frequencies
        for f_ref in [50, 100, 200]:
            mask = np.abs(ridge_f - f_ref) < 20
            if mask.sum() > 3:
                features[f"chirp_rate_at_{f_ref}Hz"] = safe_stat(np.median, df_dt[mask])
            else:
                features[f"chirp_rate_at_{f_ref}Hz"] = 0
    else:
        features["estimated_chirp_mass"] = 0
        features["estimated_f_isco"] = 0
        features["freq_max_to_isco"] = 0
        features["chirp_rate_at_50Hz"] = 0
        features["chirp_rate_at_100Hz"] = 0
        features["chirp_rate_at_200Hz"] = 0

    # High-frequency content indicator (NS events have more)
    high_power = Sxx[freqs > 300, :].sum()
    low_power = Sxx[freqs < 100, :].sum()
    features["high_freq_indicator"] = high_power / (low_power + 1e-20)

    # Frequency at peak power (lower for BBH, higher for NS)
    power_spectrum = Sxx.sum(axis=1)
    features["freq_at_peak_power"] = freqs[np.argmax(power_spectrum)]

    return features


# ============================================================================
# MASTER EXTRACTION FUNCTION
# ============================================================================


def extract_all_features(filepath):
    """Extract all features from a spectrogram file."""
    freqs, times, Sxx = load_spectrogram(filepath)

    if Sxx is None:
        return None

    features = {}

    # 1. Ridge features
    features.update(extract_ridge_features(Sxx, freqs, times))

    # 2. Band power features
    features.update(extract_band_power_features(Sxx, freqs, times))

    # 3. Spectral features
    features.update(extract_spectral_features(Sxx, freqs, times))

    # 4. Temporal features
    features.update(extract_temporal_features(Sxx, freqs, times))

    # 5. Morphological features
    features.update(extract_morphological_features(Sxx, freqs, times))

    # 6. Physics-informed features
    features.update(extract_physics_features(Sxx, freqs, times))

    return features


# ============================================================================
# MAIN PIPELINE
# ============================================================================


def process_category(category_dir, category_name, manifest_df=None):
    """Process all spectrograms in a category directory."""
    results = []

    # Find all .npz files
    npz_files = list(category_dir.rglob("*.npz"))

    if len(npz_files) == 0:
        logger.warning(f"No .npz files found in {category_dir}")
        return results

    for filepath in tqdm(npz_files, desc=category_name):
        name = filepath.stem

        # Extract features
        features = extract_all_features(filepath)

        if features is None:
            continue

        # Add metadata
        features["name"] = name
        features["category"] = category_name

        # Determine class label
        if category_name == "real":
            # Look up in manifest
            if manifest_df is not None and "event_name" in manifest_df.columns:
                match = manifest_df[manifest_df["event_name"] == name]
                if len(match) > 0:
                    features["class_label"] = match.iloc[0].get(
                        "class_label", "unknown"
                    )
                    features["run"] = match.iloc[0].get("run", "unknown")
                else:
                    features["class_label"] = "unknown"
                    features["run"] = "unknown"
            else:
                features["class_label"] = "unknown"
                features["run"] = "unknown"
        elif category_name == "noise":
            features["class_label"] = "Noise"
            features["run"] = "noise"
        else:
            # Synthetic - get class from subdirectory
            parent = filepath.parent.name
            if parent == "bbh":
                features["class_label"] = "BBH"
            elif parent == "bns":
                features["class_label"] = "BNS"
            elif parent == "nsbh":
                features["class_label"] = "NSBH"
            else:
                features["class_label"] = "unknown"
            features["run"] = "synthetic"

        # Binary label for Phase 1
        if features["class_label"] in ["BNS", "NSBH", "NS-present"]:
            features["binary_label"] = "NS-present"
        elif features["class_label"] == "BBH":
            features["binary_label"] = "BBH"
        elif features["class_label"] == "Noise":
            features["binary_label"] = "Noise"
        else:
            features["binary_label"] = "unknown"

        results.append(features)

    return results


def main():
    print("=" * 70)
    print("FEATURE EXTRACTION PIPELINE - PHASE 1")
    print("=" * 70)

    # Create output directory
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)

    # Load manifest for labels
    event_manifest = None
    manifest_path = MANIFESTS_DIR / "event_manifest.parquet"
    if manifest_path.exists():
        event_manifest = pd.read_parquet(manifest_path)
        logger.info(f"Loaded event manifest: {len(event_manifest)} rows")

    all_features = []

    # Process real events
    real_dir = MATRICES_DIR / "real"
    if real_dir.exists():
        print("\n" + "=" * 50)
        print("EXTRACTING FEATURES: REAL EVENTS")
        print("=" * 50)
        features = process_category(real_dir, "real", event_manifest)
        all_features.extend(features)
        print(f"✓ Extracted {len(features)} real event features")

    # Process synthetic events
    synthetic_dir = MATRICES_DIR / "synthetic"
    if synthetic_dir.exists():
        print("\n" + "=" * 50)
        print("EXTRACTING FEATURES: SYNTHETIC EVENTS")
        print("=" * 50)
        features = process_category(synthetic_dir, "synthetic")
        all_features.extend(features)
        print(f"✓ Extracted {len(features)} synthetic event features")

    # Process noise
    noise_dir = MATRICES_DIR / "noise"
    if noise_dir.exists():
        print("\n" + "=" * 50)
        print("EXTRACTING FEATURES: NOISE SEGMENTS")
        print("=" * 50)
        features = process_category(noise_dir, "noise")
        all_features.extend(features)
        print(f"✓ Extracted {len(features)} noise segment features")

    # Create DataFrame
    df = pd.DataFrame(all_features)

    # Reorder columns - metadata first
    meta_cols = ["name", "category", "class_label", "binary_label", "run"]
    feature_cols = [c for c in df.columns if c not in meta_cols]
    df = df[meta_cols + sorted(feature_cols)]

    # Fill NaN values with 0 (safe default for failed computations)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(0)

    # Replace any inf values with 0
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], 0)

    # Summary
    print("\n" + "=" * 70)
    print("FEATURE EXTRACTION SUMMARY")
    print("=" * 70)

    print(f"\nTotal samples: {len(df)}")
    print(f"Total features: {len(feature_cols)}")

    print("\nClass distribution:")
    print(df["class_label"].value_counts().to_string())

    print("\nBinary label distribution:")
    print(df["binary_label"].value_counts().to_string())

    print("\nCategory distribution:")
    print(df["category"].value_counts().to_string())

    # Save features
    output_path = FEATURES_DIR / "features.parquet"
    df.to_parquet(output_path, index=False)
    print(f"\n✓ Features saved to: {output_path}")

    # Also save as CSV for easy inspection
    csv_path = FEATURES_DIR / "features.csv"
    df.to_csv(csv_path, index=False)
    print(f"✓ CSV backup saved to: {csv_path}")

    # Feature statistics
    print("\n" + "=" * 50)
    print("FEATURE STATISTICS (numeric features)")
    print("=" * 50)

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    print(f"\nNumeric features: {len(numeric_cols)}")

    # Check for any NaN or inf
    nan_counts = df[numeric_cols].isna().sum()
    if nan_counts.sum() > 0:
        print("\n⚠️ Features with NaN values:")
        print(nan_counts[nan_counts > 0].to_string())
    else:
        print("\n✓ No NaN values in features")

    print("\n" + "=" * 70)
    print("DONE! Ready for Phase 1 ML training.")
    print("=" * 70)

    return df


if __name__ == "__main__":
    df = main()
    df = main()
    df = main()
