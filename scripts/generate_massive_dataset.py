#!/usr/bin/env python3
"""
MASSIVE SYNTHETIC DATA GENERATION PIPELINE
==========================================

Generate thousands of synthetic gravitational wave events for training
a world-class CNN model. Uses high-quality Post-Newtonian waveforms
with realistic parameter distributions.

Target: 2000+ BBH, 2000+ NS-present samples
Output: HDF5 strain files + NPZ spectrograms

Usage:
    python scripts/generate_massive_dataset.py --n-bbh 2000 --n-ns 2000
    python scripts/generate_massive_dataset.py --n-bbh 5000 --n-ns 5000 --workers 8
"""

import argparse
import logging
import multiprocessing as mp
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy import signal
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

warnings.filterwarnings("ignore")

# Add project root
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(PROJECT_ROOT / "outputs/logs/massive_generation.log"),
    ],
)
logger = logging.getLogger(__name__)

# =============================================================================
# PHYSICAL CONSTANTS
# =============================================================================

G = 6.67430e-11  # m^3 kg^-1 s^-2
c = 299792458.0  # m/s
M_SUN = 1.98847e30  # kg
MPC = 3.08567758e22  # meters
PI = np.pi


# =============================================================================
# HIGH-QUALITY WAVEFORM GENERATION (3.5PN Approximation)
# =============================================================================


@dataclass
class WaveformParams:
    """CBC waveform parameters."""

    mass1: float  # Solar masses
    mass2: float  # Solar masses
    spin1z: float = 0.0
    spin2z: float = 0.0
    distance: float = 100.0  # Mpc
    inclination: float = 0.0  # Radians
    coa_phase: float = 0.0  # Radians
    f_lower: float = 20.0  # Hz

    @property
    def chirp_mass(self) -> float:
        m1, m2 = self.mass1, self.mass2
        return (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2

    @property
    def total_mass(self) -> float:
        return self.mass1 + self.mass2

    @property
    def eta(self) -> float:
        m1, m2 = self.mass1, self.mass2
        return (m1 * m2) / (m1 + m2) ** 2

    @property
    def q(self) -> float:
        """Mass ratio q = m2/m1 <= 1"""
        return min(self.mass1, self.mass2) / max(self.mass1, self.mass2)


def generate_3_5pn_waveform(
    params: WaveformParams,
    sample_rate: int = 4096,
    duration: float = 32.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate high-quality 3.5PN TaylorF2-like waveform.

    This uses the full 3.5 Post-Newtonian phase evolution which is
    much more accurate than simple Newtonian chirp.

    Reference: Blanchet et al., PRD 65 (2002) 061501
    """
    dt = 1.0 / sample_rate

    # Convert to SI
    m1_si = params.mass1 * M_SUN
    m2_si = params.mass2 * M_SUN
    M_total = m1_si + m2_si
    eta = params.eta
    mc_si = params.chirp_mass * M_SUN
    distance_si = params.distance * MPC

    # Useful combinations
    gamma_E = 0.5772156649  # Euler's constant

    # ISCO frequency
    f_isco = c**3 / (6**1.5 * PI * G * M_total)

    # Generate frequency array for TaylorF2
    # We'll compute in frequency domain then IFFT
    n_samples = int(duration * sample_rate)
    freqs = np.fft.rfftfreq(n_samples, dt)

    # Only use frequencies in valid range
    valid = (freqs >= params.f_lower) & (freqs <= f_isco)

    # Initialize
    amplitude = np.zeros(len(freqs), dtype=complex)

    # Dimensionless frequency parameter
    v = np.zeros(len(freqs))
    v[valid] = (PI * G * M_total * freqs[valid] / c**3) ** (1 / 3)

    # 3.5PN phase coefficients
    psi_0 = 3 / (128 * eta)
    psi_2 = 5 / 9 * (743 / 336 + 11 / 4 * eta)
    psi_3 = -16 * PI
    psi_4 = 5 * (3058673 / 1016064 + 5429 / 1008 * eta + 617 / 144 * eta**2)
    psi_5 = (
        PI * (38645 / 756 - 65 / 9 * eta) * (1 + np.log(v[valid] / v[valid][0] + 1e-10))
    )
    psi_6 = (
        11583231236531 / 4694215680
        - 640 / 3 * PI**2
        - 6848 / 21 * gamma_E
        + eta * (-15737765635 / 3048192 + 2255 / 12 * PI**2)
        + 76055 / 1728 * eta**2
        - 127825 / 1296 * eta**3
        - 6848 / 21 * np.log(4 * v[valid])
    )
    psi_7 = PI * (77096675 / 254016 + 378515 / 1512 * eta - 74045 / 756 * eta**2)

    # Full 3.5PN phase
    phase = np.zeros(len(freqs))
    phase[valid] = (
        psi_0
        * v[valid] ** (-5)
        * (
            1
            + psi_2 * v[valid] ** 2
            + psi_3 * v[valid] ** 3
            + psi_4 * v[valid] ** 4
            + psi_5 * v[valid] ** 5
            + psi_6 * v[valid] ** 6
            + psi_7 * v[valid] ** 7
        )
    )

    # Add coalescence phase
    phase[valid] += 2 * PI * freqs[valid] * duration - params.coa_phase

    # Amplitude (leading order with inclination)
    iota = params.inclination
    F_plus = (1 + np.cos(iota) ** 2) / 2
    F_cross = np.cos(iota)

    # Amplitude scaling
    A0 = (G * mc_si / c**2) / distance_si * (PI * G * mc_si / c**3) ** (-1 / 6)
    amp_f = np.zeros(len(freqs))
    amp_f[valid] = A0 * freqs[valid] ** (-7 / 6) * np.sqrt(F_plus**2 + F_cross**2)

    # Combine amplitude and phase
    amplitude[valid] = amp_f[valid] * np.exp(-1j * phase[valid])

    # Apply low frequency taper
    taper_freqs = (freqs >= params.f_lower) & (freqs < params.f_lower * 1.5)
    if np.any(taper_freqs):
        taper = 0.5 * (
            1
            - np.cos(
                PI * (freqs[taper_freqs] - params.f_lower) / (0.5 * params.f_lower)
            )
        )
        amplitude[taper_freqs] *= taper

    # IFFT to time domain
    strain = np.fft.irfft(amplitude, n_samples) * sample_rate

    # Time array centered on merger
    t = np.arange(n_samples) * dt - duration / 2

    # Roll to put merger near center
    peak_idx = np.argmax(np.abs(strain))
    center_idx = n_samples // 2
    shift = center_idx - peak_idx
    strain = np.roll(strain, shift)

    return t, strain.astype(np.float32)


def generate_imr_waveform(
    params: WaveformParams,
    sample_rate: int = 4096,
    duration: float = 32.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate IMRPhenom-like waveform with inspiral-merger-ringdown.

    This adds phenomenological merger and ringdown to the PN inspiral.
    """
    # Generate inspiral
    t, h_insp = generate_3_5pn_waveform(params, sample_rate, duration)

    # For BBH, add merger-ringdown
    if params.total_mass > 5:
        n_samples = len(h_insp)
        dt = 1.0 / sample_rate

        # Final BH parameters (fits from NR)
        m_final = (
            params.total_mass * (1 - 0.0547 * params.eta - 0.01 * params.eta**2) * M_SUN
        )
        a_final = params.eta * (3.464 - 2.9 * params.eta)  # Dimensionless spin

        # QNM frequency and damping (fits)
        f_qnm = c**3 / (2 * PI * G * m_final) * (1 - 0.63 * (1 - a_final) ** 0.3)
        Q = 2 * (1 - a_final) ** (-0.45)  # Quality factor
        tau_damp = Q / (PI * f_qnm)

        # Find merger (peak amplitude)
        merger_idx = np.argmax(np.abs(h_insp))

        # Generate ringdown
        t_ring = np.arange(0, 0.5, dt)  # 0.5s ringdown
        h_ring = (
            np.abs(h_insp[merger_idx])
            * np.exp(-t_ring / tau_damp)
            * np.cos(2 * PI * f_qnm * t_ring + params.coa_phase)
        )

        # Smooth transition
        transition_samples = int(0.01 * sample_rate)  # 10ms transition
        if merger_idx + len(h_ring) < n_samples:
            # Create smooth blend
            blend = np.linspace(0, 1, transition_samples)
            end_insp = merger_idx + transition_samples

            h_insp[merger_idx:end_insp] = (
                h_insp[merger_idx:end_insp] * (1 - blend)
                + h_ring[:transition_samples] * blend
            )

            # Add rest of ringdown
            end_ring = min(end_insp + len(h_ring) - transition_samples, n_samples)
            ring_len = end_ring - end_insp
            h_insp[end_insp:end_ring] = h_ring[
                transition_samples : transition_samples + ring_len
            ]

    return t, h_insp


# =============================================================================
# PARAMETER SAMPLING (Astrophysically Motivated)
# =============================================================================


class ParameterSampler:
    """Sample CBC parameters from astrophysical distributions."""

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)

    def sample_bbh(self) -> WaveformParams:
        """Sample BBH parameters from LVK O3 population."""
        # Power law + peak mass distribution (Talbot & Thrane 2018)
        # Primary mass: power law with gaussian peak
        if self.rng.random() < 0.4:
            # Gaussian peak around 35 Msun
            mass1 = np.clip(self.rng.normal(35, 5), 10, 80)
        else:
            # Power law
            mass1 = self._power_law(5, 80, -2.3)

        # Mass ratio distribution (peaked towards equal mass)
        q = self._power_law(0.2, 1.0, 1.0)  # Slightly prefer equal mass
        mass2 = q * mass1

        # Ensure m2 in valid range
        mass2 = max(5.0, min(mass2, mass1))

        # Spins: isotropic with preference for aligned
        spin1z = self._truncated_normal(0, 0.3, -0.99, 0.99)
        spin2z = self._truncated_normal(0, 0.3, -0.99, 0.99)

        # Distance: uniform in comoving volume (d^2 weighting)
        distance = self._uniform_volume(100, 3000)

        # Orientation
        inclination = np.arccos(self.rng.uniform(-1, 1))
        coa_phase = self.rng.uniform(0, 2 * PI)

        return WaveformParams(
            mass1=mass1,
            mass2=mass2,
            spin1z=spin1z,
            spin2z=spin2z,
            distance=distance,
            inclination=inclination,
            coa_phase=coa_phase,
            f_lower=20.0,
        )

    def sample_bns(self) -> WaveformParams:
        """Sample BNS parameters."""
        # NS masses from galactic DNS observations
        mass1 = self._truncated_normal(1.35, 0.13, 1.0, 2.2)
        mass2 = self._truncated_normal(1.35, 0.13, 1.0, min(mass1, 2.2))

        # NS spins are small
        spin1z = self._truncated_normal(0, 0.02, -0.05, 0.05)
        spin2z = self._truncated_normal(0, 0.02, -0.05, 0.05)

        # BNS are closer (lower mass = weaker signal)
        distance = self._uniform_volume(10, 300)

        inclination = np.arccos(self.rng.uniform(-1, 1))
        coa_phase = self.rng.uniform(0, 2 * PI)

        return WaveformParams(
            mass1=mass1,
            mass2=mass2,
            spin1z=spin1z,
            spin2z=spin2z,
            distance=distance,
            inclination=inclination,
            coa_phase=coa_phase,
            f_lower=20.0,
        )

    def sample_nsbh(self) -> WaveformParams:
        """Sample NSBH parameters."""
        # BH mass
        mass1 = self._power_law(5, 40, -2.3)

        # NS mass
        mass2 = self._truncated_normal(1.35, 0.15, 1.0, 2.5)

        # BH can have significant spin
        spin1z = self._truncated_normal(0, 0.4, -0.99, 0.99)
        # NS spin is small
        spin2z = self._truncated_normal(0, 0.02, -0.05, 0.05)

        distance = self._uniform_volume(50, 800)

        inclination = np.arccos(self.rng.uniform(-1, 1))
        coa_phase = self.rng.uniform(0, 2 * PI)

        return WaveformParams(
            mass1=mass1,
            mass2=mass2,
            spin1z=spin1z,
            spin2z=spin2z,
            distance=distance,
            inclination=inclination,
            coa_phase=coa_phase,
            f_lower=20.0,
        )

    def _power_law(self, min_val: float, max_val: float, alpha: float) -> float:
        """Sample from power law p(x) ~ x^alpha."""
        u = self.rng.uniform()
        if abs(alpha + 1) < 1e-6:
            return np.exp(u * np.log(max_val / min_val) + np.log(min_val))
        exp = alpha + 1
        return (u * (max_val**exp - min_val**exp) + min_val**exp) ** (1 / exp)

    def _truncated_normal(
        self, mean: float, std: float, min_val: float, max_val: float
    ) -> float:
        """Sample from truncated normal."""
        while True:
            x = self.rng.normal(mean, std)
            if min_val <= x <= max_val:
                return x

    def _uniform_volume(self, min_d: float, max_d: float) -> float:
        """Sample distance uniform in comoving volume."""
        return (self.rng.uniform(min_d**3, max_d**3)) ** (1 / 3)


# =============================================================================
# NOISE GENERATION
# =============================================================================


def generate_aLIGO_noise(
    duration: float, sample_rate: int, seed: int = None
) -> np.ndarray:
    """
    Generate colored Gaussian noise matching aLIGO design sensitivity.

    Uses the analytic approximation to the aLIGO zero-detuned high power PSD.
    """
    if seed is not None:
        rng = np.random.default_rng(seed)
    else:
        rng = np.random.default_rng()

    n_samples = int(duration * sample_rate)
    freqs = np.fft.rfftfreq(n_samples, 1 / sample_rate)

    # aLIGO design sensitivity curve (analytic fit)
    # Based on LIGO-T1800044
    f = freqs.copy()
    f[0] = 1e-10  # Avoid division by zero

    # Seismic wall below 10 Hz
    S_seismic = (10 / f) ** 50

    # Thermal noise
    S_thermal = 1e-47 * (f / 100) ** (-4)

    # Shot noise
    S_shot = 1e-47 * (f / 1000) ** 2

    # Quantum noise
    S_quantum = 1e-47 * (1 + (f / 500) ** 2)

    # Combined PSD (simplified aLIGO)
    S_n = np.sqrt(S_seismic + S_thermal + S_shot + S_quantum)

    # Normalize to realistic strain level
    S_n *= 1e-23 / np.median(S_n[(f > 50) & (f < 300)])

    # Generate white noise
    white_real = rng.normal(0, 1, len(freqs))
    white_imag = rng.normal(0, 1, len(freqs))
    white_fft = white_real + 1j * white_imag

    # Color the noise
    colored_fft = white_fft * np.sqrt(S_n * sample_rate / 2)

    # IFFT
    noise = np.fft.irfft(colored_fft, n_samples)

    return noise.astype(np.float32)


def load_real_noise(
    noise_dir: Path, duration: float, sample_rate: int, rng: np.random.Generator
) -> Optional[np.ndarray]:
    """Load real noise segment from O3 data if available."""
    noise_files = list(noise_dir.glob("**/*.hdf5"))

    if not noise_files:
        return None

    noise_file = rng.choice(noise_files)

    try:
        with h5py.File(noise_file, "r") as f:
            strain = f["Strain"][:]
            target_samples = int(duration * sample_rate)

            if len(strain) > target_samples:
                start = rng.integers(0, len(strain) - target_samples)
                return strain[start : start + target_samples].astype(np.float32)
    except Exception:
        pass

    return None


# =============================================================================
# INJECTION & SNR SCALING
# =============================================================================


def inject_signal(
    waveform: np.ndarray, noise: np.ndarray, target_snr: float, sample_rate: int
) -> np.ndarray:
    """Inject waveform into noise at target SNR."""
    from scipy.signal import welch

    # Estimate noise PSD
    nperseg = min(4096, len(noise) // 4)
    freqs, psd = welch(noise, sample_rate, nperseg=nperseg)

    # Compute waveform FFT
    dt = 1.0 / sample_rate
    wf_fft = np.fft.rfft(waveform) * dt
    wf_freqs = np.fft.rfftfreq(len(waveform), dt)

    # Interpolate PSD
    psd_interp = np.interp(wf_freqs, freqs, psd)
    psd_interp = np.maximum(psd_interp, 1e-50)

    # Current SNR
    df = wf_freqs[1] - wf_freqs[0] if len(wf_freqs) > 1 else 1.0
    snr_sq = 4 * np.sum(np.abs(wf_fft) ** 2 / psd_interp) * df
    current_snr = np.sqrt(snr_sq) if snr_sq > 0 else 1e-10

    # Scale waveform
    scale = target_snr / current_snr
    scaled_waveform = waveform * scale

    return noise + scaled_waveform


# =============================================================================
# SPECTROGRAM GENERATION
# =============================================================================


def compute_spectrogram(
    strain: np.ndarray,
    sample_rate: int = 4096,
    nperseg: int = 512,
    noverlap: int = 480,
    freq_min: float = 20.0,
    freq_max: float = 500.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute normalized spectrogram."""
    # Bandpass filter first
    nyq = sample_rate / 2
    low = freq_min / nyq
    high = min(freq_max / nyq, 0.99)
    sos = signal.butter(4, [low, high], btype="band", output="sos")
    filtered = signal.sosfiltfilt(sos, strain)

    # Normalize
    filtered = filtered / (np.std(filtered) + 1e-10)

    # Compute spectrogram
    f, t, Sxx = signal.spectrogram(
        filtered,
        fs=sample_rate,
        nperseg=nperseg,
        noverlap=noverlap,
        window="hann",
        scaling="density",
    )

    # Frequency crop
    mask = (f >= freq_min) & (f <= freq_max)
    f = f[mask]
    Sxx = Sxx[mask, :]

    # Light smoothing
    Sxx = gaussian_filter(Sxx, sigma=0.5)

    # Log scale
    Sxx = np.log10(Sxx + 1e-10)

    # Normalize
    Sxx = (Sxx - Sxx.mean()) / (Sxx.std() + 1e-10)

    return f, t, Sxx.astype(np.float32)


# =============================================================================
# GENERATION WORKER
# =============================================================================


def generate_single_event(args) -> Optional[Dict]:
    """Generate a single event (worker function for multiprocessing)."""
    idx, source_type, output_dir, noise_dir, sample_rate, duration, snr_range, seed = (
        args
    )

    try:
        sampler = ParameterSampler(seed=seed + idx)
        rng = np.random.default_rng(seed + idx)

        # Sample parameters based on source type
        if source_type == "BBH":
            params = sampler.sample_bbh()
            subdir = "bbh"
        elif source_type == "BNS":
            params = sampler.sample_bns()
            subdir = "ns_present"
        elif source_type == "NSBH":
            params = sampler.sample_nsbh()
            subdir = "ns_present"
        else:
            return None

        # Generate waveform
        t, h = generate_imr_waveform(params, sample_rate, duration)

        # Get noise (prefer real, fall back to synthetic)
        noise = load_real_noise(noise_dir, duration, sample_rate, rng)
        if noise is None:
            noise = generate_aLIGO_noise(duration, sample_rate, seed + idx)

        # Target SNR
        target_snr = rng.uniform(*snr_range)

        # Inject at target SNR
        injected = inject_signal(h, noise, target_snr, sample_rate)

        # Compute spectrogram
        f, t_spec, Sxx = compute_spectrogram(injected, sample_rate)

        # Center window (±2s around merger)
        t_center = len(t_spec) // 2
        window_samples = int(4.0 / (t_spec[1] - t_spec[0]))
        half_window = window_samples // 2
        start_idx = max(0, t_center - half_window)
        end_idx = min(len(t_spec), t_center + half_window)

        t_spec = t_spec[start_idx:end_idx]
        Sxx = Sxx[:, start_idx:end_idx]

        # File names
        event_name = f"SYN_{source_type}_{idx:05d}"
        strain_file = (
            output_dir
            / "strain"
            / subdir
            / f"{event_name}_L1_{sample_rate}Hz_{int(duration)}s.hdf5"
        )
        spec_file = output_dir / "spectrograms" / subdir / f"{event_name}.npz"

        # Ensure directories exist
        strain_file.parent.mkdir(parents=True, exist_ok=True)
        spec_file.parent.mkdir(parents=True, exist_ok=True)

        # Save strain
        with h5py.File(strain_file, "w") as hf:
            hf.create_dataset("Strain", data=injected)
            hf.attrs["sample_rate"] = sample_rate
            hf.attrs["duration"] = duration
            hf.attrs["mass1"] = params.mass1
            hf.attrs["mass2"] = params.mass2
            hf.attrs["chirp_mass"] = params.chirp_mass
            hf.attrs["distance"] = params.distance
            hf.attrs["target_snr"] = target_snr
            hf.attrs["source_type"] = source_type

        # Save spectrogram
        np.savez_compressed(spec_file, spectrogram=Sxx, frequencies=f, times=t_spec)

        return {
            "event_name": event_name,
            "source_type": source_type,
            "binary_label": "BBH" if source_type == "BBH" else "NS-present",
            "mass1": params.mass1,
            "mass2": params.mass2,
            "chirp_mass": params.chirp_mass,
            "distance": params.distance,
            "target_snr": target_snr,
            "strain_file": str(strain_file),
            "spec_file": str(spec_file),
        }

    except Exception as e:
        logger.warning(f"Failed to generate event {idx}: {e}")
        return None


# =============================================================================
# MAIN PIPELINE
# =============================================================================


def main():
    parser = argparse.ArgumentParser(description="Generate massive synthetic dataset")
    parser.add_argument("--n-bbh", type=int, default=2000, help="Number of BBH events")
    parser.add_argument("--n-bns", type=int, default=1000, help="Number of BNS events")
    parser.add_argument(
        "--n-nsbh", type=int, default=1000, help="Number of NSBH events"
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="Number of parallel workers"
    )
    parser.add_argument("--snr-min", type=float, default=8.0, help="Minimum SNR")
    parser.add_argument("--snr-max", type=float, default=30.0, help="Maximum SNR")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--sample-rate", type=int, default=4096)
    parser.add_argument("--duration", type=float, default=32.0)
    args = parser.parse_args()

    output_dir = PROJECT_ROOT / "data" / "synthetic_v2"
    noise_dir = PROJECT_ROOT / "data" / "noise"

    # Create directories
    (output_dir / "strain" / "bbh").mkdir(parents=True, exist_ok=True)
    (output_dir / "strain" / "ns_present").mkdir(parents=True, exist_ok=True)
    (output_dir / "spectrograms" / "bbh").mkdir(parents=True, exist_ok=True)
    (output_dir / "spectrograms" / "ns_present").mkdir(parents=True, exist_ok=True)

    logger.info("=" * 70)
    logger.info("MASSIVE SYNTHETIC DATA GENERATION")
    logger.info("=" * 70)
    logger.info(f"BBH events: {args.n_bbh}")
    logger.info(f"BNS events: {args.n_bns}")
    logger.info(f"NSBH events: {args.n_nsbh}")
    logger.info(f"Total NS-present: {args.n_bns + args.n_nsbh}")
    logger.info(f"Total events: {args.n_bbh + args.n_bns + args.n_nsbh}")
    logger.info(f"Workers: {args.workers}")
    logger.info(f"SNR range: [{args.snr_min}, {args.snr_max}]")

    all_records = []

    # Prepare tasks
    tasks = []

    # BBH tasks
    for i in range(args.n_bbh):
        tasks.append(
            (
                i,
                "BBH",
                output_dir,
                noise_dir,
                args.sample_rate,
                args.duration,
                (args.snr_min, args.snr_max),
                args.seed,
            )
        )

    # BNS tasks
    for i in range(args.n_bns):
        tasks.append(
            (
                args.n_bbh + i,
                "BNS",
                output_dir,
                noise_dir,
                args.sample_rate,
                args.duration,
                (args.snr_min, args.snr_max),
                args.seed,
            )
        )

    # NSBH tasks
    for i in range(args.n_nsbh):
        tasks.append(
            (
                args.n_bbh + args.n_bns + i,
                "NSBH",
                output_dir,
                noise_dir,
                args.sample_rate,
                args.duration,
                (args.snr_min, args.snr_max),
                args.seed,
            )
        )

    # Run generation
    logger.info(f"\nGenerating {len(tasks)} events...")

    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(generate_single_event, task) for task in tasks]
            for future in tqdm(
                as_completed(futures), total=len(futures), desc="Generating"
            ):
                result = future.result()
                if result:
                    all_records.append(result)
    else:
        for task in tqdm(tasks, desc="Generating"):
            result = generate_single_event(task)
            if result:
                all_records.append(result)

    # Save manifest
    manifest_df = pd.DataFrame(all_records)
    manifest_path = output_dir / "synthetic_v2_manifest.parquet"
    manifest_df.to_parquet(manifest_path)

    logger.info("\n" + "=" * 70)
    logger.info("GENERATION COMPLETE")
    logger.info("=" * 70)
    logger.info(f"Total events generated: {len(all_records)}")
    logger.info(f"  BBH: {len(manifest_df[manifest_df['binary_label'] == 'BBH'])}")
    logger.info(
        f"  NS-present: {len(manifest_df[manifest_df['binary_label'] == 'NS-present'])}"
    )
    logger.info(f"\nManifest saved to: {manifest_path}")
    logger.info(f"Strain files: {output_dir / 'strain'}")
    logger.info(f"Spectrograms: {output_dir / 'spectrograms'}")


if __name__ == "__main__":
    mp.freeze_support()  # For Windows
    main()
