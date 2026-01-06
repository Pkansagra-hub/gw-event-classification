"""
Synthetic GW waveform generator without PyCBC dependency.

This module provides analytical/approximate CBC waveforms for training
data augmentation when PyCBC is not available (e.g., Windows).

The waveforms use the Post-Newtonian inspiral approximation which is
physically accurate for the inspiral phase and sufficient for ML training.

References:
- Blanchet, L. (2014). Gravitational Radiation from Post-Newtonian Sources
- Maggiore, M. (2008). Gravitational Waves, Vol 1
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import h5py
import numpy as np
import pandas as pd
import yaml
from scipy import signal

logger = logging.getLogger(__name__)

# Physical constants
G = 6.67430e-11  # m^3 kg^-1 s^-2
c = 299792458.0  # m/s
M_SUN = 1.98847e30  # kg
MPC = 3.08567758e22  # meters


@dataclass
class WaveformParams:
    """Parameters for a CBC waveform."""

    mass1: float  # Solar masses
    mass2: float  # Solar masses
    spin1z: float = 0.0  # Dimensionless spin (not used in simple model)
    spin2z: float = 0.0  # Dimensionless spin
    distance: float = 100.0  # Mpc
    inclination: float = 0.0  # Radians
    coa_phase: float = 0.0  # Radians
    f_lower: float = 20.0  # Hz

    @property
    def chirp_mass(self) -> float:
        """Chirp mass in solar masses."""
        m1, m2 = self.mass1, self.mass2
        return (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2

    @property
    def total_mass(self) -> float:
        """Total mass in solar masses."""
        return self.mass1 + self.mass2

    @property
    def eta(self) -> float:
        """Symmetric mass ratio."""
        m1, m2 = self.mass1, self.mass2
        return (m1 * m2) / (m1 + m2) ** 2

    @property
    def is_ns_present(self) -> bool:
        """Check if system contains a neutron star (m < 3 M_sun)."""
        return min(self.mass1, self.mass2) <= 3.0


def chirp_mass_to_si(mc_solar: float) -> float:
    """Convert chirp mass from solar masses to kg."""
    return mc_solar * M_SUN


def generate_inspiral_waveform(
    params: WaveformParams,
    sample_rate: int = 4096,
    duration: float = 32.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate an analytical inspiral waveform using PN approximation.

    This uses the leading-order (Newtonian) quadrupole formula with
    frequency evolution from the PN expansion. Accurate for inspiral phase.

    Args:
        params: Waveform parameters
        sample_rate: Sample rate in Hz
        duration: Duration in seconds

    Returns:
        Tuple of (time array, strain array)
    """
    dt = 1.0 / sample_rate

    # Convert masses to SI
    m1_si = params.mass1 * M_SUN
    m2_si = params.mass2 * M_SUN
    M_total = m1_si + m2_si
    mc_si = chirp_mass_to_si(params.chirp_mass)
    distance_si = params.distance * MPC

    # GW frequency at ISCO (innermost stable circular orbit)
    # f_isco ~ c^3 / (6^1.5 * pi * G * M)
    f_isco = c**3 / (6**1.5 * np.pi * G * M_total)

    # Time to coalescence from f_lower
    # tau(f) = 5/(256) * (G*Mc/c^3)^(-5/3) * (pi*f)^(-8/3)
    def time_to_merger(f):
        return (5 / 256) * (G * mc_si / c**3) ** (-5 / 3) * (np.pi * f) ** (-8 / 3)

    tau_start = time_to_merger(params.f_lower)

    # Generate time array ending at merger
    t = np.arange(-duration, 0, dt)

    # Time to coalescence for each sample
    tau = -t  # Time remaining to merger

    # Frequency evolution: f(tau) = (1/8pi) * (5/(G*Mc/c^3))^(3/8) * tau^(-3/8)
    # Only valid where tau > 0
    valid = tau > 0
    f_gw = np.zeros_like(t)
    f_gw[valid] = (
        (1 / (8 * np.pi)) * (5 / (G * mc_si / c**3)) ** (3 / 8) * tau[valid] ** (-3 / 8)
    )

    # Clip frequency to physical range
    f_gw = np.clip(f_gw, params.f_lower, f_isco)

    # Phase evolution (integrated from frequency)
    # phi(t) = phi_c - 2 * (5 * G * Mc / c^3)^(-5/8) * tau^(5/8)
    phase = np.zeros_like(t)
    phase[valid] = params.coa_phase - 2 * (5 * G * mc_si / c**3) ** (-5 / 8) * tau[
        valid
    ] ** (5 / 8)

    # Amplitude: h ~ (G*Mc/c^2) / d * (G*Mc*pi*f/c^3)^(2/3)
    # Simplified amplitude scaling
    h0 = (G * mc_si / c**2) / distance_si
    amp = np.zeros_like(t)
    amp[valid] = h0 * (G * mc_si * np.pi * f_gw[valid] / c**3) ** (2 / 3)

    # Include inclination dependence (simplified)
    iota = params.inclination
    F_plus = (1 + np.cos(iota) ** 2) / 2

    # Generate strain (plus polarization only for simplicity)
    strain = amp * F_plus * np.cos(2 * phase)

    # Apply tapering at start and end
    taper_samples = int(0.5 * sample_rate)  # 0.5s taper
    if len(strain) > 2 * taper_samples:
        window = np.ones(len(strain))
        window[:taper_samples] = np.hanning(2 * taper_samples)[:taper_samples]
        window[-taper_samples:] = np.hanning(2 * taper_samples)[taper_samples:]
        strain *= window

    # Zero out pre-inspiral (where f < f_lower)
    strain[f_gw < params.f_lower] = 0

    return t, strain


def generate_merger_ringdown(
    params: WaveformParams,
    sample_rate: int = 4096,
    duration: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate approximate merger-ringdown signal.

    Uses damped sinusoid model for ringdown with QNM frequency.

    Args:
        params: Waveform parameters
        sample_rate: Sample rate in Hz
        duration: Duration of ringdown in seconds

    Returns:
        Tuple of (time array, strain array)
    """
    dt = 1.0 / sample_rate
    t = np.arange(0, duration, dt)

    # Final BH mass (approximate - assumes ~5% energy radiated)
    M_final = 0.95 * params.total_mass * M_SUN

    # QNM frequency for Schwarzschild BH (l=2, m=2 mode)
    # f_qnm ~ 32 kHz * (M_sun / M_final)
    f_qnm = 32000 * M_SUN / M_final

    # Damping time ~ 55 * G * M_final / c^3
    tau_damp = 55 * G * M_final / c**3

    # Distance
    distance_si = params.distance * MPC

    # Amplitude (scaled to match inspiral at merger)
    mc_si = chirp_mass_to_si(params.chirp_mass)
    h0 = (G * mc_si / c**2) / distance_si

    # Ringdown waveform
    strain = (
        h0 * np.exp(-t / tau_damp) * np.cos(2 * np.pi * f_qnm * t + params.coa_phase)
    )

    return t, strain


def generate_full_waveform(
    params: WaveformParams,
    sample_rate: int = 4096,
    duration: float = 32.0,
    include_merger: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate full inspiral-merger-ringdown waveform.

    Args:
        params: Waveform parameters
        sample_rate: Sample rate in Hz
        duration: Total duration in seconds
        include_merger: Whether to include merger-ringdown

    Returns:
        Tuple of (time array, strain array centered on merger)
    """
    # Generate inspiral
    t_insp, h_insp = generate_inspiral_waveform(
        params, sample_rate, duration - 0.5 if include_merger else duration
    )

    if include_merger and params.total_mass > 5:  # Only for massive systems
        # Generate ringdown
        t_ring, h_ring = generate_merger_ringdown(params, sample_rate, 0.5)

        # Concatenate
        t = np.concatenate([t_insp, t_ring])
        h = np.concatenate([h_insp, h_ring])
    else:
        t = t_insp
        h = h_insp

    return t, h


def scale_to_snr(
    strain: np.ndarray,
    noise_psd: np.ndarray,
    target_snr: float,
    sample_rate: int,
) -> np.ndarray:
    """
    Scale waveform to achieve target SNR given noise PSD.

    Args:
        strain: Waveform strain
        noise_psd: One-sided noise PSD
        target_snr: Target optimal SNR
        sample_rate: Sample rate in Hz

    Returns:
        Scaled strain array
    """
    # Compute current SNR
    # SNR^2 = 4 * integral( |h(f)|^2 / S_n(f) df )

    dt = 1.0 / sample_rate
    df = 1.0 / (len(strain) * dt)

    # FFT of strain
    h_f = np.fft.rfft(strain) * dt
    freqs = np.fft.rfftfreq(len(strain), dt)

    # Interpolate PSD to match frequency bins
    if len(noise_psd) != len(freqs):
        # Assume noise_psd is sampled at same frequencies
        psd_interp = np.interp(
            freqs, np.linspace(0, sample_rate / 2, len(noise_psd)), noise_psd
        )
    else:
        psd_interp = noise_psd

    # Avoid division by zero
    psd_interp = np.maximum(psd_interp, 1e-50)

    # Compute SNR^2
    integrand = np.abs(h_f) ** 2 / psd_interp
    snr_sq = 4 * np.sum(integrand) * df
    current_snr = np.sqrt(snr_sq)

    if current_snr > 0:
        scale_factor = target_snr / current_snr
        return strain * scale_factor
    else:
        return strain


class SimpleSyntheticGenerator:
    """
    Generate synthetic GW events without PyCBC dependency.

    This class provides a simpler but physics-based approach to generating
    synthetic waveforms using Post-Newtonian approximations.
    """

    def __init__(
        self,
        config_path: str = "configs/injection_params.yaml",
        sample_rate: int = 4096,
        random_seed: int = 42,
    ):
        """
        Initialize the generator.

        Args:
            config_path: Path to injection parameters config
            sample_rate: Sample rate in Hz
            random_seed: Random seed for reproducibility
        """
        self.sample_rate = sample_rate
        self.rng = np.random.RandomState(random_seed)

        # Load config
        config_file = Path(config_path)
        if config_file.exists():
            with open(config_file, encoding="utf-8") as f:
                self.config = yaml.safe_load(f)
        else:
            self.config = {}
            logger.warning(f"Config not found: {config_path}, using defaults")

    def _sample_power_law(self, min_val: float, max_val: float, alpha: float) -> float:
        """Sample from power law distribution."""
        if alpha == -1:
            # Special case: log-uniform
            return np.exp(self.rng.uniform(np.log(min_val), np.log(max_val)))
        else:
            # Power law: p(x) ~ x^alpha
            u = self.rng.uniform()
            return (
                (max_val ** (alpha + 1) - min_val ** (alpha + 1)) * u
                + min_val ** (alpha + 1)
            ) ** (1 / (alpha + 1))

    def _sample_gaussian(
        self, mean: float, std: float, min_val: float, max_val: float
    ) -> float:
        """Sample from truncated Gaussian."""
        while True:
            val = self.rng.normal(mean, std)
            if min_val <= val <= max_val:
                return val

    def sample_bbh_params(self) -> WaveformParams:
        """Sample parameters for a BBH system."""
        cfg = self.config.get("bbh", {})

        # Mass 1 (heavier)
        m1_cfg = cfg.get("mass1", {"min": 5, "max": 100})
        mass1 = self._sample_power_law(
            m1_cfg.get("min", 5),
            m1_cfg.get("max", 100),
            m1_cfg.get("power_law_index", -2.3),
        )

        # Mass 2 (lighter, constrained by mass ratio)
        m2_cfg = cfg.get("mass2", {"min": 5, "max": 100})
        mr_cfg = cfg.get("mass_ratio", {"min": 0.1, "max": 1.0})
        mass2_max = min(m2_cfg.get("max", 100), mass1)
        mass2_min = max(m2_cfg.get("min", 5), mass1 * mr_cfg.get("min", 0.1))
        mass2 = self._sample_power_law(mass2_min, mass2_max, -2.3)

        # Ensure m1 >= m2
        if mass2 > mass1:
            mass1, mass2 = mass2, mass1

        # Distance (uniform in comoving volume approximation)
        dist_min, dist_max = 100, 2000  # Mpc
        distance = (self.rng.uniform(dist_min**3, dist_max**3)) ** (1 / 3)

        # Inclination (uniform in cos)
        inclination = np.arccos(self.rng.uniform(-1, 1))

        # Phase
        coa_phase = self.rng.uniform(0, 2 * np.pi)

        return WaveformParams(
            mass1=mass1,
            mass2=mass2,
            distance=distance,
            inclination=inclination,
            coa_phase=coa_phase,
            f_lower=cfg.get("f_lower", 20.0),
        )

    def sample_bns_params(self) -> WaveformParams:
        """Sample parameters for a BNS system."""
        cfg = self.config.get("bns", {})

        # NS masses (Gaussian around 1.35 M_sun)
        m1_cfg = cfg.get("mass1", {"mean": 1.35, "std": 0.15, "min": 1.0, "max": 2.5})
        mass1 = self._sample_gaussian(
            m1_cfg.get("mean", 1.35),
            m1_cfg.get("std", 0.15),
            m1_cfg.get("min", 1.0),
            m1_cfg.get("max", 2.5),
        )

        m2_cfg = cfg.get("mass2", {"mean": 1.35, "std": 0.15, "min": 1.0, "max": 2.5})
        mass2 = self._sample_gaussian(
            m2_cfg.get("mean", 1.35),
            m2_cfg.get("std", 0.15),
            m2_cfg.get("min", 1.0),
            m2_cfg.get("max", 2.5),
        )

        # Ensure m1 >= m2
        if mass2 > mass1:
            mass1, mass2 = mass2, mass1

        # BNS are closer (louder at same SNR)
        dist_min, dist_max = 10, 500  # Mpc
        distance = (self.rng.uniform(dist_min**3, dist_max**3)) ** (1 / 3)

        inclination = np.arccos(self.rng.uniform(-1, 1))
        coa_phase = self.rng.uniform(0, 2 * np.pi)

        return WaveformParams(
            mass1=mass1,
            mass2=mass2,
            distance=distance,
            inclination=inclination,
            coa_phase=coa_phase,
            f_lower=cfg.get("f_lower", 20.0),
        )

    def sample_nsbh_params(self) -> WaveformParams:
        """Sample parameters for an NSBH system."""
        cfg = self.config.get("nsbh", {})

        # BH mass
        m1_cfg = cfg.get("mass1", {"min": 5, "max": 50})
        mass1 = self._sample_power_law(
            m1_cfg.get("min", 5),
            m1_cfg.get("max", 50),
            m1_cfg.get("power_law_index", -2.3),
        )

        # NS mass
        m2_cfg = cfg.get("mass2", {"mean": 1.35, "std": 0.15, "min": 1.0, "max": 2.5})
        mass2 = self._sample_gaussian(
            m2_cfg.get("mean", 1.35),
            m2_cfg.get("std", 0.15),
            m2_cfg.get("min", 1.0),
            m2_cfg.get("max", 2.5),
        )

        # NSBH intermediate distances
        dist_min, dist_max = 50, 1000  # Mpc
        distance = (self.rng.uniform(dist_min**3, dist_max**3)) ** (1 / 3)

        inclination = np.arccos(self.rng.uniform(-1, 1))
        coa_phase = self.rng.uniform(0, 2 * np.pi)

        return WaveformParams(
            mass1=mass1,
            mass2=mass2,
            distance=distance,
            inclination=inclination,
            coa_phase=coa_phase,
            f_lower=cfg.get("f_lower", 20.0),
        )

    def generate_waveform(
        self,
        params: WaveformParams,
        duration: float = 32.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate a waveform from parameters.

        Args:
            params: Waveform parameters
            duration: Duration in seconds

        Returns:
            Tuple of (time, strain)
        """
        return generate_full_waveform(
            params, self.sample_rate, duration, include_merger=(params.total_mass > 5)
        )

    def inject_into_noise(
        self,
        waveform: np.ndarray,
        noise: np.ndarray,
        injection_time: float,
        target_snr: Optional[float] = None,
    ) -> np.ndarray:
        """
        Inject waveform into noise segment.

        Args:
            waveform: Strain waveform to inject
            noise: Noise time series
            injection_time: GPS time of injection (relative to noise start)
            target_snr: Optional target SNR for scaling

        Returns:
            Noise + signal strain
        """
        # Find injection index
        injection_idx = int(injection_time * self.sample_rate)

        # Ensure waveform fits
        end_idx = injection_idx + len(waveform)
        if end_idx > len(noise):
            # Truncate waveform
            waveform = waveform[: len(noise) - injection_idx]
            end_idx = len(noise)

        if injection_idx < 0:
            waveform = waveform[-injection_idx:]
            injection_idx = 0

        # Scale to target SNR if specified
        if target_snr is not None:
            # Estimate noise PSD from the segment
            nperseg = min(4096, len(noise) // 4)
            freqs, psd = signal.welch(noise, self.sample_rate, nperseg=nperseg)
            waveform = scale_to_snr(waveform, psd, target_snr, self.sample_rate)

        # Inject
        result = noise.copy()
        result[injection_idx:end_idx] += waveform[: end_idx - injection_idx]

        return result


def generate_synthetic_dataset(
    output_dir: str,
    noise_manifest_path: str,
    n_bbh: int = 75,
    n_bns: int = 35,
    n_nsbh: int = 35,
    target_snr_range: Tuple[float, float] = (8.0, 30.0),
    sample_rate: int = 4096,
    duration: float = 32.0,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a full synthetic dataset.

    Args:
        output_dir: Directory to save synthetic files
        noise_manifest_path: Path to noise manifest
        n_bbh: Number of BBH events to generate
        n_bns: Number of BNS events to generate
        n_nsbh: Number of NSBH events to generate
        target_snr_range: Range of target SNRs
        sample_rate: Sample rate in Hz
        duration: Duration of each event in seconds
        random_seed: Random seed

    Returns:
        DataFrame with synthetic event manifest
    """
    from tqdm import tqdm

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Create subdirectories
    (output_path / "bbh").mkdir(exist_ok=True)
    (output_path / "ns_present").mkdir(exist_ok=True)

    # Load noise manifest
    noise_df = pd.read_parquet(noise_manifest_path)
    noise_files = noise_df["file"].tolist()

    # Initialize generator
    generator = SimpleSyntheticGenerator(
        sample_rate=sample_rate,
        random_seed=random_seed,
    )

    rng = np.random.RandomState(random_seed)

    records = []

    # Generate BBH events
    print(f"Generating {n_bbh} BBH events...")
    for i in tqdm(range(n_bbh), desc="BBH"):
        params = generator.sample_bbh_params()
        t, h = generator.generate_waveform(params, duration)

        # Pick random noise file
        noise_file = rng.choice(noise_files)

        # Load noise segment
        with h5py.File(noise_file, "r") as hf:
            noise_data = hf["Strain"][:]

        # Random injection time within noise (center of segment)
        max_offset = len(noise_data) / sample_rate - duration
        offset = rng.uniform(0, max_offset)

        # Random SNR
        target_snr = rng.uniform(*target_snr_range)

        # Inject
        injected = generator.inject_into_noise(h, noise_data, offset, target_snr)

        # Extract the injection window
        start_idx = int(offset * sample_rate)
        end_idx = start_idx + int(duration * sample_rate)
        segment = injected[start_idx:end_idx]

        # Save
        event_name = f"SYN_BBH_{i:04d}"
        out_file = (
            output_path
            / "bbh"
            / f"{event_name}_L1_{sample_rate}Hz_{int(duration)}s.hdf5"
        )

        with h5py.File(out_file, "w") as hf:
            hf.create_dataset("Strain", data=segment.astype(np.float32))
            hf.attrs["sample_rate"] = sample_rate
            hf.attrs["duration"] = duration
            hf.attrs["mass1"] = params.mass1
            hf.attrs["mass2"] = params.mass2
            hf.attrs["chirp_mass"] = params.chirp_mass
            hf.attrs["distance"] = params.distance
            hf.attrs["target_snr"] = target_snr
            hf.attrs["source_type"] = "BBH"

        records.append(
            {
                "event_name": event_name,
                "gps_time": 0.0,  # Synthetic
                "run": "synthetic",
                "catalog": "synthetic",
                "class_label": "BBH",
                "label_binary": "BBH",
                "split": "train",
                "mass_1_source": params.mass1,
                "mass_2_source": params.mass2,
                "chirp_mass_source": params.chirp_mass,
                "distance": params.distance,
                "target_snr": target_snr,
                "file": str(out_file),
            }
        )

    # Generate BNS events
    print(f"Generating {n_bns} BNS events...")
    for i in tqdm(range(n_bns), desc="BNS"):
        params = generator.sample_bns_params()
        t, h = generator.generate_waveform(params, duration)

        noise_file = rng.choice(noise_files)
        with h5py.File(noise_file, "r") as hf:
            noise_data = hf["Strain"][:]

        max_offset = len(noise_data) / sample_rate - duration
        offset = rng.uniform(0, max_offset)
        target_snr = rng.uniform(*target_snr_range)

        injected = generator.inject_into_noise(h, noise_data, offset, target_snr)
        start_idx = int(offset * sample_rate)
        end_idx = start_idx + int(duration * sample_rate)
        segment = injected[start_idx:end_idx]

        event_name = f"SYN_BNS_{i:04d}"
        out_file = (
            output_path
            / "ns_present"
            / f"{event_name}_L1_{sample_rate}Hz_{int(duration)}s.hdf5"
        )

        with h5py.File(out_file, "w") as hf:
            hf.create_dataset("Strain", data=segment.astype(np.float32))
            hf.attrs["sample_rate"] = sample_rate
            hf.attrs["duration"] = duration
            hf.attrs["mass1"] = params.mass1
            hf.attrs["mass2"] = params.mass2
            hf.attrs["chirp_mass"] = params.chirp_mass
            hf.attrs["distance"] = params.distance
            hf.attrs["target_snr"] = target_snr
            hf.attrs["source_type"] = "BNS"

        records.append(
            {
                "event_name": event_name,
                "gps_time": 0.0,
                "run": "synthetic",
                "catalog": "synthetic",
                "class_label": "BNS",
                "label_binary": "NS-present",
                "split": "train",
                "mass_1_source": params.mass1,
                "mass_2_source": params.mass2,
                "chirp_mass_source": params.chirp_mass,
                "distance": params.distance,
                "target_snr": target_snr,
                "file": str(out_file),
            }
        )

    # Generate NSBH events
    print(f"Generating {n_nsbh} NSBH events...")
    for i in tqdm(range(n_nsbh), desc="NSBH"):
        params = generator.sample_nsbh_params()
        t, h = generator.generate_waveform(params, duration)

        noise_file = rng.choice(noise_files)
        with h5py.File(noise_file, "r") as hf:
            noise_data = hf["Strain"][:]

        max_offset = len(noise_data) / sample_rate - duration
        offset = rng.uniform(0, max_offset)
        target_snr = rng.uniform(*target_snr_range)

        injected = generator.inject_into_noise(h, noise_data, offset, target_snr)
        start_idx = int(offset * sample_rate)
        end_idx = start_idx + int(duration * sample_rate)
        segment = injected[start_idx:end_idx]

        event_name = f"SYN_NSBH_{i:04d}"
        out_file = (
            output_path
            / "ns_present"
            / f"{event_name}_L1_{sample_rate}Hz_{int(duration)}s.hdf5"
        )

        with h5py.File(out_file, "w") as hf:
            hf.create_dataset("Strain", data=segment.astype(np.float32))
            hf.attrs["sample_rate"] = sample_rate
            hf.attrs["duration"] = duration
            hf.attrs["mass1"] = params.mass1
            hf.attrs["mass2"] = params.mass2
            hf.attrs["chirp_mass"] = params.chirp_mass
            hf.attrs["distance"] = params.distance
            hf.attrs["target_snr"] = target_snr
            hf.attrs["source_type"] = "NSBH"

        records.append(
            {
                "event_name": event_name,
                "gps_time": 0.0,
                "run": "synthetic",
                "catalog": "synthetic",
                "class_label": "NSBH",
                "label_binary": "NS-present",
                "split": "train",
                "mass_1_source": params.mass1,
                "mass_2_source": params.mass2,
                "chirp_mass_source": params.chirp_mass,
                "distance": params.distance,
                "target_snr": target_snr,
                "file": str(out_file),
            }
        )

    # Create manifest
    manifest_df = pd.DataFrame(records)

    return manifest_df


if __name__ == "__main__":
    # Test generation
    print("Testing synthetic waveform generation...")

    # Generate a BBH waveform
    params = WaveformParams(
        mass1=30.0,
        mass2=25.0,
        distance=400.0,
        inclination=0.3,
        coa_phase=0.0,
    )

    t, h = generate_full_waveform(params)
    print(f"BBH waveform: {len(h)} samples, max amp: {np.max(np.abs(h)):.2e}")

    # Generate a BNS waveform
    params_bns = WaveformParams(
        mass1=1.4,
        mass2=1.35,
        distance=50.0,
        inclination=0.5,
        coa_phase=0.0,
    )

    t_bns, h_bns = generate_full_waveform(params_bns)
    print(f"BNS waveform: {len(h_bns)} samples, max amp: {np.max(np.abs(h_bns)):.2e}")

    print("\nSynthetic generator ready!")
