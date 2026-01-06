# Gravitational Wave Data Exploration

This directory contains publication-quality visualizations and analyses of the gravitational wave event classification dataset.

## 📁 Directory Structure

```
exploration/
├── README.md                  # This file
├── waveforms/                 # Time-domain strain visualizations
├── spectrograms/              # Time-frequency representations
├── distributions/             # Parameter distribution plots
└── overview/                  # Dataset statistics and summaries
```

## 🔬 Visualization Categories

### 1. Waveforms (`waveforms/`)

Time-domain representations of gravitational wave strain data.

| File | Description |
|------|-------------|
| `01_real_bbh_sample.png` | Real BBH event waveform with raw and filtered views |
| `02_real_ns_sample.png` | Real NS-present event waveform |
| `03_synth_bbh_sample.png` | Synthetic BBH waveform with mass annotations |
| `04_synth_bns_sample.png` | Synthetic BNS (Binary Neutron Star) waveform |
| `05_synth_nsbh_sample.png` | Synthetic NSBH (NS-Black Hole) waveform |
| `06_noise_sample.png` | Pure detector noise segment |
| `07_class_comparison_grid.png` | **6-panel comparison of all event classes** |
| `08_bbh_mass_evolution.png` | BBH waveform evolution with chirp mass |
| `09_ns_present_comparison.png` | Comparison of BNS vs NSBH signals |

**Key observations:**
- Higher mass systems merge faster (shorter inspiral)
- NS-present events show longer inspirals due to lower masses
- Whitening + bandpass filtering reveals the characteristic "chirp" signature

---

### 2. Spectrograms (`spectrograms/`)

Time-frequency representations showing the chirp evolution.

| File | Description |
|------|-------------|
| `01_real_bbh_spectrogram.png` | Real BBH: waveform + STFT + Q-transform |
| `02_synth_bbh_spectrogram.png` | Synthetic BBH spectrogram comparison |
| `03_synth_bns_spectrogram.png` | BNS spectrogram (longer inspiral visible) |
| `04_synth_nsbh_spectrogram.png` | NSBH spectrogram |
| `05_noise_spectrogram.png` | Noise spectrogram (no signal) |
| `06_spectrogram_class_grid.png` | **6-panel spectrogram comparison** |
| `07_chirp_evolution.png` | Frequency chirp evolution by mass |
| `08_multiresolution_bbh.png` | Multi-resolution STFT analysis (BBH) |
| `09_multiresolution_bns.png` | Multi-resolution STFT analysis (BNS) |

**Key observations:**
- GW signals show characteristic upward-sweeping "chirp" in frequency
- BBH mergers reach higher frequencies (smaller final object)
- BNS systems have lower maximum frequency (NS radius cutoff)
- Q-transform provides better time-frequency localization

---

### 3. Parameter Distributions (`distributions/`)

Statistical distributions of astrophysical parameters.

| File | Description |
|------|-------------|
| `01_class_distribution.png` | Class balance before/after synthetic augmentation |
| `02_mass_distributions.png` | Component mass (m₁, m₂), chirp mass distributions |
| `03_snr_distribution.png` | Signal-to-noise ratio distribution |
| `04_run_distribution.png` | Events per LIGO/Virgo observing run |
| `05_train_test_split.png` | Train/test split visualization |
| `06_parameter_correlations.png` | Chirp mass vs primary mass correlations |
| `07_comprehensive_summary.png` | **Full dashboard with all key metrics** |

**Key findings:**
- Original class ratio: **10.7:1** (BBH:NS-present) — severely imbalanced
- After synthetic augmentation: **1.95:1** — well-balanced
- Mass ranges: m₁ ≈ 1.0-50 M☉, m₂ ≈ 1.0-40 M☉
- Synthetic SNR uniformly distributed 8-30

---

### 4. Dataset Overview (`overview/`)

Summary statistics and data quality reports.

| File | Description |
|------|-------------|
| `01_statistics_table.png/csv` | Comprehensive statistics table |
| `02_storage_analysis.png` | Storage distribution by category |
| `03_data_quality.png` | Data quality metrics and integrity checks |
| `04_event_timeline.png` | Detection timeline across observing runs |

---

## 📊 Key Dataset Statistics

| Metric | Value |
|--------|-------|
| **Total Events** | 346 (201 real + 145 synthetic) |
| **Training Events** | 227 |
| **Test Events** | 119 |
| **Noise Segments** | 50 (~57 hours) |
| **Class Ratio (Training)** | 1.95:1 (150 BBH : 77 NS-present) |
| **Sample Rate** | 4096 Hz |
| **Segment Duration** | 32 seconds |
| **Total Storage** | ~6.3 GB |

---

## 🎯 Recommended Figures for Presentations

### For Trifold/Poster:
1. **`distributions/07_comprehensive_summary.png`** — Dataset overview dashboard
2. **`waveforms/07_class_comparison_grid.png`** — Visual class differences
3. **`spectrograms/06_spectrogram_class_grid.png`** — Time-frequency representations
4. **`distributions/01_class_distribution.png`** — Class balance improvement

### For Technical Paper:
1. Mass parameter space plots (`distributions/02_mass_distributions.png`)
2. Chirp evolution (`spectrograms/07_chirp_evolution.png`)
3. Multi-resolution analysis (`spectrograms/08_multiresolution_bbh.png`)

---

## 🔄 Regenerating Visualizations

To regenerate all visualizations:

```bash
python scripts/run_exploration.py --all
```

Or generate specific categories:

```bash
python scripts/run_exploration.py --waveforms
python scripts/run_exploration.py --spectrograms
python scripts/run_exploration.py --distributions
python scripts/run_exploration.py --overview
```

---

## 📝 Technical Notes

### Signal Processing
- **Bandpass Filter**: 30-400 Hz (Butterworth, 4th order)
- **Whitening**: PSD-based frequency domain whitening
- **Spectrogram**: STFT with 256-sample windows (default)
- **Q-transform**: Constant-Q approximation with Q ∈ [4, 64]

### Color Schemes
- **BBH**: Blue (#1f77b4)
- **NS-present**: Green (#2ca02c)
- **BNS (synthetic)**: Orange (#ff7f0e)
- **NSBH (synthetic)**: Red (#d62728)
- **Noise**: Gray (#7f7f7f)

### File Formats
- **PNG**: 300 DPI (high resolution for print)
- **JPG**: 200 DPI (smaller file size for web)

---

## 📚 References

- [LIGO Open Science Center (GWOSC)](https://gwosc.org/)
- [Gravitational Wave Catalog (GWTC)](https://gwosc.org/eventapi/)
- [Understanding Q-transforms](https://arxiv.org/abs/gr-qc/0407007)
