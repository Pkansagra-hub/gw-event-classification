# Data Acquisition Plan

This document details the complete end-to-end data acquisition strategy for the GW Event Classification project.

## Status: ✅ COMPLETE

**Last updated:** Data acquisition completed successfully.

## Overview

| Data Type | Source | Format | Location | Status |
|-----------|--------|--------|----------|--------|
| Real Event Strain | GWOSC API / gwpy | HDF5 | `data/raw/<run>/` | ✅ 196 files |
| Noise Segments | gwpy | HDF5 | `data/noise/<run>/` | ✅ 50 files |
| Synthetic Injections | PyCBC (generated) | HDF5 | `data/synthetic/` | 🔜 Phase 2 |

---

## Acquired Data Summary

### Real Events

| Run | Events | Split | Files Downloaded |
|-----|--------|-------|------------------|
| O1 | 3 | train | 3 |
| O2 | 8 | train | 8 |
| O3a | 42 | train | 41 |
| O3b | 29 | train | 27 |
| O4a | 119 | test | 117 |
| **Total** | **201** | - | **196** |

*Note: 5 events failed due to L1 data unavailability.*

### Label Distribution

| Label | Count | Notes |
|-------|-------|-------|
| BBH | 159 | Binary black hole |
| NS-present | 9 | Contains neutron star |
| unknown | 33 | O4a events without full PE |

### Noise Segments

- **50 segments** × 4096 s = **~57 hours** of clean noise
- Run: O3b, Detector: L1
- Total size: **~6.0 GB**

---

## Phase 1: Real Event Strain Tiles

### What We Download

- **Training runs**: O1, O2, O3a, O3b (~200 confident events)
- **Test run**: O4a (~80-100 confident events)
- **Per event**: 32-second event-centered strain tile at 4096 Hz
- **Detector**: L1 (primary); H1 optional if multi-detector enabled

### File Naming Convention

```
data/raw/<run>/<event_name>_<detector>_<sample_rate>Hz_<duration>s.hdf5
```

Example: `data/raw/O3b/GW191109_010717_L1_4096Hz_32s.hdf5`

### Expected Counts (approximate)

| Run | Events | Size per file | Total |
|-----|--------|---------------|-------|
| O1 | 3 | ~0.5 MB | ~1.5 MB |
| O2 | 8 | ~0.5 MB | ~4 MB |
| O3a | 44 | ~0.5 MB | ~22 MB |
| O3b | 35 | ~0.5 MB | ~18 MB |
| O4a | 80+ | ~0.5 MB | ~40 MB |
| **Total** | **~170** | - | **~85 MB** |

### Download Strategy

1. Query GWOSC API v2 for GWTC-*-confident catalogs
2. Filter events by run and min_snr >= 8.0
3. Try GWOSC strain-tile endpoint first (pre-packaged HDF5)
4. Fallback to gwpy `TimeSeries.fetch_open_data` if tiles unavailable
5. Atomic writes (.part → rename) with SHA256 verification

---

## Phase 2: Noise Segments (for Synthetic Injections)

### What We Download

- **Run**: O3b (last training run, best sensitivity)
- **Count**: 200 segments total (~100 per detector if multi-detector)
- **Duration**: 4096 seconds each at 4096 Hz
- **Detector**: L1 (primary)

### File Naming Convention

```
data/noise/<run>/<detector>_noise_<gps_start>_<duration>s_<sample_rate>Hz.hdf5
```

Example: `data/noise/O3b/L1_noise_1261872018_4096s_4096Hz.hdf5`

### Expected Size

| Component | Count | Size per file | Total |
|-----------|-------|---------------|-------|
| Noise segments | 200 | ~32 MB each | **~6.4 GB** |

### Download Strategy

1. Query GWOSC API for `L1_DATA` timeline segments from O3b
2. Randomly sample start times that fit 4096s segments (seed=42 for reproducibility)
3. Fetch using gwpy `TimeSeries.fetch_open_data`
4. Write to HDF5 with atomic rename

---

## Phase 3: Synthetic Injections (Generated, Not Downloaded)

### What We Generate

- **Source**: PyCBC waveform injection into noise segments
- **Classes**: BBH and NS-present (BNS/NSBH)
- **Count**: ~500-1000 synthetic events per class

### File Location

```
data/synthetic/bbh/<injection_id>.hdf5
data/synthetic/ns_present/<injection_id>.hdf5
```

### Generation Strategy (done later by `src/data/injection.py`)

1. Load noise segment
2. Generate waveform using PyCBC with sampled parameters
3. Inject at random time within segment
4. Apply same preprocessing as real events
5. Save to HDF5 with injection parameters as metadata

---

## Execution Plan

### Step 1: Dry Run (Preview)

```bash
cd gw-event-classification
python scripts/fetch_all_data.py --dry-run --max-events 5
```

Expected output: List of planned downloads without network activity.

### Step 2: Small Validation Download

```bash
python scripts/fetch_all_data.py --max-events 5 --noise-count 3
```

Verify:

- Manifest created at `manifests/event_manifest.parquet`
- HDF5 files in `data/raw/<run>/`
- Noise files in `data/noise/O3b/`
- Log at `outputs/logs/download_log.jsonl`

### Step 3: Full Event Download (Training + Test)

```bash
python scripts/fetch_all_data.py --events-only
```

Expected time: ~30-60 minutes (depends on network/rate limits)

### Step 4: Full Noise Download

```bash
python scripts/fetch_all_data.py --noise-only --noise-count 200 --noise-duration 4096
```

Expected time: ~2-4 hours for 200 × 4096s segments (~6 GB)

### Step 5: Verify & Generate Manifests

```bash
# Check manifests
python -c "import pandas as pd; print(pd.read_parquet('manifests/event_manifest.parquet').info())"
python -c "import pandas as pd; print(pd.read_parquet('manifests/noise_manifest.parquet').info())"
```

---

## Output Artifacts

After successful completion:

```
manifests/
├── event_manifest.parquet    # All real events with labels
└── noise_manifest.parquet    # All noise segment metadata

data/
├── raw/
│   ├── O1/                   # ~3 files
│   ├── O2/                   # ~8 files
│   ├── O3a/                  # ~44 files (note: O3a and O3b combined in some GWOSC responses)
│   ├── O3b/                  # ~35 files
│   └── O4a/                  # ~80+ files
└── noise/
    └── O3b/                  # ~200 files

outputs/logs/
└── download_log.jsonl        # Append-only download log
```

---

## Resumability

The script is **safe to re-run**:

- Existing HDF5 files are skipped (no re-download)
- Download log is append-only JSONL
- Manifests are de-duplicated on re-write
- Failed downloads can be retried by re-running

---

## Dependencies

Required for download:

```bash
pip install gwpy pandas pyarrow tqdm requests
```

Optional (for synthetic generation later):

```bash
pip install pycbc
```

---

## Common Issues & Solutions

| Issue | Cause | Solution |
|-------|-------|----------|
| Rate limit (HTTP 429) | Too many API requests | Script has built-in backoff; wait and retry |
| gwpy timeout | Large segment fetch | Reduce `--noise-duration` or increase timeout |
| Missing events | Not in confident catalog | Expected; only confident events are used |
| Network error | Transient | Re-run script; it will resume from where it left off |

---

## Quick Start Commands

```bash
# 1. Install dependencies
pip install gwpy pandas pyarrow tqdm requests

# 2. Dry run to see what will be downloaded
python scripts/fetch_all_data.py --dry-run

# 3. Download everything
python scripts/fetch_all_data.py

# 4. Or download in stages:
python scripts/fetch_all_data.py --events-only          # Real events first
python scripts/fetch_all_data.py --noise-only           # Then noise segments
```
