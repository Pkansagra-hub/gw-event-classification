#!/usr/bin/env python
"""Test file path resolution."""
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent

# Check event files
event_df = pd.read_parquet(PROJECT_ROOT / "manifests/event_manifest.parquet")
existing = 0
missing = 0
first_existing = None
first_existing_row = None
for idx, row in event_df.iterrows():
    path = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / row["run"]
        / f"{row['event_name']}_L1_4096Hz_32s.hdf5"
    )
    if path.exists():
        existing += 1
        if first_existing is None:
            first_existing = path
            first_existing_row = row
    else:
        missing += 1

print(f"Event files - Existing: {existing}, Missing: {missing}")
if first_existing:
    print(f"First existing: {first_existing.name}")
    print(f'  Class: {first_existing_row["class_label"]}')

# Check synthetic
synth_df = pd.read_parquet(PROJECT_ROOT / "manifests/synthetic_manifest.parquet")
row = synth_df.iloc[0]
file_path = Path(row["file"])
if not file_path.is_absolute():
    synth_path = PROJECT_ROOT / file_path
else:
    synth_path = file_path
print(f"\nSynthetic - Exists: {synth_path.exists()}")

# Check noise
noise_df = pd.read_parquet(PROJECT_ROOT / "manifests/noise_manifest.parquet")
row = noise_df.iloc[0]
noise_path = Path(row["file"])
print(f"Noise - Exists: {noise_path.exists()}")
print(f"Noise - Exists: {noise_path.exists()}")
print(f"Noise - Exists: {noise_path.exists()}")
