#!/usr/bin/env python3
"""Check all data in the project."""

from pathlib import Path

import numpy as np
import pandas as pd

print("=" * 60)
print("COMPLETE DATA ANALYSIS")
print("=" * 60)

# === RAW DATA ===
print("\n" + "=" * 60)
print("RAW STRAIN DATA")
print("=" * 60)
raw_path = Path("data/raw")
for run in ["O1", "O2", "O3", "O3a", "O3b", "O4a"]:
    rp = raw_path / run
    if rp.exists():
        files = list(rp.glob("*"))
        size = sum(f.stat().st_size for f in files if f.is_file()) / 1e9
        print(f"{run}: {len(files)} files, {size:.2f} GB")

# === SYNTHETIC DATA ===
print("\n" + "=" * 60)
print("SYNTHETIC DATA (data/synthetic/)")
print("=" * 60)
syn_path = Path("data/synthetic")

for cls in ["bbh", "ns_present"]:
    cp = syn_path / cls
    if cp.exists():
        files = list(cp.glob("*"))
        print(f"\n{cls.upper()}: {len(files)} files")
        if files:
            print(f"  Sample files: {[f.name for f in files[:3]]}")
            if files[0].suffix == ".npz":
                data = np.load(files[0])
                print(f"  NPZ keys: {list(data.keys())}")
                for k in data.keys():
                    print(f"    {k}: shape={data[k].shape}, dtype={data[k].dtype}")

# === SPECTROGRAMS ===
print("\n" + "=" * 60)
print("SPECTROGRAMS (data/spectrograms/matrices/)")
print("=" * 60)
spec_path = Path("data/spectrograms/matrices")

for sub in ["real", "synthetic", "noise"]:
    sp = spec_path / sub
    if sp.exists():
        files = list(sp.glob("*.npz"))
        print(f"\n{sub}: {len(files)} spectrograms")
        if files:
            data = np.load(files[0])
            print(f"  Shape: {data['spectrogram'].shape}")

# === NOISE DATA ===
print("\n" + "=" * 60)
print("NOISE DATA (data/noise/)")
print("=" * 60)
noise_path = Path("data/noise")
for run_dir in noise_path.iterdir():
    if run_dir.is_dir():
        files = list(run_dir.glob("*"))
        size = sum(f.stat().st_size for f in files if f.is_file()) / 1e9
        print(f"{run_dir.name}: {len(files)} files, {size:.2f} GB")

# === FEATURES ===
print("\n" + "=" * 60)
print("FEATURES (data/features/)")
print("=" * 60)
df = pd.read_parquet("data/features/features.parquet")
print(f"Total samples: {len(df)}")
print("\nBy run:")
print(df["run"].value_counts().to_string())
print("\nBy binary_label:")
print(df["binary_label"].value_counts().to_string())

# === SYNTHETIC BREAKDOWN ===
print("\n" + "=" * 60)
print("SYNTHETIC DATA IN FEATURES")
print("=" * 60)
syn_df = df[df["run"] == "synthetic"]
print(f"Total synthetic samples: {len(syn_df)}")
print("\nSynthetic by class:")
print(syn_df["binary_label"].value_counts().to_string())

# === WHAT'S MISSING ===
print("\n" + "=" * 60)
print("WHAT WE HAVE vs WHAT WE NEED FOR CNN")
print("=" * 60)

# Count spectrograms with labels
spec_real = Path("data/spectrograms/matrices/real")
spec_syn = Path("data/spectrograms/matrices/synthetic")

real_specs = {f.stem for f in spec_real.glob("*.npz")}
syn_specs = {f.stem for f in spec_syn.glob("*.npz")}

# Match with features
df_bbh = df[df["binary_label"] == "BBH"]
df_ns = df[df["binary_label"] == "NS-present"]

bbh_with_spec = len([n for n in df_bbh["name"] if n in real_specs or n in syn_specs])
ns_with_spec = len([n for n in df_ns["name"] if n in real_specs or n in syn_specs])

print(f"\nBBH with spectrograms: {bbh_with_spec}")
print(f"NS-present with spectrograms: {ns_with_spec}")
print("\nFor CNN training we need:")
print("  - Minimum: 500+ samples per class")
print("  - Ideal: 2000+ samples per class")
print("\nGAP:")
print(f"  BBH: need {max(0, 500 - bbh_with_spec)} more (minimum)")
print(f"  NS-present: need {max(0, 500 - ns_with_spec)} more (minimum)")
print(f"  NS-present: need {max(0, 500 - ns_with_spec)} more (minimum)")
