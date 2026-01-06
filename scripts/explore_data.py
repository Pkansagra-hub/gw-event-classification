#!/usr/bin/env python
"""Comprehensive data exploration and readiness assessment."""

from pathlib import Path

import h5py
import pandas as pd


def main():
    print("=" * 70)
    print("              DATA EXPLORATION & READINESS ASSESSMENT")
    print("=" * 70)

    # ============================================================
    # 1. EVENT DATA ANALYSIS
    # ============================================================
    print("\n" + "=" * 70)
    print("1. EVENT DATA DISTRIBUTION")
    print("=" * 70)

    event_df = pd.read_parquet("manifests/event_manifest.parquet")
    print(f"\nTotal events in manifest: {len(event_df)}")

    # Split distribution
    print("\n--- Train/Test Split ---")
    train_df = event_df[event_df["split"] == "train"]
    test_df = event_df[event_df["split"] == "test"]
    print(f"Training: {len(train_df)} events")
    print(f"Test:     {len(test_df)} events")
    ratio_train = len(train_df) / (len(train_df) + len(test_df)) * 100
    ratio_test = len(test_df) / (len(train_df) + len(test_df)) * 100
    print(f"Ratio:    {ratio_train:.1f}% / {ratio_test:.1f}%")

    # Label distribution
    print("\n--- Label Distribution ---")
    print("Overall:")
    print(event_df["label_binary"].value_counts().to_string())

    print("\nTraining set:")
    print(train_df["label_binary"].value_counts().to_string())

    print("\nTest set:")
    print(test_df["label_binary"].value_counts().to_string())

    # Critical metric: NS-present vs BBH ratio
    train_ns = len(train_df[train_df["label_binary"] == "NS-present"])
    train_bbh = len(train_df[train_df["label_binary"] == "BBH"])
    print("\n⚠️  CLASS IMBALANCE (Training):")
    print(
        f"   BBH:        {train_bbh} ({train_bbh / (train_bbh + train_ns) * 100:.1f}%)"
    )
    print(f"   NS-present: {train_ns} ({train_ns / (train_bbh + train_ns) * 100:.1f}%)")
    print(f"   Imbalance ratio: {train_bbh / max(train_ns, 1):.1f}:1")

    # ============================================================
    # 2. NS-PRESENT EVENTS
    # ============================================================
    print("\n" + "=" * 70)
    print("2. NS-PRESENT EVENTS (MINORITY CLASS)")
    print("=" * 70)

    ns_events = event_df[event_df["label_binary"] == "NS-present"]
    print(f"\nTotal NS-present events: {len(ns_events)}")
    print("\nDetails:")
    for _, row in ns_events.iterrows():
        m2 = row.get("mass_2_source", "N/A")
        name = row["event_name"]
        run = row["run"]
        split = row["split"]
        print(f"  {name:25} | run={run:4} | split={split:5} | m2={m2}")

    # ============================================================
    # 3. PARAMETER DISTRIBUTION
    # ============================================================
    print("\n" + "=" * 70)
    print("3. PHYSICAL PARAMETER DISTRIBUTION")
    print("=" * 70)

    train_with_mass = train_df[train_df["mass_2_source"].notna()]
    print(
        f"\nTraining events with mass parameters: {len(train_with_mass)}/{len(train_df)}"
    )

    if len(train_with_mass) > 0:
        m2_values = train_with_mass["mass_2_source"].astype(float)
        print("\nmass_2_source distribution (training):")
        print(f"  Min:    {m2_values.min():.2f} M_sun")
        print(f"  Max:    {m2_values.max():.2f} M_sun")
        print(f"  Mean:   {m2_values.mean():.2f} M_sun")
        print(f"  Median: {m2_values.median():.2f} M_sun")
        print(f"  Below 3.0 M_sun (NS candidate): {len(m2_values[m2_values <= 3.0])}")
        print(f"  Above 3.0 M_sun (BH):           {len(m2_values[m2_values > 3.0])}")

    # ============================================================
    # 4. NOISE DATA ANALYSIS
    # ============================================================
    print("\n" + "=" * 70)
    print("4. NOISE DATA ANALYSIS")
    print("=" * 70)

    noise_df = pd.read_parquet("manifests/noise_manifest.parquet")
    print(f"\nTotal noise segments: {len(noise_df)}")
    total_duration_hrs = noise_df["duration"].sum() / 3600
    print(f"Total duration: {total_duration_hrs:.1f} hours")
    print(f"Average segment: {noise_df['duration'].mean():.0f} seconds")

    # ============================================================
    # 5. FILE INTEGRITY CHECK
    # ============================================================
    print("\n" + "=" * 70)
    print("5. FILE INTEGRITY CHECK")
    print("=" * 70)

    # Check event files
    raw_dir = Path("data/raw")
    event_files = list(raw_dir.rglob("*.hdf5"))
    print(f"\nEvent HDF5 files found: {len(event_files)}")

    # Sample check a few files
    print("\nSampling file integrity...")
    sample_files = event_files[:5] if len(event_files) >= 5 else event_files
    for f in sample_files:
        try:
            with h5py.File(f, "r") as hf:
                keys = list(hf.keys())
                # Get strain data shape
                if "strain" in hf:
                    strain = hf["strain"]
                    if "Strain" in strain:
                        shape = strain["Strain"].shape
                        print(f"  ✓ {f.name}: keys={keys[:3]}... shape={shape}")
                else:
                    print(f"  ✓ {f.name}: keys={keys[:5]}...")
        except Exception as e:
            print(f"  ✗ {f.name}: ERROR - {e}")

    # Check noise files
    noise_dir = Path("data/noise")
    noise_files = list(noise_dir.rglob("*.hdf5"))
    print(f"\nNoise HDF5 files found: {len(noise_files)}")

    sample_noise = noise_files[:2] if len(noise_files) >= 2 else noise_files
    for f in sample_noise:
        try:
            with h5py.File(f, "r") as hf:
                keys = list(hf.keys())
                print(f"  ✓ {f.name}: keys={keys[:5]}...")
        except Exception as e:
            print(f"  ✗ {f.name}: ERROR - {e}")

    # ============================================================
    # 6. SYNTHETIC DATA NEEDS ASSESSMENT
    # ============================================================
    print("\n" + "=" * 70)
    print("6. SYNTHETIC DATA NEEDS ASSESSMENT")
    print("=" * 70)

    print("\n--- Current Status ---")
    print(f"Real NS-present events (train): {train_ns}")
    print(f"Real BBH events (train):        {train_bbh}")
    print(
        f"Class imbalance:                {train_bbh}:{train_ns} = {train_bbh/max(train_ns,1):.0f}:1"
    )

    print("\n--- Recommendations ---")

    # Target: At least 1:3 ratio for minority class
    target_ratio = 3
    target_ns = train_bbh // target_ratio
    synthetic_ns_needed = max(0, target_ns - train_ns)

    print(f"Target imbalance ratio:         {target_ratio}:1 (BBH:NS)")
    print(f"Target NS-present count:        {target_ns}")
    print(f"Synthetic NS-present needed:    {synthetic_ns_needed}")

    # Also augment BBH for consistency
    synthetic_bbh_recommended = train_bbh  # Double BBH

    print("\nRecommended synthetic data generation:")
    print(f"  NS-present (BNS/NSBH): {synthetic_ns_needed} (minimum to balance)")
    print(f"  NS-present (better):   {train_bbh} (to match BBH count)")
    print(f"  BBH:                   {synthetic_bbh_recommended} (double training set)")

    # Noise capacity
    noise_duration_s = noise_df["duration"].sum()
    injection_duration = 32  # seconds per injection
    max_injections = int(noise_duration_s / injection_duration)
    print("\nNoise capacity for injections:")
    print(
        f"  Total noise duration:  {noise_duration_s:.0f}s ({noise_duration_s/3600:.1f} hours)"
    )
    print(f"  Max 32s injections:    {max_injections}")
    print(f"  Recommended usage:     ~{max_injections//2} (50% duty cycle)")

    # ============================================================
    # 7. PIPELINE COMPONENT CHECK
    # ============================================================
    print("\n" + "=" * 70)
    print("7. PIPELINE COMPONENT READINESS")
    print("=" * 70)

    components = {
        "src/data/gwosc_api.py": "GWOSC API client",
        "src/data/fetcher.py": "Data fetcher",
        "src/data/preprocessing.py": "Preprocessing",
        "src/data/dataset.py": "Dataset loader",
        "src/data/injection.py": "Injection module",
        "src/features/spectrogram.py": "Spectrogram generator",
        "src/features/ridge.py": "Ridge extraction",
        "src/models/cnn.py": "CNN model",
        "src/models/physics_loss.py": "Physics-informed loss",
        "src/training/trainer.py": "Training loop",
        "src/evaluation/metrics.py": "Evaluation metrics",
        "configs/config.yaml": "Main config",
        "configs/model_params.yaml": "Model parameters",
        "configs/injection_params.yaml": "Injection parameters",
    }

    print("\nComponent Status:")
    all_present = True
    for path, desc in components.items():
        exists = Path(path).exists()
        status = "✓" if exists else "✗"
        if not exists:
            all_present = False
        print(f"  {status} {path:35} - {desc}")

    # ============================================================
    # 8. FINAL SUMMARY
    # ============================================================
    print("\n" + "=" * 70)
    print("8. FINAL SUMMARY & RECOMMENDATIONS")
    print("=" * 70)

    print("\n✅ READY:")
    print(f"   - {len(event_files)} real event strain files")
    print(f"   - {len(noise_files)} noise segments (~{total_duration_hrs:.0f} hours)")
    print(f"   - Event manifest with {len(event_df)} events")
    print(f"   - Noise manifest with {len(noise_df)} segments")

    print("\n⚠️  CONCERNS:")
    print(
        f"   - Severe class imbalance: {train_bbh}:{train_ns} BBH:NS ({train_bbh/max(train_ns,1):.0f}:1)"
    )
    print(f"   - Only {train_ns} NS-present events for training")
    print(
        f"   - {len(test_df[test_df['label_binary']=='unknown'])} test events without labels"
    )

    print("\n📋 RECOMMENDATIONS:")
    print(
        f"   1. Generate {synthetic_ns_needed}-{train_bbh} synthetic NS-present events"
    )
    print(f"   2. Generate {synthetic_bbh_recommended} synthetic BBH events")
    print("   3. Use class weights or focal loss during training")
    print("   4. Consider data augmentation (time shifts, noise addition)")
    print("   5. Prioritize recall for NS-present class (per ADR-008)")

    print("\n" + "=" * 70)
    print("                    ASSESSMENT COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
if __name__ == "__main__":
    main()
if __name__ == "__main__":
    main()
