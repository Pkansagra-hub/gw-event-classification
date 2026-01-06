#!/usr/bin/env python
"""
Generate synthetic gravitational wave events.

This script generates synthetic BBH, BNS, and NSBH events by injecting
analytical waveforms into real LIGO noise. The synthetic data is used
to augment the training set and address class imbalance.

Usage:
    python scripts/generate_synthetic.py
    python scripts/generate_synthetic.py --n-bbh 100 --n-bns 50 --n-nsbh 50
    python scripts/generate_synthetic.py --dry-run
"""

import argparse
import sys
from pathlib import Path

# Add repo root to path
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd
from src.data.synthetic_generator import generate_synthetic_dataset


def parse_args():
    parser = argparse.ArgumentParser(description="Generate synthetic GW events")

    parser.add_argument(
        "--n-bbh",
        type=int,
        default=75,
        help="Number of BBH events to generate (default: 75)",
    )
    parser.add_argument(
        "--n-bns",
        type=int,
        default=35,
        help="Number of BNS (NS-present) events to generate (default: 35)",
    )
    parser.add_argument(
        "--n-nsbh",
        type=int,
        default=35,
        help="Number of NSBH (NS-present) events to generate (default: 35)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/synthetic",
        help="Output directory for synthetic data",
    )
    parser.add_argument(
        "--noise-manifest",
        type=str,
        default="manifests/noise_manifest.parquet",
        help="Path to noise manifest",
    )
    parser.add_argument(
        "--snr-min", type=float, default=8.0, help="Minimum target SNR (default: 8.0)"
    )
    parser.add_argument(
        "--snr-max", type=float, default=30.0, help="Maximum target SNR (default: 30.0)"
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=4096,
        help="Sample rate in Hz (default: 4096)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=32.0,
        help="Duration of each event in seconds (default: 32.0)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be generated without generating",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 70)
    print("           SYNTHETIC DATA GENERATION")
    print("=" * 70)
    print()

    total_ns = args.n_bns + args.n_nsbh
    total_events = args.n_bbh + total_ns

    print("Configuration:")
    print(f"  BBH events:        {args.n_bbh}")
    print(f"  BNS events:        {args.n_bns}")
    print(f"  NSBH events:       {args.n_nsbh}")
    print(f"  Total NS-present:  {total_ns}")
    print(f"  Total events:      {total_events}")
    print(f"  SNR range:         [{args.snr_min}, {args.snr_max}]")
    print(f"  Sample rate:       {args.sample_rate} Hz")
    print(f"  Duration:          {args.duration} s")
    print(f"  Output directory:  {args.output_dir}")
    print()

    # Check noise manifest exists
    noise_manifest = Path(args.noise_manifest)
    if not noise_manifest.exists():
        print(f"ERROR: Noise manifest not found: {noise_manifest}")
        sys.exit(1)

    noise_df = pd.read_parquet(noise_manifest)
    print(f"Noise segments available: {len(noise_df)}")

    if args.dry_run:
        print()
        print("[DRY RUN] Would generate:")
        print(f"  - {args.n_bbh} BBH files in {args.output_dir}/bbh/")
        print(f"  - {args.n_bns} BNS files in {args.output_dir}/ns_present/")
        print(f"  - {args.n_nsbh} NSBH files in {args.output_dir}/ns_present/")
        print("  - Manifest: manifests/synthetic_manifest.parquet")
        print()

        # Estimate file sizes
        samples_per_file = args.sample_rate * args.duration
        bytes_per_file = samples_per_file * 4  # float32
        total_bytes = total_events * bytes_per_file
        print(f"Estimated disk usage: {total_bytes / (1024**2):.1f} MB")
        return

    print()
    print("Starting generation...")
    print()

    # Generate synthetic dataset
    manifest_df = generate_synthetic_dataset(
        output_dir=args.output_dir,
        noise_manifest_path=args.noise_manifest,
        n_bbh=args.n_bbh,
        n_bns=args.n_bns,
        n_nsbh=args.n_nsbh,
        target_snr_range=(args.snr_min, args.snr_max),
        sample_rate=args.sample_rate,
        duration=args.duration,
        random_seed=args.seed,
    )

    # Save manifest
    manifest_path = Path("manifests/synthetic_manifest.parquet")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_df.to_parquet(manifest_path, index=False)

    print()
    print("=" * 70)
    print("                    GENERATION COMPLETE")
    print("=" * 70)
    print()
    print(f"Generated events: {len(manifest_df)}")
    print(f"  BBH:        {len(manifest_df[manifest_df['label_binary'] == 'BBH'])}")
    print(
        f"  NS-present: {len(manifest_df[manifest_df['label_binary'] == 'NS-present'])}"
    )
    print()
    print(f"Manifest saved to: {manifest_path}")
    print()

    # Summary stats
    print("Mass distribution:")
    print(
        f"  m1 range: [{manifest_df['mass_1_source'].min():.2f}, {manifest_df['mass_1_source'].max():.2f}] M_sun"
    )
    print(
        f"  m2 range: [{manifest_df['mass_2_source'].min():.2f}, {manifest_df['mass_2_source'].max():.2f}] M_sun"
    )
    print()
    print("SNR distribution:")
    print(
        f"  SNR range: [{manifest_df['target_snr'].min():.1f}, {manifest_df['target_snr'].max():.1f}]"
    )
    print(f"  SNR mean:  {manifest_df['target_snr'].mean():.1f}")


if __name__ == "__main__":
    main()
