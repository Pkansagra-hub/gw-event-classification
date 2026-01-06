#!/usr/bin/env python
"""
Master Data Exploration Script
==============================
Run all exploration modules and generate complete visualization suite.

Usage:
    python scripts/run_exploration.py [--all] [--waveforms] [--spectrograms] [--distributions] [--overview]
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent


def run_script(script_name: str) -> bool:
    """Run a Python script and return success status."""
    script_path = PROJECT_ROOT / "scripts" / script_name

    print(f"\n{'='*70}")
    print(f"Running: {script_name}")
    print(f"{'='*70}")

    try:
        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(PROJECT_ROOT),
            capture_output=False,
            text=True,
        )
        return result.returncode == 0
    except Exception as e:
        print(f"Error running {script_name}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Run data exploration and generate visualizations"
    )
    parser.add_argument(
        "--all", action="store_true", help="Run all exploration modules"
    )
    parser.add_argument(
        "--waveforms", action="store_true", help="Generate waveform visualizations"
    )
    parser.add_argument(
        "--spectrograms",
        action="store_true",
        help="Generate spectrogram visualizations",
    )
    parser.add_argument(
        "--distributions",
        action="store_true",
        help="Generate parameter distribution plots",
    )
    parser.add_argument(
        "--overview", action="store_true", help="Generate dataset overview statistics"
    )

    args = parser.parse_args()

    # Default to all if no specific option given
    if not any(
        [args.all, args.waveforms, args.spectrograms, args.distributions, args.overview]
    ):
        args.all = True

    scripts = []
    if args.all or args.waveforms:
        scripts.append("explore_waveforms.py")
    if args.all or args.spectrograms:
        scripts.append("explore_spectrograms.py")
    if args.all or args.distributions:
        scripts.append("explore_distributions.py")
    if args.all or args.overview:
        scripts.append("explore_overview.py")

    print("=" * 70)
    print("GRAVITATIONAL WAVE DATA EXPLORATION")
    print("=" * 70)
    print(f"\nScripts to run: {len(scripts)}")
    for script in scripts:
        print(f"  - {script}")

    start_time = time.time()
    results = {}

    for script in scripts:
        success = run_script(script)
        results[script] = success

    elapsed = time.time() - start_time

    # Summary
    print("\n" + "=" * 70)
    print("EXPLORATION COMPLETE")
    print("=" * 70)

    print(f"\nTime elapsed: {elapsed:.1f} seconds")
    print("\nResults:")
    for script, success in results.items():
        status = "✓ SUCCESS" if success else "✗ FAILED"
        print(f"  {script}: {status}")

    # Output locations
    print("\nOutput directories:")
    print("  - Waveforms:     exploration/waveforms/")
    print("  - Spectrograms:  exploration/spectrograms/")
    print("  - Distributions: exploration/distributions/")
    print("  - Overview:      exploration/overview/")

    # Count generated files
    total_png = len(list((PROJECT_ROOT / "exploration").rglob("*.png")))
    total_jpg = len(list((PROJECT_ROOT / "exploration").rglob("*.jpg")))
    print(f"\nGenerated: {total_png} PNG files, {total_jpg} JPG files")

    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
