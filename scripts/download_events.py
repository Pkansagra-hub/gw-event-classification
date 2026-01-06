"""Download event-centered strain segments from GWOSC using GWpy.

This script will be wired up after `manifests/event_manifest.csv` exists.

Intended behavior:
- Read `manifests/event_manifest.csv`
- For each event, download strain around merger time (±window_duration)
- Save under `data/raw/{run}/...`

Why this is a separate script:
- It is slow and IO-heavy (network)
- Keeping it separate from feature extraction avoids re-downloading

Usage (later):
  python scripts/download_events.py --config configs/config.yaml --manifest manifests/event_manifest.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data.fetcher import GWDataFetcher
from src.data.manifest_io import default_event_manifest_path
from src.utils.config import ensure_dirs, load_config, resolve_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Download event-centered strain data (stub)"
    )
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--manifest", default=None, help="Path to event_manifest.csv")
    p.add_argument(
        "--max-events",
        type=int,
        default=None,
        help="For testing: download only first N",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    ensure_dirs(cfg, keys=["raw_data", "manifests"])  # create folders

    manifests_dir = resolve_path(cfg, "manifests")
    manifest_path = (
        Path(args.manifest)
        if args.manifest
        else default_event_manifest_path(manifests_dir)
    )

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}. Run scripts/build_event_manifest.py first."
        )

    fetcher = GWDataFetcher(
        cache_dir=str(resolve_path(cfg, "raw_data")),
        sample_rate=int(cfg["data"]["sample_rate"]),
        verbose=True,
    )

    detector = cfg["data"].get("primary_detector", "L1")
    window = float(cfg["data"].get("window_duration", 32))

    # Note: GWDataFetcher currently caches as `data/raw/{event}_{detector}_{sr}Hz.hdf5`.
    # We will later align this with the dossier convention `data/raw/{run}/{event}_{detector}.hdf5`.
    _ = fetcher.fetch_events_from_manifest(
        manifest_path=str(manifest_path),
        detector=detector,
        duration=window,
        max_events=args.max_events,
    )


if __name__ == "__main__":
    main()
