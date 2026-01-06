"""Build `manifests/event_manifest.csv`.

This is intentionally a *starter scaffold*.

Next step (when we start downloading data):
- Query GWOSC event API / gwosc python package for GWTC confident events
- Create a manifest with columns like:
  - event_name, gps_time, run, class_label (BBH/BNS/NSBH), label_binary (BBH/NS-present)
  - detectors_available, catalog, far, network_snr (if available)

Why a separate manifest step?
- Keeps the download step deterministic and reproducible
- Lets us audit labels before touching data files

Usage (later):
  python scripts/build_event_manifest.py --config configs/config.yaml

For now, this script only creates the `manifests/` folder and prints guidance.
"""

from __future__ import annotations

import argparse

from src.data.manifest_io import default_event_manifest_path
from src.utils.config import ensure_dirs, load_config, resolve_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build real-event manifest (stub)")
    p.add_argument("--config", default="configs/config.yaml")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    ensure_dirs(cfg, keys=["manifests"])  # ensure manifests exists

    manifests_dir = resolve_path(cfg, "manifests")
    out_path = default_event_manifest_path(manifests_dir)

    if out_path.exists():
        print(f"Manifest already exists: {out_path}")
        print("(Not overwriting.)")
        return

    print("Manifest generation is not implemented yet.")
    print("Next: implement GWOSC/GWTC query and write the event manifest here:")
    print(f"  {out_path}")


if __name__ == "__main__":
    main()
