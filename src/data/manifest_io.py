"""Manifest IO helpers.

Manifests are *metadata* (event lists, labels, pointers to files). They are not
strain payloads.

We support Parquet (preferred) and CSV (fallback) so the pipeline can be:
- fast for large tables (Parquet)
- still easy to inspect when needed
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import pandas as pd

PathLike = Union[str, Path]


def read_manifest(path: PathLike) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(str(p))

    suffix = p.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(p)
    if suffix == ".csv":
        return pd.read_csv(p)

    raise ValueError(f"Unsupported manifest format: {p} (expected .parquet or .csv)")


def write_manifest(df: pd.DataFrame, path: PathLike) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    suffix = p.suffix.lower()
    if suffix == ".parquet":
        df.to_parquet(p, index=False)
        return
    if suffix == ".csv":
        df.to_csv(p, index=False)
        return

    raise ValueError(f"Unsupported manifest format: {p} (expected .parquet or .csv)")


def default_event_manifest_path(manifests_dir: Path) -> Path:
    """Prefer parquet, fall back to csv if it already exists."""
    pq = manifests_dir / "event_manifest.parquet"
    csv = manifests_dir / "event_manifest.csv"
    return csv if csv.exists() and not pq.exists() else pq


def default_noise_manifest_path(manifests_dir: Path) -> Path:
    pq = manifests_dir / "noise_manifest.parquet"
    csv = manifests_dir / "noise_manifest.csv"
    return csv if csv.exists() and not pq.exists() else pq
