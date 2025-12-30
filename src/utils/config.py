"""Configuration loading utilities.

The project uses YAML configs under `configs/`. This module provides a small,
consistent API for scripts and notebooks.

Design goals:
- Resolve relative paths from the repository root
- Keep configs as plain dicts (no heavy framework)
- Make it easy to create output folders referenced in config
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import yaml


def get_repo_root(start: Optional[Path] = None) -> Path:
    """Find the repo root by walking upwards until we see `configs/config.yaml`."""
    current = (start or Path(__file__)).resolve()
    for parent in [current, *current.parents]:
        if (parent / "configs" / "config.yaml").exists():
            return parent
    # Fallback: assume src/utils/..../.. is repo root
    return Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path = "configs/config.yaml") -> Dict[str, Any]:
    """Load YAML config.

    Args:
        config_path: Path to YAML file. If relative, resolved from repo root.

    Returns:
        Config dict.
    """
    repo_root = get_repo_root()
    path = Path(config_path)
    if not path.is_absolute():
        path = (repo_root / path).resolve()

    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError(f"Config at {path} did not parse to a dict")

    cfg.setdefault("paths", {})
    cfg["paths"].setdefault("repo_root", str(repo_root))

    return cfg


def resolve_path(cfg: Dict[str, Any], key: str) -> Path:
    """Resolve a path in `cfg['paths'][key]` relative to repo root."""
    repo_root = Path(cfg.get("paths", {}).get("repo_root", get_repo_root())).resolve()
    raw = cfg.get("paths", {}).get(key)
    if raw is None:
        raise KeyError(f"paths.{key} not found in config")

    p = Path(raw)
    return p if p.is_absolute() else (repo_root / p).resolve()


def ensure_dirs(
    cfg: Dict[str, Any], keys: Optional[list[str]] = None
) -> Dict[str, Path]:
    """Create directories referenced in config.

    Args:
        cfg: Loaded config.
        keys: Optional list of keys under `paths` to create. If None, create the
            common output/data folders.

    Returns:
        Mapping {key: resolved_path}.
    """
    default_keys = [
        "manifests",
        "raw_data",
        "noise_data",
        "synthetic_data",
        "spectrograms",
        "features",
        "outputs",
        "models",
        "figures",
        "results",
        "logs",
    ]

    created: Dict[str, Path] = {}
    for k in keys or default_keys:
        try:
            p = resolve_path(cfg, k)
        except KeyError:
            continue
        p.mkdir(parents=True, exist_ok=True)
        created[k] = p

    return created
