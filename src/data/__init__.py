"""Data module for GW event classification.

This package depends on some heavy scientific libraries (e.g. gwpy, pycbc).
To keep imports usable in minimal environments (and in CI), we avoid failing at
import time when optional dependencies are missing.

The concrete features that require those packages will raise ImportError with a
clear message when called.
"""

from .dataset import GWDataset, SpectrogramDataset
from .fetcher import GWDataFetcher

try:  # gwpy optional at import time
    from .preprocessing import bandpass_filter, preprocess_strain, whiten
except Exception:  # pragma: no cover
    preprocess_strain = None  # type: ignore
    bandpass_filter = None  # type: ignore
    whiten = None  # type: ignore

try:  # pycbc optional at import time
    from .injection import SyntheticInjector
except Exception:  # pragma: no cover
    SyntheticInjector = None  # type: ignore


__all__ = [
    "GWDataFetcher",
    "GWDataset",
    "SpectrogramDataset",
    "preprocess_strain",
    "bandpass_filter",
    "whiten",
    "SyntheticInjector",
]
