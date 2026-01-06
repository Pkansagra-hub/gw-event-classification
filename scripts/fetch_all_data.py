"""End-to-end data fetch for the project.

This is the script you run when you *mean it*:
- Build a reproducible real-event manifest from GWOSC API v2
- Download event-centered strain tiles (HDF5) per event per detector
- Fetch and cache noise segments (for synthetic injections)
- Log everything (resumable)

It is designed to be safe to re-run:
- Existing files are skipped
- A JSONL download log is appended

Outputs:
- manifests/event_manifest.parquet (preferred; CSV supported as fallback)
- manifests/noise_manifest.parquet (preferred; CSV supported as fallback)
- data/raw/<run>/...
- data/noise/<run>/...
- outputs/logs/download_log.jsonl

Usage examples:
  python scripts/fetch_all_data.py --config configs/config.yaml
  python scripts/fetch_all_data.py --events-only
  python scripts/fetch_all_data.py --noise-only --noise-count 200 --noise-duration 4096
  python scripts/fetch_all_data.py --max-events 10 --dry-run
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Add repo root to path for src imports
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd
from src.data.download_utils import (
    DownloadLogRow,
    append_download_log_jsonl,
    atomic_rename,
    sha256_file,
)
from src.data.fetcher import GWDataFetcher
from src.data.gwosc_api import GWOSCClient, GWOSCClientConfig
from src.data.manifest_io import (
    default_event_manifest_path,
    default_noise_manifest_path,
    read_manifest,
    write_manifest,
)
from src.utils.config import ensure_dirs, load_config, resolve_path
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fetch all required data (GWOSC end-to-end)"
    )
    p.add_argument("--config", default="configs/config.yaml")

    p.add_argument(
        "--events-only",
        action="store_true",
        help="Only build manifest + download event strain",
    )
    p.add_argument(
        "--noise-only", action="store_true", help="Only fetch noise segments"
    )

    p.add_argument(
        "--max-events",
        type=int,
        default=None,
        help="Limit number of real events (for testing)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not download; just print planned actions",
    )

    p.add_argument(
        "--detectors",
        default=None,
        help="Comma-separated detectors to fetch (e.g. H1,L1,V1). Default: from config.",
    )

    p.add_argument(
        "--sample-rate",
        type=int,
        default=None,
        help="Sample rate in Hz. Default: config data.sample_rate.",
    )

    p.add_argument(
        "--event-duration",
        type=int,
        default=None,
        help="Event strain tile duration in seconds (typically 32). Default: 32.",
    )

    p.add_argument(
        "--noise-count",
        type=int,
        default=200,
        help="How many noise segments to fetch total (across runs/detectors).",
    )
    p.add_argument(
        "--noise-duration",
        type=int,
        default=4096,
        help="Noise segment duration (seconds).",
    )
    p.add_argument(
        "--noise-run",
        default=None,
        help="Restrict noise segments to a specific run (e.g. O3b). Default: last training run.",
    )

    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for selecting noise segments.",
    )

    p.add_argument(
        "--api-base",
        default=None,
        help="GWOSC API base URL. Default: https://gwosc.org/api/v2",
    )

    return p.parse_args()


def _runs_from_config(cfg: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    train = list(cfg.get("data", {}).get("training_runs", []))
    test = list(cfg.get("data", {}).get("test_runs", []))
    return train, test


def _detectors_from_config(
    cfg: Dict[str, Any], arg_detectors: Optional[str]
) -> List[str]:
    if arg_detectors:
        return [d.strip() for d in arg_detectors.split(",") if d.strip()]

    primary = cfg.get("data", {}).get("primary_detector", "L1")
    secondary = cfg.get("data", {}).get("secondary_detector", "H1")
    use_multi = bool(cfg.get("data", {}).get("use_multi_detector", False))

    detectors = [str(primary)]
    if use_multi and secondary and secondary not in detectors:
        detectors.append(str(secondary))
    return detectors


def _infer_label_from_default_params(
    default_params: Any,
) -> Tuple[str, str, Dict[str, Any]]:
    """Infer BBH vs NS-present using mass_2_source if available.

    Returns:
        (class_label, label_binary, extracted_params)
    """
    extracted: Dict[str, Any] = {}

    # `include-default-parameters` returns a list of Parameter objects.
    # Parameter names use underscores (e.g., mass_2_source, not mass-2-source).
    if isinstance(default_params, list):
        for p in default_params:
            if not isinstance(p, dict):
                continue
            name = p.get("name")
            best = p.get("best")
            if name:
                # Store with both underscore and hyphen keys for compatibility
                extracted[name] = best
                extracted[name.replace("_", "-")] = best

    m2 = extracted.get("mass_2_source") or extracted.get("mass-2-source")

    # Conservative threshold for NS presence.
    ns_threshold = 3.0

    if m2 is None:
        return "unknown", "unknown", extracted

    try:
        m2f = float(m2)
    except Exception:
        return "unknown", "unknown", extracted

    if m2f <= ns_threshold:
        return "NS-present", "NS-present", extracted

    return "BBH", "BBH", extracted


# GPS ranges for observing runs (from GWOSC API)
_RUN_GPS_RANGES: Dict[str, Tuple[int, int]] = {
    "O1": (1126051217, 1137254417),
    "O2": (1164556817, 1187733618),
    "O3a": (1238166018, 1253977218),
    "O3b": (1256655618, 1269363618),
    "O4a": (1368195220, 1389456018),
}


def _gps_to_run(gps: float) -> Optional[str]:
    """Infer the observing run from a GPS time."""
    for run, (start, end) in _RUN_GPS_RANGES.items():
        if start <= gps <= end:
            return run
    return None


def build_event_manifest(
    cfg: Dict[str, Any],
    out_csv: Path,
    *,
    api_base: Optional[str] = None,
    max_events: Optional[int] = None,
) -> pd.DataFrame:
    train_runs, test_runs = _runs_from_config(cfg)
    wanted_runs = set(train_runs + test_runs)

    min_snr = float(cfg.get("data", {}).get("min_snr", 0.0))

    client_cfg = GWOSCClientConfig(base_url=api_base or "https://gwosc.org/api/v2")
    client = GWOSCClient(client_cfg)

    # Discover available catalogs and use all "confident" GWTC catalogs.
    # Also include GWTC-4.0 (O4a) which doesn't have a "-confident" suffix yet.
    catalogs = client.list_catalogs()
    confident_releases = sorted(
        [
            c["name"]
            for c in catalogs
            if isinstance(c, dict)
            and str(c.get("name", "")).startswith("GWTC-")
            and (
                str(c.get("name", "")).endswith("confident")
                or str(c.get("name", "")) == "GWTC-4.0"
            )
        ]
    )

    if not confident_releases:
        raise RuntimeError("No GWTC-*-confident catalogs found via /catalogs")

    rows: List[Dict[str, Any]] = []

    # Pull all event versions from confident releases, then filter locally by run.
    ev_iter = client.list_event_versions(
        releases=confident_releases,
        lastver=True,
        include_default_parameters=True,
        extra_params={"format": "json"},
    )

    for ev in ev_iter:
        if not isinstance(ev, dict):
            continue

        gps = ev.get("gps")
        if gps is None:
            continue

        # Infer run from GPS time since API doesn't provide run field
        run = ev.get("run") or _gps_to_run(float(gps))
        if run not in wanted_runs:
            continue

        # Filter by SNR if present
        default_params = ev.get("default_parameters") or ev.get("default-parameters")
        class_label, label_binary, extracted = _infer_label_from_default_params(
            default_params
        )

        snr = extracted.get("network_matched_filter_snr") or extracted.get(
            "network-matched-filter-snr"
        )
        try:
            snr_f = float(snr) if snr is not None else None
        except Exception:
            snr_f = None

        if snr_f is not None and snr_f < min_snr:
            continue

        split = (
            "train"
            if run in train_runs
            else ("test" if run in test_runs else "unknown")
        )

        rows.append(
            {
                "event_name": ev.get("name"),
                "event_version": ev.get(
                    "name"
                ),  # GWOSC v2 uses name for event-version resource
                "gps_time": float(gps),
                "run": run,
                "catalog": ev.get("catalog"),
                "version": ev.get("version"),
                "detectors": ",".join(ev.get("detectors") or []),
                "class_label": class_label,
                "label_binary": label_binary,
                "split": split,
                # Default parameter subset (best-effort)
                "network_snr": extracted.get("network-matched-filter-snr"),
                "far": extracted.get("far"),
                "p_astro": extracted.get("p-astro"),
                "mass_1_source": extracted.get("mass-1-source"),
                "mass_2_source": extracted.get("mass-2-source"),
                "chirp_mass_source": extracted.get("chirp-mass-source"),
            }
        )

        if max_events is not None and len(rows) >= max_events:
            break

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("Event manifest would be empty after filters.")

    write_manifest(df, out_csv)
    return df


def _pick_preferred_event_version_name(row: pd.Series) -> str:
    # event_version is stored as ev.get("name") from event-versions list.
    # That string is what /event-versions/{name}/... expects.
    v = row.get("event_version")
    if isinstance(v, str) and v.strip():
        return v.strip()
    # fallback
    return str(row["event_name"])


def download_event_strain_tiles(
    cfg: Dict[str, Any],
    manifest_df: pd.DataFrame,
    *,
    detectors: List[str],
    sample_rate_hz: int,
    duration_s: int,
    api_base: Optional[str],
    dry_run: bool,
) -> None:
    raw_dir = resolve_path(cfg, "raw_data")
    logs_dir = resolve_path(cfg, "logs")
    log_path = logs_dir / "download_log.jsonl"

    client_cfg = GWOSCClientConfig(base_url=api_base or "https://gwosc.org/api/v2")
    client = GWOSCClient(client_cfg)

    # Prefer downloading event-version strain tiles (HDF5) if available.
    # Fallback to gwpy fetch if strain tiles are missing.
    fetcher = GWDataFetcher(
        cache_dir=str(raw_dir), sample_rate=sample_rate_hz, verbose=False
    )

    for _, row in tqdm(
        manifest_df.iterrows(), total=len(manifest_df), desc="Event strain"
    ):
        run = str(row.get("run"))
        event_name = str(row.get("event_name"))
        ev_version_name = _pick_preferred_event_version_name(row)
        gps_raw = row.get("gps_time")
        if gps_raw is None or (isinstance(gps_raw, float) and pd.isna(gps_raw)):
            # Manifest should contain gps_time; skip gracefully if not.
            continue
        gps_time = float(gps_raw)

        for det in detectors:
            out_dir = raw_dir / run
            out_dir.mkdir(parents=True, exist_ok=True)

            out_name = f"{event_name}_{det}_{sample_rate_hz}Hz_{duration_s}s.hdf5"
            out_path = out_dir / out_name
            if out_path.exists():
                continue

            tiles = []
            try:
                tiles = client.list_event_version_strain_files(
                    ev_version_name,
                    detector=det,
                    sample_rate_khz=16 if sample_rate_hz >= 16000 else 4,
                    duration_s=int(duration_s),
                    file_format="hdf5",
                )
            except Exception:
                tiles = []

            download_url = None
            if tiles:
                # Try to find a tile with a download_url
                for t in tiles:
                    if isinstance(t, dict) and t.get("download_url"):
                        download_url = str(t["download_url"])
                        break

            if dry_run:
                if download_url:
                    print(f"[DRY-RUN] download {download_url} -> {out_path}")
                else:
                    print(
                        f"[DRY-RUN] gwpy fetch {event_name} {det} gps={gps_time} -> {out_path}"
                    )
                continue

            tmp_path = out_path.with_suffix(out_path.suffix + ".part")

            if download_url:
                try:
                    client.download_file(download_url, str(tmp_path))
                    atomic_rename(tmp_path, out_path)
                    digest = sha256_file(out_path)
                    append_download_log_jsonl(
                        log_path,
                        DownloadLogRow(
                            kind="event",
                            status="ok",
                            out_path=str(out_path),
                            url=download_url,
                            bytes=out_path.stat().st_size,
                            sha256=digest,
                            error="",
                        ),
                    )
                except Exception as e:
                    if tmp_path.exists():
                        tmp_path.unlink(missing_ok=True)
                    append_download_log_jsonl(
                        log_path,
                        DownloadLogRow(
                            kind="event",
                            status="error",
                            out_path=str(out_path),
                            url=download_url,
                            bytes=0,
                            sha256="",
                            error=str(e),
                        ),
                    )
                continue

            # Fallback: fetch via gwpy and write
            try:
                ts = fetcher.fetch_event(
                    event_name=event_name,
                    detector=det,
                    gps_time=gps_time,
                    duration=float(duration_s) / 2,
                )
                if ts is None:
                    raise RuntimeError("gwpy fetch returned None")
                ts.write(str(tmp_path), format="hdf5")
                atomic_rename(tmp_path, out_path)
                digest = sha256_file(out_path)
                append_download_log_jsonl(
                    log_path,
                    DownloadLogRow(
                        kind="event",
                        status="ok",
                        out_path=str(out_path),
                        url="gwpy.fetch_open_data",
                        bytes=out_path.stat().st_size,
                        sha256=digest,
                        error="",
                    ),
                )
            except Exception as e:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                append_download_log_jsonl(
                    log_path,
                    DownloadLogRow(
                        kind="event",
                        status="error",
                        out_path=str(out_path),
                        url="gwpy.fetch_open_data",
                        bytes=0,
                        sha256="",
                        error=str(e),
                    ),
                )


def _choose_noise_start_times(
    segments: List[Tuple[int, int]], duration_s: int, n: int, rng: random.Random
) -> List[int]:
    """Pick `n` start times uniformly from segments that can fit duration_s."""
    candidates: List[Tuple[int, int]] = []
    for s, e in segments:
        if e - s >= duration_s:
            candidates.append((s, e))

    if not candidates:
        return []

    starts: List[int] = []
    for _ in range(n):
        s, e = rng.choice(candidates)
        start = rng.randint(s, e - duration_s)
        starts.append(start)

    return starts


def fetch_noise_segments(
    cfg: Dict[str, Any],
    *,
    run: str,
    detectors: List[str],
    sample_rate_hz: int,
    noise_duration_s: int,
    noise_count: int,
    dry_run: bool,
    seed: int,
    api_base: Optional[str],
) -> None:
    noise_dir = resolve_path(cfg, "noise_data")
    logs_dir = resolve_path(cfg, "logs")
    log_path = logs_dir / "download_log.jsonl"
    manifests_dir = resolve_path(cfg, "manifests")
    noise_manifest_path = default_noise_manifest_path(manifests_dir)

    client_cfg = GWOSCClientConfig(base_url=api_base or "https://gwosc.org/api/v2")
    client = GWOSCClient(client_cfg)

    rng = random.Random(seed)

    # Fetch timeline segments per detector and sample randomly.
    # Use DATA timeline.
    manifest_rows: List[Dict[str, Any]] = []

    fetcher = GWDataFetcher(
        cache_dir=str(noise_dir / run), sample_rate=sample_rate_hz, verbose=False
    )

    per_detector = max(1, noise_count // max(1, len(detectors)))

    for det in detectors:
        timeline = f"{det}_DATA"

        seg_payloads = list(
            client.list_run_segments(run, timeline, compact=True, pagesize=200)
        )

        # The API may return segment lists in various shapes. We normalize to (start, stop).
        segments: List[Tuple[int, int]] = []
        for item in seg_payloads:
            # Sometimes compact response returns {"segments": [[s,e], ...]}.
            if (
                isinstance(item, dict)
                and "segments" in item
                and isinstance(item["segments"], list)
            ):
                for pair in item["segments"]:
                    if isinstance(pair, list) and len(pair) == 2:
                        segments.append((int(pair[0]), int(pair[1])))
                continue

            # Or item itself may have start/stop
            if isinstance(item, dict) and "start" in item and "stop" in item:
                segments.append((int(item["start"]), int(item["stop"])))

            # Or compact might return bare pairs wrapped under value
            if (
                isinstance(item, dict)
                and "value" in item
                and isinstance(item["value"], list)
                and len(item["value"]) == 2
            ):
                segments.append((int(item["value"][0]), int(item["value"][1])))

        starts = _choose_noise_start_times(
            segments, noise_duration_s, per_detector, rng
        )

        for start in tqdm(starts, desc=f"Noise {run} {det}"):
            out_dir = noise_dir / run
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = (
                out_dir
                / f"{det}_noise_{start}_{noise_duration_s}s_{sample_rate_hz}Hz.hdf5"
            )

            if out_path.exists():
                manifest_rows.append(
                    {
                        "run": run,
                        "detector": det,
                        "start_time": int(start),
                        "duration": int(noise_duration_s),
                        "sample_rate_hz": int(sample_rate_hz),
                        "file": str(out_path),
                    }
                )
                continue

            if dry_run:
                print(
                    f"[DRY-RUN] gwpy fetch noise {det} start={start} dur={noise_duration_s} -> {out_path}"
                )
                continue

            tmp_path = out_path.with_suffix(out_path.suffix + ".part")
            try:
                ts = fetcher.fetch_noise_segment(
                    detector=det,
                    start_time=float(start),
                    duration=float(noise_duration_s),
                    cache=False,
                )
                if ts is None:
                    raise RuntimeError("gwpy noise fetch returned None")
                ts.write(str(tmp_path), format="hdf5")
                atomic_rename(tmp_path, out_path)

                digest = sha256_file(out_path)
                append_download_log_jsonl(
                    log_path,
                    DownloadLogRow(
                        kind="noise",
                        status="ok",
                        out_path=str(out_path),
                        url="gwpy.fetch_open_data",
                        bytes=out_path.stat().st_size,
                        sha256=digest,
                        error="",
                    ),
                )

                manifest_rows.append(
                    {
                        "run": run,
                        "detector": det,
                        "start_time": int(start),
                        "duration": int(noise_duration_s),
                        "sample_rate_hz": int(sample_rate_hz),
                        "file": str(out_path),
                    }
                )

            except Exception as e:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
                append_download_log_jsonl(
                    log_path,
                    DownloadLogRow(
                        kind="noise",
                        status="error",
                        out_path=str(out_path),
                        url="gwpy.fetch_open_data",
                        bytes=0,
                        sha256="",
                        error=str(e),
                    ),
                )

    if manifest_rows:
        df = pd.DataFrame(manifest_rows)
        # Append / de-duplicate
        if noise_manifest_path.exists():
            old = read_manifest(noise_manifest_path)
            df = pd.concat([old, df], ignore_index=True)
            df = df.drop_duplicates(
                subset=[
                    "run",
                    "detector",
                    "start_time",
                    "duration",
                    "sample_rate_hz",
                    "file",
                ]
            ).reset_index(drop=True)
        write_manifest(df, noise_manifest_path)


def main() -> None:
    args = parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)

    train_runs, _test_runs = _runs_from_config(cfg)

    detectors = _detectors_from_config(cfg, args.detectors)
    sample_rate_hz = int(
        args.sample_rate or cfg.get("data", {}).get("sample_rate", 4096)
    )

    # For event tiles, 32s is the typical GWOSC release; we default to 32.
    event_duration_s = int(args.event_duration or 32)

    manifests_dir = resolve_path(cfg, "manifests")
    event_manifest_path = default_event_manifest_path(manifests_dir)

    do_events = not args.noise_only
    do_noise = not args.events_only

    if do_events:
        if not event_manifest_path.exists():
            print(f"Building event manifest -> {event_manifest_path}")
            df = build_event_manifest(
                cfg,
                event_manifest_path,
                api_base=args.api_base,
                max_events=args.max_events,
            )
        else:
            df = read_manifest(event_manifest_path)
            if args.max_events is not None:
                df = df.head(args.max_events)

        print(f"Event manifest rows: {len(df)}")
        download_event_strain_tiles(
            cfg,
            df,
            detectors=detectors,
            sample_rate_hz=sample_rate_hz,
            duration_s=event_duration_s,
            api_base=args.api_base,
            dry_run=bool(args.dry_run),
        )

    if do_noise:
        noise_run = args.noise_run or (train_runs[-1] if train_runs else "O3b")
        fetch_noise_segments(
            cfg,
            run=str(noise_run),
            detectors=detectors,
            sample_rate_hz=sample_rate_hz,
            noise_duration_s=int(args.noise_duration),
            noise_count=int(args.noise_count),
            dry_run=bool(args.dry_run),
            seed=int(args.seed),
            api_base=args.api_base,
        )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise
