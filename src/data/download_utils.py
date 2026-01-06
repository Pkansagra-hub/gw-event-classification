"""Download and logging utilities.

These helpers keep the scripts simpler and make downloads resumable.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path


def sha256_file(path: Path, *, chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


@dataclass
class DownloadLogRow:
    kind: str
    status: str
    out_path: str
    url: str
    bytes: int
    sha256: str
    error: str


def append_download_log(
    log_path: Path,
    row: DownloadLogRow,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = log_path.exists()

    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "kind",
                "status",
                "out_path",
                "url",
                "bytes",
                "sha256",
                "error",
            ],
        )
        if not file_exists:
            writer.writeheader()
        writer.writerow(
            {
                "kind": row.kind,
                "status": row.status,
                "out_path": row.out_path,
                "url": row.url,
                "bytes": int(row.bytes),
                "sha256": row.sha256,
                "error": row.error,
            }
        )


def append_download_log_jsonl(log_path: Path, row: DownloadLogRow) -> None:
    """Append an event/noise download record as JSONL.

    JSONL is append-friendly (unlike Parquet) and is nicer than CSV when you want
    structured fields without worrying about commas/newlines.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": row.kind,
        "status": row.status,
        "out_path": row.out_path,
        "url": row.url,
        "bytes": int(row.bytes),
        "sha256": row.sha256,
        "error": row.error,
    }
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def atomic_rename(tmp_path: Path, final_path: Path) -> None:
    final_path.parent.mkdir(parents=True, exist_ok=True)
    os.replace(str(tmp_path), str(final_path))


def safe_mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
