"""GWOSC API v2 client helpers.

We keep this lightweight (requests + small pagination helper) so scripts can:
- list catalogs
- list event versions (with default parameters)
- list run timelines/segments (for noise)
- list strain file tiles and download URLs

API reference:
- `GWOSC API.yaml` in repo root (OpenAPI 3.1)
- base URL (public): https://gwosc.org/api/v2

Notes:
- GWOSC API v2 is paginated; most list endpoints return {count,next,previous,results}.
- Some endpoints in the OpenAPI spec show "No response body" but in practice
  they return JSON. We handle both dict and list responses.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Mapping, Optional

import requests


@dataclass(frozen=True)
class GWOSCClientConfig:
    base_url: str = "https://gwosc.org/api/v2"
    timeout_s: float = 60.0
    max_retries: int = 6
    backoff_initial_s: float = 1.0
    backoff_max_s: float = 30.0
    user_agent: str = "gw-event-classification/0.1"


class GWOSCClient:
    """Minimal GWOSC API v2 client with pagination + retry."""

    def __init__(
        self,
        cfg: Optional[GWOSCClientConfig] = None,
        session: Optional[requests.Session] = None,
    ):
        self.cfg = cfg or GWOSCClientConfig()
        self.session = session or requests.Session()
        self.session.headers.setdefault("User-Agent", self.cfg.user_agent)

    def _abs_url(self, path_or_url: str) -> str:
        if path_or_url.startswith("http://") or path_or_url.startswith("https://"):
            return path_or_url
        base = self.cfg.base_url.rstrip("/")
        path = path_or_url if path_or_url.startswith("/") else f"/{path_or_url}"
        return f"{base}{path}"

    def get_json(
        self, path_or_url: str, params: Optional[Mapping[str, Any]] = None
    ) -> Any:
        url = self._abs_url(path_or_url)
        backoff = self.cfg.backoff_initial_s

        for attempt in range(self.cfg.max_retries):
            resp = self.session.get(url, params=params, timeout=self.cfg.timeout_s)

            # Retry on rate-limit and transient errors.
            if resp.status_code in {429, 500, 502, 503, 504}:
                if attempt == self.cfg.max_retries - 1:
                    resp.raise_for_status()
                time.sleep(min(backoff, self.cfg.backoff_max_s))
                backoff = min(backoff * 2, self.cfg.backoff_max_s)
                continue

            resp.raise_for_status()

            # Some endpoints might return no JSON, but our usage expects JSON.
            # If it fails, propagate with context.
            try:
                return resp.json()
            except Exception as e:  # pragma: no cover
                raise RuntimeError(
                    f"Non-JSON response from {url}: {resp.text[:200]}"
                ) from e

        raise RuntimeError(f"Failed to GET {url} after {self.cfg.max_retries} retries")

    def iter_paginated(
        self,
        path_or_url: str,
        params: Optional[Mapping[str, Any]] = None,
        *,
        pagesize: int = 200,
        max_pages: Optional[int] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Iterate over `results` in a paginated endpoint.

        Handles:
        - standard DRF pagination (dict with 'results' and 'next')
        - endpoints that return a bare list (rare)
        """
        p: Dict[str, Any] = dict(params or {})
        p.setdefault("pagesize", pagesize)

        url: str = self._abs_url(path_or_url)
        page_count = 0

        while True:
            payload = self.get_json(url, params=p)

            # Common case: dict with results
            if isinstance(payload, dict) and "results" in payload:
                results = payload.get("results") or []
                if not isinstance(results, list):
                    raise TypeError(
                        f"Expected list results from {url}, got {type(results)}"
                    )

                for item in results:
                    if isinstance(item, dict):
                        yield item
                    else:
                        yield {"value": item}

                next_url = payload.get("next")
                if not next_url:
                    return

                url = self._abs_url(str(next_url))
                p = {}  # next already has params

            # Alternate: bare list
            elif isinstance(payload, list):
                for item in payload:
                    if isinstance(item, dict):
                        yield item
                    else:
                        yield {"value": item}
                return
            else:
                raise TypeError(f"Unexpected payload type from {url}: {type(payload)}")

            page_count += 1
            if max_pages is not None and page_count >= max_pages:
                return

    # Convenience wrappers

    def list_catalogs(self) -> List[Dict[str, Any]]:
        return list(self.iter_paginated("/catalogs"))

    def list_event_versions(
        self,
        *,
        releases: Optional[List[str]] = None,
        lastver: bool = True,
        include_default_parameters: bool = True,
        extra_params: Optional[Mapping[str, Any]] = None,
    ) -> Iterator[Dict[str, Any]]:
        params: Dict[str, Any] = dict(extra_params or {})
        if releases:
            # API expects comma separated list
            params["release"] = ",".join(releases)
        if lastver:
            params["lastver"] = "true"
        if include_default_parameters:
            params["include-default-parameters"] = "true"

        return self.iter_paginated("/event-versions", params=params)

    def list_run_segments(
        self,
        run: str,
        timeline_name: str,
        *,
        start: Optional[int] = None,
        stop: Optional[int] = None,
        compact: bool = True,
        pagesize: int = 200,
    ) -> Iterator[Dict[str, Any]]:
        params: Dict[str, Any] = {"pagesize": pagesize}
        if start is not None:
            params["start"] = int(start)
        if stop is not None:
            params["stop"] = int(stop)
        if compact:
            params["compact"] = "true"

        path = f"/runs/{run}/timelines/{timeline_name}/segments"
        return self.iter_paginated(path, params=params, pagesize=pagesize)

    def list_event_version_strain_files(
        self,
        event_version_name: str,
        *,
        detector: Optional[str] = None,
        sample_rate_khz: Optional[int] = None,
        duration_s: Optional[int] = None,
        file_format: str = "hdf5",
        pagesize: int = 200,
    ) -> List[Dict[str, Any]]:
        params: Dict[str, Any] = {"pagesize": pagesize}
        if detector is not None:
            params["detector"] = detector
        if sample_rate_khz is not None:
            params["sample-rate"] = int(sample_rate_khz)
        if duration_s is not None:
            params["duration"] = int(duration_s)
        if file_format:
            params["file-format"] = file_format

        path = f"/event-versions/{event_version_name}/strain-files"
        return list(self.iter_paginated(path, params=params, pagesize=pagesize))

    def download_file(
        self, url: str, out_path: str, *, chunk_bytes: int = 1 << 20
    ) -> None:
        """Stream-download a file with retry (reuses session)."""
        backoff = self.cfg.backoff_initial_s
        for attempt in range(self.cfg.max_retries):
            resp = self.session.get(url, stream=True, timeout=self.cfg.timeout_s)
            if resp.status_code in {429, 500, 502, 503, 504}:
                if attempt == self.cfg.max_retries - 1:
                    resp.raise_for_status()
                time.sleep(min(backoff, self.cfg.backoff_max_s))
                backoff = min(backoff * 2, self.cfg.backoff_max_s)
                continue

            resp.raise_for_status()
            with open(out_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=chunk_bytes):
                    if chunk:
                        f.write(chunk)
            return

        raise RuntimeError(
            f"Failed to download {url} after {self.cfg.max_retries} retries"
        )
