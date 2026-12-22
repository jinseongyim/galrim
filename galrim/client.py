"""GenRank.com API v2 read client.

Source of all data: GenRank.com  (https://www.genrank.com)
Docs: https://www.genrank.com/api/v2/docs.md
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

BASE = "https://www.genrank.com/api/v2"

# Contest-registered limits: 30/min, 1000/day, 10000/month.
# Stay a little under 30/min so a retry never trips the window.
MIN_INTERVAL = 60.0 / 26.0


class RateLimited(Exception):
    pass


class GenRankClient:
    """Reads the index and caches every response on disk.

    The docs say: "Keep what you read and show it from your own store:
    the numbers do not change in between."  So every GET is cached by
    (path, params) and never re-fetched inside one edition.
    """

    def __init__(self, key: str | None = None, cache_dir: str | Path = "cache",
                 language: str = "ko") -> None:
        self.key = key or os.environ.get("GENRANK_API_KEY", "")
        if not self.key:
            raise SystemExit(
                "GENRANK_API_KEY is not set.  Issue a free key at "
                "https://www.genrank.com/api-key and export it."
            )
        self.language = language
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._last_call = 0.0
        self.calls = 0
        self.cache_hits = 0

    # -- internals ---------------------------------------------------
    def _cache_path(self, path: str, params: dict[str, Any]) -> Path:
        stem = path.strip("/").replace("/", "_")
        if params:
            tail = "_".join(f"{k}-{v}" for k, v in sorted(params.items()))
            stem = f"{stem}__{tail}"
        safe = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in stem)
        return self.cache_dir / f"{safe}.json"

    def _throttle(self) -> None:
        gap = time.monotonic() - self._last_call
        if gap < MIN_INTERVAL:
            time.sleep(MIN_INTERVAL - gap)
        self._last_call = time.monotonic()

    def get(self, path: str, use_cache: bool = True, **params: Any) -> dict:
        params.setdefault("language", self.language)
        params = {k: v for k, v in params.items() if v is not None}
        cp = self._cache_path(path, params)
        if use_cache and cp.exists():
            self.cache_hits += 1
            return json.loads(cp.read_text(encoding="utf-8"))

        url = f"{BASE}{path}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={
            "Authorization": f"Bearer {self.key}",
            "Accept": "application/json",
            "User-Agent": "galrim/0.1 (GenRank contest entry)",
        })
        for attempt in range(4):
            self._throttle()
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    body = json.loads(r.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    wait = 20 * (attempt + 1)
                    if attempt == 3:
                        raise RateLimited(f"429 on {path} after 4 tries") from e
                    time.sleep(wait)
                    continue
                if e.code in (500, 502, 503) and attempt < 3:
                    time.sleep(5 * (attempt + 1))
                    continue
                detail = e.read().decode("utf-8", "replace")[:300]
                raise RuntimeError(f"{e.code} on {path}: {detail}") from e
        self.calls += 1
        cp.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
        return body

    # -- endpoints used by galrim -------------------------------------
    def runs(self) -> dict:
        return self.get("/runs", use_cache=False)

    def models(self, scope: str = "national") -> dict:
        return self.get("/models", scope=scope)

    def categories(self, limit: int = 1000, offset: int = 0) -> dict:
        return self.get("/categories", limit=limit, offset=offset)

    def matrix(self, key: str, limit: int = 50) -> dict:
        return self.get(f"/categories/{key}/matrix", limit=limit)

    def methodology(self) -> dict:
        return self.get("/methodology")
