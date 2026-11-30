"""
Polite, cached fetching shared by the crawler and the ingest pipeline.

* robots.txt is read with `requests` (not urllib's RobotFileParser.read(),
  which treats a 403 as "disallow everything"). Per RFC 9309: 2xx -> parse,
  4xx -> no rules (allow), 5xx/unreachable -> assume disallowed.
* Every page is cached on disk, so re-running chunking/embedding experiments
  never re-hits the sites.
* One request every `delay` seconds per host, with an honest User-Agent.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from urllib import robotparser
from urllib.parse import urlparse

import requests

from rag.config import RAW_DIR

# Kept short on purpose: ato.gov.au returns 403 for UAs carrying a "contact: <email>" suffix.
USER_AGENT = "au-finance-rag/0.1"


class Fetcher:
    def __init__(self, cache_dir: Path = RAW_DIR, delay: float = 1.5,
                 max_age_days: float = 7.0, session: requests.Session | None = None):
        self.cache_dir = Path(cache_dir)
        self.delay = delay
        self.max_age = max_age_days * 86400
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self._robots: dict[str, robotparser.RobotFileParser | None] = {}
        self._last: dict[str, float] = {}

    # --- robots ---
    def robots_allows(self, url: str) -> bool:
        p = urlparse(url)
        base = f"{p.scheme}://{p.netloc}"
        if base not in self._robots:
            try:
                r = self.session.get(base + "/robots.txt", timeout=20)
            except requests.RequestException:
                self._robots[base] = None             # unreachable -> disallow
            else:
                if r.status_code == 200:
                    rp = robotparser.RobotFileParser()
                    rp.parse(r.text.splitlines())
                    self._robots[base] = rp
                elif 400 <= r.status_code < 500:
                    rp = robotparser.RobotFileParser()
                    rp.parse([])                      # no rules -> allow all
                    self._robots[base] = rp
                else:
                    self._robots[base] = None
        rp = self._robots[base]
        return bool(rp and rp.can_fetch(USER_AGENT, url))

    # --- cache ---
    def cache_path(self, url: str, ext: str = ".html") -> Path:
        host = urlparse(url).hostname or "unknown"
        return self.cache_dir / host / (hashlib.sha256(url.encode()).hexdigest()[:16] + ext)

    def _fresh(self, path: Path, max_age: float | None) -> bool:
        return path.exists() and (max_age is None or time.time() - path.stat().st_mtime <= max_age)

    def cached(self, url: str, max_age: float | None = None) -> str | None:
        path = self.cache_path(url)
        if not path.exists():
            return None
        age = time.time() - path.stat().st_mtime
        if max_age is not None and age > max_age:
            return None
        return path.read_text(encoding="utf-8")

    # --- fetch ---
    def _download(self, url: str) -> requests.Response:
        """robots check, per-host delay, retries. Raises PermissionError / RuntimeError."""
        if not self.robots_allows(url):
            raise PermissionError(f"robots.txt disallows {url}")
        host = urlparse(url).netloc
        wait = self.delay - (time.time() - self._last.get(host, 0))
        if wait > 0:
            time.sleep(wait)
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                r = self.session.get(url, timeout=60)
                self._last[host] = time.time()
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(2 ** attempt * 2)
                    continue
                r.raise_for_status()
                return r
            except requests.RequestException as e:
                last_exc = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"failed to fetch {url}: {last_exc}")

    def get(self, url: str, refresh: bool = False, offline: bool = False) -> tuple[str, str]:
        """Return (html, origin) where origin is 'cache' or 'network'."""
        if not refresh:
            hit = self.cached(url, None if offline else self.max_age)
            if hit is not None:
                return hit, "cache"
        if offline:
            raise FileNotFoundError(f"not cached and --offline set: {url}")
        r = self._download(url)
        path = self.cache_path(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(r.text, encoding="utf-8")
        return r.text, "network"

    def get_bytes(self, url: str, refresh: bool = False, offline: bool = False,
                  ext: str = ".pdf") -> tuple[bytes, str]:
        """Binary twin of get() for PDFs: (content, origin), cached as <hash>.pdf."""
        path = self.cache_path(url, ext)
        if not refresh and self._fresh(path, None if offline else self.max_age):
            return path.read_bytes(), "cache"
        if offline:
            raise FileNotFoundError(f"not cached and --offline set: {url}")
        r = self._download(url)
        if not r.content.startswith(b"%PDF"):
            raise RuntimeError(f"not a PDF (got {r.headers.get('content-type', '?')}): {url}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(r.content)
        return r.content, "network"
