"""
Depth-limited link discovery.

Takes seed URLs and follows links to a maximum depth (default 2), staying on
the same domain and under the seed's path prefix. Outputs a URL manifest for
review before ingestion.

Discovery is deliberately SEPARATE from ingestion. Crawlers surface pages you
did not anticipate, some of which are out of scope. Producing a manifest you
eyeball before indexing is the difference between a curated corpus and a pile
of whatever the site happened to link to.

Depth semantics:
    depth 0 = the seed page itself
    depth 1 = pages linked from the seed
    depth 2 = pages linked from those  (default stopping point)

Usage:
    python -m ingest.crawl --seeds config/seeds.txt --out config/discovered.yaml
    python -m ingest.crawl --url https://example.com/a --depth 2
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from urllib.parse import urljoin, urlparse, urldefrag
from urllib.robotparser import RobotFileParser

import requests
import yaml
from bs4 import BeautifulSoup


# Kept short on purpose: ato.gov.au returns 403 for UAs carrying a "contact: <email>" suffix.
USER_AGENT = "au-finance-rag/0.1"
REQUEST_DELAY = 1.0        # seconds between requests to the same host
TIMEOUT = 30
MAX_PAGES = 300            # hard ceiling; a safety net, not a target

# Paths that are out of scope regardless of where they were linked from.
# Extend as you discover noise. See PROJECT.md section 2 (out of scope).
EXCLUDE_PATTERNS = [
    r"/business",
    r"/smsf",
    r"self-managed",
    r"/tax-professionals",
    r"/media-centre",
    r"/news",
    r"/contact",
    r"/search",
    r"/login",
    r"/forms?/",
    r"\.(pdf|xlsx?|csv|docx?|zip|jpg|png|gif)$",   # handled by a separate path
]

# Link text that signals navigation chrome rather than content.
EXCLUDE_LINK_TEXT = {
    "home", "back to top", "print", "share", "feedback", "contact us",
    "privacy", "copyright", "accessibility", "sitemap", "subscribe",
}


@dataclass
class Page:
    url: str
    depth: int
    title: str = ""
    parent: str = ""
    linked_from_text: str = ""


@dataclass
class CrawlResult:
    pages: list[Page] = field(default_factory=list)
    skipped: dict[str, list[str]] = field(default_factory=dict)
    errors: list[tuple[str, str]] = field(default_factory=list)

    def note_skip(self, reason: str, url: str) -> None:
        self.skipped.setdefault(reason, []).append(url)


# --- URL handling -----------------------------------------------------------

def normalise(url: str) -> str:
    """Strip fragments and trailing slashes so the same page isn't crawled twice."""
    url, _ = urldefrag(url)
    parsed = urlparse(url)
    path = parsed.path.rstrip("/") or "/"
    # Drop query strings: on these sites they are almost always tracking or
    # pagination, not distinct content. Revisit if a source proves otherwise.
    return f"{parsed.scheme}://{parsed.netloc}{path}"


def path_prefix(url: str) -> str:
    """
    The seed's containing directory, used to keep the crawl inside its section.

    https://site/a/b/page  ->  /a/b
    """
    parsed = urlparse(normalise(url))
    parts = parsed.path.rsplit("/", 1)
    return parts[0] if len(parts) > 1 and parts[0] else "/"


def is_excluded(url: str) -> bool:
    lowered = url.lower()
    return any(re.search(p, lowered) for p in EXCLUDE_PATTERNS)


def in_scope(url: str, seed_host: str, seed_prefix: str, restrict_prefix: bool) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return False
    if parsed.netloc != seed_host:
        return False
    if restrict_prefix and not parsed.path.startswith(seed_prefix):
        return False
    return True


# --- Fetching ---------------------------------------------------------------

class Fetcher:
    """Fetches pages politely: one shared session, robots.txt, rate limiting."""

    def __init__(self, respect_robots: bool = True, delay: float = REQUEST_DELAY):
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self.delay = delay
        self.respect_robots = respect_robots
        self._robots: dict[str, RobotFileParser | None] = {}
        self._last_request: dict[str, float] = {}

    def _robots_for(self, url: str) -> RobotFileParser | None:
        # Read with requests so a 403 on robots.txt means "no rules" (RFC 9309),
        # not "disallow everything" as urllib's RobotFileParser.read() treats it.
        p = urlparse(url)
        host = p.netloc
        if host not in self._robots:
            rp = RobotFileParser()
            try:
                r = self.session.get(f"{p.scheme}://{host}/robots.txt", timeout=TIMEOUT)
                rp.parse(r.text.splitlines() if r.status_code == 200 else [])
            except Exception:
                rp = None          # unreadable robots.txt: proceed, but politely
            self._robots[host] = rp
        return self._robots[host]

    def allowed(self, url: str) -> bool:
        if not self.respect_robots:
            return True
        rp = self._robots_for(url)
        return True if rp is None else rp.can_fetch(USER_AGENT, url)

    def _wait(self, url: str) -> None:
        host = urlparse(url).netloc
        last = self._last_request.get(host)
        if last is not None:
            elapsed = time.monotonic() - last
            if elapsed < self.delay:
                time.sleep(self.delay - elapsed)
        self._last_request[host] = time.monotonic()

    def get(self, url: str) -> str | None:
        self._wait(url)
        resp = self.session.get(url, timeout=TIMEOUT)
        resp.raise_for_status()
        ctype = resp.headers.get("content-type", "")
        if "text/html" not in ctype:
            return None
        return resp.text


# --- Link extraction --------------------------------------------------------

def extract_links(html: str, base_url: str) -> list[tuple[str, str]]:
    """
    Return [(absolute_url, link_text)] from the main content area.

    Restricting to <main>/<article> matters: crawling the nav and footer
    pulls in the entire site regardless of depth limits.
    """
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["nav", "header", "footer", "aside", "script", "style"]):
        tag.decompose()

    container = None
    try:                                   # site profile knows where the real content lives
        from ingest.extract import _select_root
        from ingest.sites import profile_for
        container = _select_root(soup, profile_for(base_url))
    except KeyError:
        pass
    container = container or soup.find("main") or soup.find("article") or soup.body
    if container is None:
        return []

    links: list[tuple[str, str]] = []
    for a in container.find_all("a", href=True):
        text = a.get_text(" ", strip=True)
        if text.lower() in EXCLUDE_LINK_TEXT:
            continue
        links.append((urljoin(base_url, a["href"]), text))
    return links


def extract_title(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    h1 = soup.find("h1")
    if h1:
        return h1.get_text(" ", strip=True)
    if soup.title:
        return soup.title.get_text(strip=True)
    return ""


# --- Crawl ------------------------------------------------------------------

def crawl(
    seeds: list[str],
    max_depth: int = 2,
    restrict_prefix: bool = True,
    respect_robots: bool = True,
    max_pages: int = MAX_PAGES,
    delay: float = REQUEST_DELAY,
) -> CrawlResult:
    fetcher = Fetcher(respect_robots=respect_robots, delay=delay)
    result = CrawlResult()

    seen: set[str] = set()
    queue: deque[Page] = deque()

    # Each seed carries its own host and prefix, so seeds from different
    # sections or sites don't leak into one another.
    scope: dict[str, tuple[str, str]] = {}

    for seed in seeds:
        n = normalise(seed)
        scope[n] = (urlparse(n).netloc, path_prefix(n))
        if n not in seen:
            seen.add(n)
            queue.append(Page(url=n, depth=0))

    while queue:
        if len(result.pages) >= max_pages:
            print(f"Hit max_pages ({max_pages}); stopping.", file=sys.stderr)
            break

        page = queue.popleft()

        if not fetcher.allowed(page.url):
            result.note_skip("robots.txt", page.url)
            continue

        try:
            html = fetcher.get(page.url)
        except requests.RequestException as exc:
            result.errors.append((page.url, str(exc)))
            continue

        if html is None:
            result.note_skip("not html", page.url)
            continue

        page.title = extract_title(html)
        result.pages.append(page)
        print(f"[d{page.depth}] {page.title[:60]:60s} {page.url}")

        if page.depth >= max_depth:
            continue

        # Inherit scope from whichever seed this branch descends from.
        root = page.url if page.depth == 0 else page.parent
        host, prefix = scope.get(root, scope.get(page.url, ("", "/")))
        if page.depth > 0:
            for s, (h, p) in scope.items():
                if page.url.startswith(f"https://{h}{p}") or page.url.startswith(f"http://{h}{p}"):
                    host, prefix = h, p
                    break

        for raw_url, link_text in extract_links(html, page.url):
            child = normalise(raw_url)
            if child in seen:
                continue
            if not in_scope(child, host, prefix, restrict_prefix):
                result.note_skip("out of scope", child)
                seen.add(child)
                continue
            if is_excluded(child):
                result.note_skip("excluded pattern", child)
                seen.add(child)
                continue

            seen.add(child)
            queue.append(
                Page(
                    url=child,
                    depth=page.depth + 1,
                    parent=root,
                    linked_from_text=link_text,
                )
            )

    return result


# --- Output -----------------------------------------------------------------

def write_manifest(result: CrawlResult, out_path: Path, seeds: list[str]) -> None:
    """
    Write a manifest for manual review.

    `effective_fy` and `include` are left for you to fill in. Nothing is
    ingested until you have looked at this file.
    """
    manifest = {
        "crawled_on": date.today().isoformat(),
        "seeds": seeds,
        "pages": [
            {
                "url": p.url,
                "title": p.title,
                "depth": p.depth,
                "linked_from": p.parent or None,
                "link_text": p.linked_from_text or None,
                "include": True,          # set False to drop before ingestion
                "effective_fy": "TODO",   # read from the page; never assume
                "topic": "TODO",
            }
            for p in sorted(result.pages, key=lambda x: (x.depth, x.url))
        ],
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        yaml.safe_dump(manifest, f, sort_keys=False, width=100)


def print_summary(result: CrawlResult) -> None:
    by_depth: dict[int, int] = {}
    for p in result.pages:
        by_depth[p.depth] = by_depth.get(p.depth, 0) + 1

    print("\n" + "=" * 70)
    print(f"Crawled {len(result.pages)} pages")
    for d in sorted(by_depth):
        print(f"  depth {d}: {by_depth[d]}")

    if result.skipped:
        print("\nSkipped:")
        for reason, urls in sorted(result.skipped.items()):
            print(f"  {reason}: {len(urls)}")

    if result.errors:
        print(f"\nErrors: {len(result.errors)}")
        for url, msg in result.errors[:10]:
            print(f"  {url}\n    {msg}")


def load_seeds(path: Path) -> list[str]:
    seeds = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            seeds.append(line)
    return seeds


def main() -> None:
    ap = argparse.ArgumentParser(description="Depth-limited link discovery.")
    ap.add_argument("--url", action="append", default=[], help="Seed URL (repeatable)")
    ap.add_argument("--seeds", type=Path, help="File with one seed URL per line")
    ap.add_argument("--depth", type=int, default=2, help="Max depth (default 2)")
    ap.add_argument("--out", type=Path, default=Path("config/discovered.yaml"))
    ap.add_argument("--max-pages", type=int, default=MAX_PAGES)
    ap.add_argument("--delay", type=float, default=REQUEST_DELAY)
    ap.add_argument(
        "--no-prefix-restrict",
        action="store_true",
        help="Allow anywhere on the seed's domain, not just under its path",
    )
    ap.add_argument(
        "--ignore-robots",
        action="store_true",
        help="Skip robots.txt checks. Use only against sites you control.",
    )
    args = ap.parse_args()

    seeds = list(args.url)
    if args.seeds:
        seeds.extend(load_seeds(args.seeds))
    if not seeds:
        ap.error("Provide --url and/or --seeds")

    result = crawl(
        seeds=seeds,
        max_depth=args.depth,
        restrict_prefix=not args.no_prefix_restrict,
        respect_robots=not args.ignore_robots,
        max_pages=args.max_pages,
        delay=args.delay,
    )

    print_summary(result)
    write_manifest(result, args.out, seeds)
    print(f"\nManifest written to {args.out}")
    print("Review it, set include/effective_fy/topic, then ingest.")


if __name__ == "__main__":
    main()
