"""
Point config/sources.yaml and discovered_rba.yaml at the latest RBA decision statement and Statement on
Monetary Policy (SMP).

    python -m ingest.rba_latest --dry-run --force   # show what would change
    python -m ingest.rba_latest                     # decision-day gated, like rba_watch

The cash rate pages have stable URLs; these two get a new URL every release. Both
are read from the RBA's own listing pages. Only entries tagged `latest: <key>` in
those files are edited, line by line, so comments survive. Nothing moves
backwards, and a listing with no recognisable links fails loudly.

This updates URLs only. Run ingest.run to fetch and index the new pages.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from datetime import date, datetime
from typing import Callable

from bs4 import BeautifulSoup

from ingest import rba_watch as rw
from rag.config import CONFIG_PATH
from rag.fy import fy_label

BASE = "https://www.rba.gov.au"
DECISIONS = BASE + "/monetary-policy/int-rate-decisions/{year}/"
SMP_INDEX = BASE + "/publications/smp/"
TARGETS = (CONFIG_PATH, CONFIG_PATH.parent / "discovered_rba.yaml")

_STATEMENT = re.compile(r"^/media-releases/\d{4}/mr-\d{2}-\d+\.html$")
_SMP = re.compile(r"^/publications/smp/(\d{4})/(feb|may|aug|nov)/$")
_MONTH = {"feb": 2, "may": 5, "aug": 8, "nov": 11}


@dataclass
class Latest:
    url: str
    published: date          # SMP: first of the issue month
    section_hint: str


def _links(html: str):
    for a in BeautifulSoup(html, "html.parser").find_all("a", href=True):
        yield a["href"].removeprefix(BASE), " ".join(a.get_text(" ").split())


def latest_decision(html: str, today: date) -> Latest | None:
    """Newest statement on a decisions listing; the anchor text is its date."""
    found = []
    for href, text in _links(html):
        if not _STATEMENT.match(href):
            continue
        try:
            d = datetime.strptime(text, "%d %B %Y").date()
        except ValueError:
            continue
        if d <= today:
            found.append((d, href))
    if not found:
        return None
    d, href = max(found)
    return Latest(BASE + href, d, f"Decision statement, {d.day} {d:%b %Y}")


def latest_smp(html: str, today: date) -> dict[str, Latest]:
    found = []
    for href, _ in _links(html):
        m = _SMP.match(href)
        if m:
            d = date(int(m.group(1)), _MONTH[m.group(2)], 1)
            if d <= today:
                found.append((d, href))
    if not found:
        return {}
    d, href = max(found)
    return {f"smp_{part}": Latest(f"{BASE}{href}{part}.html", d,
                                  f"Statement on Monetary Policy, {d:%b %Y}: {part}")
            for part in ("overview", "outlook")}


def discover(today: date, get_html: Callable[[str], str] = rw.fetch_html) -> dict[str, Latest]:
    decision = None
    for year in (today.year, today.year - 1):   # before the first meeting, last year's is the latest
        try:
            decision = latest_decision(get_html(DECISIONS.format(year=year)), today)
        except RuntimeError:
            if year != today.year or today.month > 2:   # only a new year may lack a listing
                raise
        if decision:
            break
    smp = latest_smp(get_html(SMP_INDEX), today)
    if decision is None or not smp:
        raise rw.ParseError("no decision statement or SMP links found (RBA page layout changed?)")
    return {"decision_statement": decision, **smp}


def _order(url: str) -> tuple:
    """Sortable release order taken from the URL itself."""
    if m := re.search(r"/media-releases/(\d{4})/mr-\d{2}-(\d+)", url):
        return int(m.group(1)), int(m.group(2))
    if m := re.search(r"/smp/(\d{4})/(feb|may|aug|nov)/", url):
        return int(m.group(1)), _MONTH[m.group(2)]
    return (0, 0)


def update_sources(text: str, found: dict[str, Latest]) -> tuple[str, list[str]]:
    """Return (new yaml text, change descriptions). Edits only `latest:` tagged entries."""
    lines = text.split("\n")
    changes = []
    for key, new in found.items():
        tag = next((i for i, ln in enumerate(lines)
                    if re.match(rf"\s*latest:\s*{key}\s*$", ln)), None)
        if tag is None:
            raise rw.ParseError(f"no entry tagged 'latest: {key}'")
        start = next(i for i in range(tag, -1, -1) if lines[i].lstrip().startswith("- url:"))
        old = lines[start].split("url:", 1)[1].strip().strip('"')
        if old == new.url or _order(new.url) < _order(old):
            continue
        values = {"url": new.url, "section_hint": new.section_hint, "effective_fy": fy_label(new.published)}
        for i in range(start, len(lines)):
            if i > start and (lines[i].lstrip().startswith("- url:") or not lines[i].strip()):
                break
            if m := re.match(r"(\s*(?:- )?)(url|section_hint|effective_fy):", lines[i]):
                end = "\r" if lines[i].endswith("\r") else ""
                lines[i] = f'{m.group(1)}{m.group(2)}: "{values[m.group(2)]}"{end}'
        changes.append(f"{key}: {old} -> {new.url}")
    return "\n".join(lines), changes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--force", action="store_true", help="ignore the decision-day gate")
    ap.add_argument("--dry-run", action="store_true", help="show changes, write nothing")
    args = ap.parse_args(argv)

    today = datetime.now(rw.SYDNEY).date()
    if not args.force and rw.decision_in_window(today, rw.load_meeting_dates()) is None:
        print(f"{today}: not a decision day. Nothing to do.")
        return rw.EXIT_OK
    try:
        found = discover(today)
        # bytes: keep line endings as they are. All files are computed before any is written.
        updates = [(p, *update_sources(p.read_bytes().decode("utf-8"), found)) for p in TARGETS]
    except (rw.ParseError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return rw.EXIT_ERROR
    for path, new_text, changes in updates:
        for c in changes:
            print(f"{path.name}: {c}")
        if not changes:
            print(f"{path.name} already points at the latest releases.")
        elif not args.dry_run:
            path.write_bytes(new_text.encode("utf-8"))
            print(f"updated {path.name}")
    return rw.EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
