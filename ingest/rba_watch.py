"""
Watch the RBA cash rate page and snapshot it after each Board decision.

    https://www.rba.gov.au/cash-rate-target-overview.html

How it runs
-----------
A scheduler (see .github/workflows/rba_watch.yml) wakes this script on
Tuesdays and Wednesdays. The script only fetches the page when today (Sydney
time) is a decision day from config/rba_meetings.yaml, or the day after. On
any other day it exits immediately without touching the network.

On a decision day:
  1. Fetch the page (identifying User-Agent, robots.txt honoured).
  2. Parse cash rate, effective date, and the next scheduled update.
  3. If the page has not rolled forward yet, wait (same day) or fail loudly
     (next day) so a missed update does not go unnoticed.
  4. Compare a fingerprint of the parsed fields with the last snapshot; if
     unchanged, do nothing.
  5. Otherwise write a snapshot, update latest.json, and append the decision
     to the history CSV.

Indexing into Chroma is a separate, optional step (--index) so the scheduled
job stays lightweight: no torch, no embedding model, just requests + bs4.
Superseded rate chunks are kept but flagged is_current=False, so retrieval
can filter to the current rate without losing history.

Exit codes: 0 ok / nothing to do, 1 error, 3 page not updated after the
decision day (the scheduler should surface this as a failure).

Usage
-----
    python -m ingest.rba_watch                  # normal scheduled run
    python -m ingest.rba_watch --dry-run        # fetch + parse, write nothing
    python -m ingest.rba_watch --force          # ignore the decision-day gate
    python -m ingest.rba_watch --html-file saved_page.html --dry-run
    python -m ingest.rba_watch --index          # also upsert latest into Chroma
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser
from zoneinfo import ZoneInfo

from rag.fy import fy_label

import requests
import yaml
from bs4 import BeautifulSoup

URL = "https://www.rba.gov.au/cash-rate-target-overview.html"
USER_AGENT = "au-finance-rag/0.1 (portfolio project; contact: you@example.com)"
SYDNEY = ZoneInfo("Australia/Sydney")

ROOT = Path(__file__).resolve().parent.parent
MEETINGS_PATH = ROOT / "config" / "rba_meetings.yaml"
DATA_DIR = ROOT / "data" / "rba"

GRACE_DAYS = 1          # keep trying the day after a decision
EXIT_OK, EXIT_ERROR, EXIT_STALE = 0, 1, 3

HISTORY_FIELDS = [
    "decision_date", "cash_rate_pct", "rate_effective_date",
    "change_bp", "observed_on",
]


# --- Parsing ----------------------------------------------------------------

class ParseError(RuntimeError):
    pass


@dataclass
class Reading:
    cash_rate_pct: float
    effective_date: date
    next_update_date: date


MONTHS = ("January|February|March|April|May|June|July|August|September|"
          "October|November|December")
DATE = rf"(\d{{1,2}}\s+(?:{MONTHS})\s+\d{{4}})"

# Two decimals matches how the RBA prints the rate (4.60, 3.85) and keeps
# inflation-target text such as "2-3 per cent" from being mistaken for it.
RATE_RE = re.compile(r"cash\s+rate\s+target[^0-9]{0,80}?(\d{1,2}\.\d{2})", re.I)
EFFECTIVE_RE = re.compile(rf"effective(?:\s+(?:from|date))?\s*:?\s*{DATE}", re.I)
NEXT_RE = re.compile(
    rf"next\s+(?:update|decision|announcement|(?:board\s+|policy\s+)?meeting)\b"
    rf"[^0-9]{{0,40}}?"
    rf"(?:\d{{1,2}}[.:]\d{{2}}\s*[ap]m,?\s*(?:\(?[A-Z]{{3,4}}\)?,?\s*)?(?:on\s+)?)?"
    rf"{DATE}",
    re.I,
)


def _to_date(text: str) -> date:
    return datetime.strptime(" ".join(text.split()), "%d %B %Y").date()


def page_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
        tag.decompose()
    node = soup.find("main") or soup.body or soup
    return " ".join(node.get_text(" ", strip=True).split())


def parse_reading(text: str, today: date) -> Reading:
    """Extract the three fields, or raise ParseError with context."""
    rate_match = None
    for m in RATE_RE.finditer(text):
        if 0 < float(m.group(1)) < 20:
            rate_match = m
            break
    if rate_match is None:
        raise ParseError(f"cash rate not found. Page text starts: {text[:600]!r}")

    eff = (EFFECTIVE_RE.search(text, rate_match.end(), rate_match.end() + 300)
           or EFFECTIVE_RE.search(text))
    if eff is None:
        raise ParseError(f"effective date not found. Page text starts: {text[:600]!r}")

    nxt = NEXT_RE.search(text)
    if nxt is None:
        raise ParseError(f"next update date not found. Page text starts: {text[:600]!r}")

    reading = Reading(
        cash_rate_pct=float(rate_match.group(1)),
        effective_date=_to_date(eff.group(1)),
        next_update_date=_to_date(nxt.group(1)),
    )
    validate(reading, today)
    return reading


def validate(r: Reading, today: date) -> None:
    """Fail loudly on implausible values rather than snapshotting garbage."""
    if not 0 < r.cash_rate_pct < 20:
        raise ParseError(f"implausible cash rate {r.cash_rate_pct}")
    if (r.effective_date - today).days > 2:   # effective date is the day after a decision
        raise ParseError(f"effective date {r.effective_date} is in the future")
    if r.next_update_date <= r.effective_date:
        raise ParseError(
            f"next update {r.next_update_date} is not after effective "
            f"{r.effective_date}"
        )
    if (r.next_update_date - today).days > 120:
        raise ParseError(f"next update {r.next_update_date} is over 120 days away")


def fingerprint(r: Reading) -> str:
    # Parsed fields only. Hashing raw HTML would fire on cookie banners and
    # session noise. next_update is included so a HOLD (same rate, same
    # effective date, new next date) still registers as a new decision.
    key = f"{r.cash_rate_pct:.2f}|{r.effective_date}|{r.next_update_date}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


# --- Calendar ---------------------------------------------------------------

def load_meeting_dates(path: Path = MEETINGS_PATH) -> set[date]:
    data = yaml.safe_load(path.read_text())
    out = set()
    for d in data["decision_dates"]:
        out.add(d if isinstance(d, date) else date.fromisoformat(str(d)))
    return out


def decision_in_window(today: date, dates: set[date], grace: int = GRACE_DAYS) -> date | None:
    for d in sorted(dates):
        if 0 <= (today - d).days <= grace:
            return d
    return None


def infer_decision_date(next_update: date, dates: set[date]) -> date | None:
    """The decision just taken is the latest meeting before the page's next one."""
    earlier = [d for d in dates if d < next_update]
    return max(earlier) if earlier else None


# --- Fetching ---------------------------------------------------------------

def robots_allows(session: requests.Session, url: str) -> bool:
    # Fetched with our own UA via requests: urllib's RobotFileParser.read()
    # treats a 403 from its default UA as "disallow everything".
    p = urlparse(url)
    try:
        r = session.get(f"{p.scheme}://{p.netloc}/robots.txt", timeout=20)
    except requests.RequestException:
        return True
    if r.status_code != 200:
        return True
    rp = RobotFileParser()
    rp.parse(r.text.splitlines())
    return rp.can_fetch(USER_AGENT, url)


def fetch_html(url: str = URL, attempts: int = 3) -> str:
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    if not robots_allows(session, url):
        raise RuntimeError(f"robots.txt disallows fetching {url}")
    last: Exception | None = None
    for i in range(attempts):
        try:
            resp = session.get(url, timeout=30)
            resp.raise_for_status()
            return resp.text
        except requests.RequestException as exc:
            last = exc
            time.sleep(2 ** i)
    raise RuntimeError(f"fetch failed after {attempts} attempts: {last}")


# --- Storage ----------------------------------------------------------------

def load_latest(data_dir: Path) -> dict | None:
    p = data_dir / "latest.json"
    return json.loads(p.read_text()) if p.exists() else None


def read_history(data_dir: Path) -> list[dict]:
    p = data_dir / "cash_rate_history.csv"
    if not p.exists():
        return []
    with p.open(newline="") as f:
        return sorted(csv.DictReader(f), key=lambda r: r["decision_date"])


def append_history(data_dir: Path, row: dict) -> None:
    p = data_dir / "cash_rate_history.csv"
    new = not p.exists()
    with p.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def write_snapshot(data_dir: Path, snap: dict) -> Path:
    (data_dir / "snapshots").mkdir(parents=True, exist_ok=True)
    name = f"{snap['effective_date']}_{snap['fingerprint']}.json"
    path = data_dir / "snapshots" / name
    path.write_text(json.dumps(snap, indent=2) + "\n")
    (data_dir / "latest.json").write_text(json.dumps(snap, indent=2) + "\n")
    return path


# --- Main flow --------------------------------------------------------------

def run(
    today: date,
    *,
    get_html: Callable[[], str] = fetch_html,
    data_dir: Path = DATA_DIR,
    meetings_path: Path = MEETINGS_PATH,
    force: bool = False,
    dry_run: bool = False,
    now: datetime | None = None,
) -> int:
    now = now or datetime.now(timezone.utc)
    latest = load_latest(data_dir)

    dates = load_meeting_dates(meetings_path)
    if latest:
        # The page's own "next update" overrides a stale calendar.
        dates.add(date.fromisoformat(latest["next_update_date"]))

    window = decision_in_window(today, dates)
    bootstrap = latest is None
    if window is None and not force and not bootstrap:
        upcoming = min((d for d in dates if d > today), default=None)
        print(f"{today}: not a decision day (next: {upcoming}). Nothing to do.")
        return EXIT_OK

    try:
        text = page_text(get_html())
        reading = parse_reading(text, today)
    except (ParseError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_ERROR

    print(f"Parsed: cash rate {reading.cash_rate_pct:.2f}%, effective "
          f"{reading.effective_date}, next update {reading.next_update_date}")

    if reading.next_update_date not in dates:
        print(f"WARNING: page says next update is {reading.next_update_date}, "
              f"which is not in {meetings_path.name}. Check the calendar.",
              file=sys.stderr)

    # Page still advertising today's meeting as "next" means it has not
    # rolled forward yet.
    if window and not force and reading.next_update_date <= window:
        if today == window:
            print(f"Decision day {window}: page not updated yet. Will retry.")
            return EXIT_OK
        print(f"ERROR: {window} decision still not reflected on the page "
              f"after {(today - window).days} day(s).", file=sys.stderr)
        return EXIT_STALE

    fp = fingerprint(reading)
    if latest and latest["fingerprint"] == fp:
        print("No change since last snapshot.")
        return EXIT_OK

    decision = infer_decision_date(reading.next_update_date, dates)
    snap = {
        "source_url": URL,
        "fetched_at": now.isoformat(timespec="seconds"),
        "observed_on": today.isoformat(),
        "cash_rate_pct": reading.cash_rate_pct,
        "effective_date": reading.effective_date.isoformat(),
        "next_update_date": reading.next_update_date.isoformat(),
        "decision_date": decision.isoformat() if decision else None,
        "fingerprint": fp,
    }

    if dry_run:
        print("Dry run - would write:\n" + json.dumps(snap, indent=2))
        return EXIT_OK

    data_dir.mkdir(parents=True, exist_ok=True)
    history = read_history(data_dir)
    if decision and decision.isoformat() not in {r["decision_date"] for r in history}:
        prior = history[-1] if history else None
        change = (round((reading.cash_rate_pct - float(prior["cash_rate_pct"])) * 100)
                  if prior else "")
        append_history(data_dir, {
            "decision_date": decision.isoformat(),
            "cash_rate_pct": f"{reading.cash_rate_pct:.2f}",
            "rate_effective_date": snap["effective_date"],
            "change_bp": change,
            "observed_on": snap["observed_on"],
        })

    path = write_snapshot(data_dir, snap)
    print(f"Wrote snapshot {path.name}")
    return EXIT_OK


# --- Optional: index into Chroma -------------------------------------------

def build_chunk_text(snap: dict, prior_rate: float | None) -> str:
    rate = snap["cash_rate_pct"]
    eff = date.fromisoformat(snap["effective_date"])
    nxt = date.fromisoformat(snap["next_update_date"])
    # Leads with the words people ask with. Without them this chunk ranked 28th for
    # "What is the current cash rate?", behind years-old rows of the history table.
    # Only is_current chunks are retrieved, so superseded text never claims to be current.
    text = (f"Cash rate target > Current cash rate\nThe current cash rate is {rate:.2f}%. "
            f"RBA cash rate target: {rate:.2f}% per annum, effective "
            f"{eff.day} {eff:%B %Y}. ")
    if snap.get("decision_date"):
        dd = date.fromisoformat(snap["decision_date"])
        text += (f"This follows the Monetary Policy Board decision announced "
                 f"on {dd.day} {dd:%B %Y}")
        if prior_rate is not None:
            bp = round((rate - prior_rate) * 100)
            text += (", which left the rate unchanged" if bp == 0 else
                     f", which moved the rate {'up' if bp > 0 else 'down'} "
                     f"{abs(bp)} basis points from {prior_rate:.2f}%")
        text += ". "
    text += (f"The next Monetary Policy Board decision is due on "
             f"{nxt.day} {nxt:%B %Y} at 2.30 pm Sydney time. "
             f"Retrieved from the RBA on {snap['observed_on']}.")
    return text


def supersede_previous(collection, url: str, keep_ids: list[str]) -> int:
    """Flag older chunks from this URL is_current=False. Nothing is deleted."""
    got = collection.get(
        where={"$and": [{"url": url}, {"is_current": True}]},
        include=["metadatas"],
    )
    ids, metas = [], []
    for cid, meta in zip(got["ids"], got["metadatas"]):
        if cid not in keep_ids:
            ids.append(cid)
            metas.append({**meta, "is_current": False})
    if ids:
        collection.update(ids=ids, metadatas=metas)
    return len(ids)


def index_latest(data_dir: Path = DATA_DIR, embedder: str = "bge", persist_dir: Path | None = None) -> None:
    from rag.config import PERSIST_DIR, ChunkMetadata, make_chunk_id
    from rag.embeddings import get_embeddings
    from rag.store import open_collection

    snap = load_latest(data_dir)
    if snap is None:
        raise RuntimeError("no latest.json - run the watcher first")

    history = read_history(data_dir)
    prior = [r for r in history if r["decision_date"] < (snap["decision_date"] or "9999")]
    prior_rate = float(prior[-1]["cash_rate_pct"]) if prior else None

    cid = make_chunk_id(snap["source_url"], f"cash-rate-{snap['effective_date']}", 0)
    text = build_chunk_text(snap, prior_rate)
    meta = ChunkMetadata(
        chunk_id=cid, source="RBA", url=snap["source_url"], section="Current cash rate",
        doc_type="central_bank", topic="monetary_policy",
        effective_fy=fy_label(date.fromisoformat(snap["effective_date"])),
        retrieved_on=snap["observed_on"], title="Cash rate target", fy_source="page_text",
        effective_date=snap["effective_date"], is_current=True,
    ).to_dict()
    coll = open_collection(persist_dir or PERSIST_DIR)
    coll.upsert(ids=[cid], documents=[text], metadatas=[meta],
                embeddings=get_embeddings(embedder).embed_documents([text]))
    n = supersede_previous(coll, snap["source_url"], [cid])
    print(f"Indexed {cid}; superseded {n} earlier chunk(s).")


# --- CLI --------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--force", action="store_true", help="ignore the decision-day gate")
    ap.add_argument("--dry-run", action="store_true", help="fetch and parse, write nothing")
    ap.add_argument("--index", action="store_true", help="upsert latest snapshot into Chroma")
    ap.add_argument("--today", type=date.fromisoformat, help="override today (YYYY-MM-DD), for testing")
    ap.add_argument("--html-file", type=Path, help="parse a saved page instead of fetching")
    args = ap.parse_args()

    today = args.today or datetime.now(SYDNEY).date()
    get_html = (lambda: args.html_file.read_text()) if args.html_file else fetch_html

    code = run(today, get_html=get_html, force=args.force, dry_run=args.dry_run)
    if code == EXIT_OK and args.index and not args.dry_run:
        index_latest()
    return code


if __name__ == "__main__":
    sys.exit(main())
