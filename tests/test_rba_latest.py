"""Offline. Link shapes mirror the RBA listing pages as read on 2026-11-30."""

from datetime import date

import pytest
import yaml

from ingest import rba_latest as rl
from ingest.rba_watch import ParseError

TODAY = date(2026, 11, 30)
DECISIONS = """<a href="/media-releases/2026/mr-26-30.html">3 November 2026</a>
<a href="/media-releases/2026/mr-26-27.html">29 September 2026</a>
<a href="/media-releases/2026/mr-26-31.html">Some other release</a>"""
SMP = """<a href="/publications/smp/2026/aug/">August</a><a href="/publications/smp/2026/nov/">November</a>
<a href="/publications/smp/2026/boxes.html">Boxes</a>"""


def fake(url):
    return DECISIONS if "int-rate-decisions" in url else SMP


def test_discover_picks_newest_releases():
    found = rl.discover(TODAY, fake)
    assert found["decision_statement"].url.endswith("/mr-26-30.html")
    assert found["decision_statement"].published == date(2026, 11, 3)
    assert found["smp_outlook"].url.endswith("/smp/2026/nov/outlook.html")


def test_january_falls_back_to_last_years_listing():
    def get(url):
        if url.endswith("/2027/"):
            raise RuntimeError("404")
        return fake(url)
    assert rl.discover(date(2027, 1, 10), get)["decision_statement"].url.endswith("/mr-26-30.html")


def test_unrecognised_page_is_loud():
    with pytest.raises(ParseError):
        rl.discover(TODAY, lambda url: "<p>redesigned</p>")


def test_update_edits_tagged_entries_only_and_never_goes_backwards():
    text = '''# keep me
pages:
  - url: "https://www.rba.gov.au/cash-rate-target-overview.html"
    section_hint: "Rate"
  - url: "https://www.rba.gov.au/media-releases/2026/mr-26-27.html"
    section_hint: "old"
    effective_fy: "2025-26"
    latest: decision_statement
'''
    found = {"decision_statement": rl.discover(TODAY, fake)["decision_statement"]}
    new, changes = rl.update_sources(text, found)
    entry = yaml.safe_load(new)["pages"][1]
    assert entry["url"].endswith("mr-26-30.html") and entry["effective_fy"] == "2026-27"
    assert entry["section_hint"] == "Decision statement, 3 Nov 2026"
    assert "# keep me" in new and '"Rate"' in new and len(changes) == 1
    older = {"decision_statement": rl.Latest(
        "https://www.rba.gov.au/media-releases/2026/mr-26-19.html", date(2026, 8, 11), "x")}
    assert rl.update_sources(new, older) == (new, [])


def test_real_files_have_every_tag():
    for path in rl.TARGETS:                                # raises if a tag is missing
        rl.update_sources(path.read_text(encoding="utf-8"), rl.discover(TODAY, fake))


def test_mid_year_fetch_failure_does_not_fall_back_to_last_year():
    def get(url):
        if url.endswith("/2026/"):
            raise RuntimeError("timeout")
        return fake(url)
    with pytest.raises(RuntimeError, match="timeout"):
        rl.discover(TODAY, get)
