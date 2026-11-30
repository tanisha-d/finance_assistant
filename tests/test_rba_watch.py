"""
Offline tests for the RBA watcher. No network.

The sample page text mirrors how the RBA overview page was described when
fetched on 2026-10-15 (rate, effective date, next update). It is NOT a copy of
the live HTML, so a green run here does not prove the live page parses -
run `python -m ingest.rba_watch --dry-run` once against the real site.
"""

import json
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from ingest import rba_watch as rw

MEETINGS = rw.MEETINGS_PATH
NOW = datetime(2026, 10, 15, 3, 0, tzinfo=timezone.utc)


def page(rate="4.60", effective="30 September 2026", nxt="3 November 2026"):
    return f"""<html><body>
      <nav>Cash rate target 99.99 effective 1 January 2000</nav>
      <main><h1>Cash Rate Target</h1>
        <div class="rate">Cash rate target {rate}% Effective {effective}</div>
        <p>Next update: 2.30 pm, {nxt}</p>
        <p>The Board aims for inflation of 2-3 per cent.</p>
      </main><footer>Cash rate target 0.10</footer></body></html>"""


# --- parsing ---------------------------------------------------------------

def test_parses_labelled_layout():
    r = rw.parse_reading(rw.page_text(page()), date(2026, 10, 15))
    assert r.cash_rate_pct == 4.60
    assert r.effective_date == date(2026, 9, 30)
    assert r.next_update_date == date(2026, 11, 3)


def test_parses_sentence_layout():
    text = ("The cash rate target is 4.60 per cent, effective 30 September 2026. "
            "The next update is at 2.30 pm, 3 November 2026.")
    r = rw.parse_reading(text, date(2026, 10, 15))
    assert (r.cash_rate_pct, r.next_update_date) == (4.60, date(2026, 11, 3))


def test_ignores_nav_and_footer_noise():
    r = rw.parse_reading(rw.page_text(page()), date(2026, 10, 15))
    assert r.cash_rate_pct == 4.60          # not 99.99 / 0.10


def test_inflation_target_not_mistaken_for_rate():
    text = ("Inflation target 2-3 per cent. Cash rate target 4.60% effective "
            "30 September 2026. Next update 3 November 2026")
    assert rw.parse_reading(text, date(2026, 10, 15)).cash_rate_pct == 4.60


@pytest.mark.parametrize("text", [
    "nothing useful here",
    "Cash rate target 4.60% effective 30 September 2026",             # no next date
    "Cash rate target 4.60% Next update 3 November 2026",             # no effective
    "Cash rate target 45.00% effective 30 September 2026 Next update 3 November 2026",
])
def test_bad_pages_raise(text):
    with pytest.raises(rw.ParseError):
        rw.parse_reading(text, date(2026, 10, 15))


def test_next_must_follow_effective():
    text = ("Cash rate target 4.60% effective 30 September 2026. "
            "Next update 1 September 2026")
    with pytest.raises(rw.ParseError):
        rw.parse_reading(text, date(2026, 10, 15))


# --- calendar --------------------------------------------------------------

def test_all_decision_days_are_tuesdays():
    # The workflow cron only fires Tue/Wed, so a non-Tuesday date would be missed.
    for d in rw.load_meeting_dates(MEETINGS):
        assert d.weekday() == 1, d


def test_window_logic():
    dates = rw.load_meeting_dates(MEETINGS)
    assert rw.decision_in_window(date(2026, 11, 3), dates) == date(2026, 11, 3)
    assert rw.decision_in_window(date(2026, 11, 4), dates) == date(2026, 11, 3)
    assert rw.decision_in_window(date(2026, 11, 5), dates) is None
    assert rw.decision_in_window(date(2026, 11, 2), dates) is None


def test_infer_decision_date():
    dates = rw.load_meeting_dates(MEETINGS)
    assert rw.infer_decision_date(date(2026, 11, 3), dates) == date(2026, 9, 29)


def test_fy_label():
    assert rw.fy_label(date(2026, 9, 30)) == "2026-27"
    assert rw.fy_label(date(2026, 6, 30)) == "2025-26"
    assert rw.fy_label(date(2026, 7, 1)) == "2026-27"


# --- end-to-end flow (fake page, temp dir) ---------------------------------

def go(tmp_path, today, html, **kw):
    return rw.run(today, get_html=lambda: html, data_dir=tmp_path,
                  meetings_path=MEETINGS, now=NOW, **kw)


def history(tmp_path):
    return rw.read_history(tmp_path)


def test_bootstrap_then_idle(tmp_path, capsys):
    assert go(tmp_path, date(2026, 10, 15), page()) == rw.EXIT_OK
    latest = json.loads((tmp_path / "latest.json").read_text())
    assert latest["cash_rate_pct"] == 4.60
    assert latest["decision_date"] == "2026-09-29"
    assert len(history(tmp_path)) == 1

    # Not a decision day, snapshot exists: must not even call get_html.
    def boom():
        raise AssertionError("should not fetch on a non-decision day")
    assert rw.run(date(2026, 10, 20), get_html=boom, data_dir=tmp_path,
                  meetings_path=MEETINGS, now=NOW) == rw.EXIT_OK
    assert "Nothing to do" in capsys.readouterr().out


def test_decision_day_page_not_updated_yet_then_stale(tmp_path):
    go(tmp_path, date(2026, 10, 15), page())
    old = page()
    assert go(tmp_path, date(2026, 11, 3), old) == rw.EXIT_OK        # wait
    assert len(list((tmp_path / "snapshots").glob("*.json"))) == 1
    assert go(tmp_path, date(2026, 11, 4), old) == rw.EXIT_STALE     # alert


def test_hike_is_recorded_with_change(tmp_path):
    go(tmp_path, date(2026, 10, 15), page())
    new = page(rate="4.85", effective="4 November 2026", nxt="8 December 2026")
    assert go(tmp_path, date(2026, 11, 3), new) == rw.EXIT_OK
    rows = history(tmp_path)
    assert [r["decision_date"] for r in rows] == ["2026-09-29", "2026-11-03"]
    assert rows[1]["change_bp"] == "25"
    assert json.loads((tmp_path / "latest.json").read_text())["cash_rate_pct"] == 4.85
    assert go(tmp_path, date(2026, 11, 3), new) == rw.EXIT_OK        # idempotent
    assert len(history(tmp_path)) == 2


def test_hold_is_recorded_as_a_decision(tmp_path):
    # Same rate, same effective date; only the next-update date rolls forward.
    go(tmp_path, date(2026, 10, 15), page())
    held = page(nxt="8 December 2026")
    assert go(tmp_path, date(2026, 11, 3), held) == rw.EXIT_OK
    rows = history(tmp_path)
    assert rows[-1]["decision_date"] == "2026-11-03"
    assert rows[-1]["change_bp"] == "0"


def test_garbage_page_writes_nothing(tmp_path):
    assert go(tmp_path, date(2026, 10, 15), "<html><body>oops</body></html>") == rw.EXIT_ERROR
    assert not (tmp_path / "latest.json").exists()


def test_dry_run_writes_nothing(tmp_path):
    assert go(tmp_path, date(2026, 10, 15), page(), dry_run=True) == rw.EXIT_OK
    assert not (tmp_path / "latest.json").exists()


# --- indexing helpers ------------------------------------------------------

def test_chunk_text_states_change_and_next_date():
    snap = {"cash_rate_pct": 4.85, "effective_date": "2026-11-04",
            "next_update_date": "2026-12-08", "decision_date": "2026-11-03",
            "observed_on": "2026-11-03"}
    t = rw.build_chunk_text(snap, prior_rate=4.60)
    assert "4.85%" in t and "up 25 basis points from 4.60%" in t
    assert "8 December 2026" in t
    assert "unchanged" in rw.build_chunk_text(snap, prior_rate=4.85)


def test_supersede_previous_keeps_history():
    chromadb = pytest.importorskip("chromadb")
    col = chromadb.EphemeralClient().create_collection("rba_test", embedding_function=None)
    url = "https://example/rba"
    for i, cur in enumerate([True, True]):
        col.add(ids=[f"c{i}"], documents=["x"], embeddings=[[0.1, 0.2 + i]],
                metadatas=[{"url": url, "is_current": cur}])
    col.add(ids=["other"], documents=["y"], embeddings=[[0.3, 0.3]],
            metadatas=[{"url": "https://example/ato", "is_current": True}])

    n = rw.supersede_previous(col, url, keep_ids=["c1"])
    assert n == 1
    got = {i: m["is_current"] for i, m in
           zip(*[col.get(include=["metadatas"])[k] for k in ("ids", "metadatas")])}
    assert got == {"c0": False, "c1": True, "other": True}
    assert col.count() == 3                      # nothing deleted


def test_parses_live_layout_with_effective_date_label():
    # Wording on the live overview page, 2026-11-30.
    text = ("Cash rate target 4.85 % Effective date 4 November 2026 "
            "Next update 2.30 pm, 8 December 2026")
    r = rw.parse_reading(text, date(2026, 11, 30))
    assert (r.cash_rate_pct, r.effective_date, r.next_update_date) == (
        4.85, date(2026, 11, 4), date(2026, 12, 8))
