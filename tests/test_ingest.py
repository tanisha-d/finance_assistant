from datetime import date
from pathlib import Path

import pytest

from ingest.chunking import build_chunks, split_long
from ingest.extract import extract_page
from ingest.run import index_chunks, process_html
from rag.embeddings import HashingEmbeddings
from rag.fy import find_fy_mentions, fy_label
from rag.store import open_collection

FIX = Path(__file__).parent / "fixtures"
TODAY = date(2026, 10, 15)
ATO_URL = "https://www.ato.gov.au/x/concessional-contributions-cap"
MS_URL = "https://moneysmart.gov.au/how-super-works/choosing-a-super-fund"


def load(name):
    return (FIX / name).read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def ato():
    return extract_page(load("ato_concessional_cap.html"), ATO_URL)


@pytest.fixture(scope="module")
def ms():
    return extract_page(load("moneysmart_choosing_super_fund.html"), MS_URL)


# --- fy helpers ---

def test_fy_label_boundaries():
    assert fy_label(date(2026, 6, 30)) == "2025-26"
    assert fy_label(date(2026, 7, 1)) == "2026-27"
    assert fy_label(date(2099, 12, 31)) == "2099-00"


def test_find_fy_mentions():
    t = "In 2024–25 and 2025-26. From 1 July 2026 the cap rises. Ends 30 June 2024. Not 2024-05 or 2024–2026."
    assert find_fy_mentions(t) == ["2023-24", "2024-25", "2025-26", "2026-27"]
    assert find_fy_mentions("2026–2027 budget") == ["2026-27"]


# --- extraction: ATO ---

def test_ato_metadata(ato):
    assert ato.title == "Concessional contributions cap"
    assert ato.page_updated == "2026-07-02"
    assert ato.page_code == "QC19749"
    assert ato.breadcrumb.endswith("Caps limits and tax on super contributions")
    assert "..." not in ato.breadcrumb


def test_ato_chrome_removed(ato):
    t = ato.text
    for junk in ("Log in to ATO online services", "Print or Download", "On this page",
                 "Individuals", "Copyright notice", "External Link", "End of example", "QC19749"):
        assert junk not in t, junk
    assert "$32,500" in t


def test_ato_example_flagged(ato):
    ex = [b for b in ato.blocks if b.is_example]
    assert ex and all("Example" in b.path[-2] or "Example" in b.path[-1] or "Example" in " ".join(b.path) for b in ex)
    assert not any("Sam" in b.text for b in ato.blocks if not b.is_example)
    assert any(b.kind == "table" for b in ex)


def test_ato_table_rows_are_self_describing(ato):
    tbl = next(b for b in ato.blocks if b.kind == "table")
    assert tbl.caption.startswith("Table 1")
    assert "Financial year: 2019–20 | General concessional contribution cap: $25,000" in tbl.text


# --- extraction: MoneySmart ---

def test_ms_chrome_removed(ms):
    t = ms.text
    for junk in ("On this page", "Have you been contacted", "Loading questions", "Want the bigger picture",
                 "Last updated", "Menu"):
        assert junk not in t, junk
    assert ms.page_updated == "2026-09-29"


def test_ms_glossary_tooltip_not_inlined(ms):
    t = ms.text
    assert "stapled super fund" in t                       # the term stays in the sentence
    assert "linked to you and follows you between jobs" not in t   # the tooltip body is dropped


def test_ms_case_study_flagged_and_table_header(ms):
    assert any(b.is_example and "Savannah" in b.text for b in ms.blocks)
    tbl = next(b for b in ms.blocks if b.kind == "table")
    assert tbl.text.startswith("What to compare: Investment options | Why it matters:")


def test_missing_root_is_loud():
    with pytest.raises(ValueError):
        extract_page("<html><body><p>hi</p></body></html>", ATO_URL)


def test_rba_publication_date_title_and_noise():
    page = extract_page(load("rba_smp.html"), "https://www.rba.gov.au/publications/smp/2026/nov/overview.html")
    assert page.page_updated == "2026-11-02"
    assert page.title == "Statement on Monetary Policy - November 2026 Overview"
    assert page.text == "Inflation in Australia remains well above target."
    cs = build_chunks(page, {"effective_fy": "2026-27"}, TODAY)
    assert {c.metadata["effective_date"] for c in cs} == {"2026-11-02"}


# --- chunking ---

def test_chunks_never_mix_example_and_rule(ato):
    cs = build_chunks(ato, {"effective_fy": "TODO"}, TODAY)
    for c in cs:
        if c.metadata["is_example"]:
            assert "Sam" in c.text or "Table 1" in c.text or "$97,500" in c.text
        else:
            assert "Sam’s" not in c.text and "Table 1" not in c.text


def test_fy_inference_from_page_text(ato):
    cs = build_chunks(ato, {"effective_fy": "TODO"}, TODAY)
    assert {c.metadata["effective_fy"] for c in cs} == {"2026-27"}
    assert cs[0].metadata["fy_source"] == "page_text"
    cap_chunk = next(c for c in cs if "$32,500" in c.text)
    assert "2026-27" in cap_chunk.metadata["fy_mentions"]


def test_past_only_mentions_are_history_not_currency(ato):
    # The page only names 2026-27 and earlier; fetched in 2027-28 it is current as at
    # the fetch date, and the old year stays visible in fy_mentions.
    cs = build_chunks(ato, {"effective_fy": "TODO"}, date(2027, 10, 1))
    assert {c.metadata["effective_fy"] for c in cs} == {"2027-28"}
    assert cs[0].metadata["fy_source"] == "retrieved"
    assert any("2026-27" in c.metadata["fy_mentions"] for c in cs)


def test_undated_page_is_tagged_current_as_at_fetch_never_na(ms):
    cs = build_chunks(ms, {"effective_fy": "n/a"}, TODAY)
    assert {c.metadata["effective_fy"] for c in cs} == {fy_label(TODAY)}
    assert cs[0].metadata["fy_source"] == "retrieved"
    # the data date is the page's own "Last updated"
    assert {c.metadata["effective_date"] for c in cs} == {ms.page_updated}


def test_manifest_fy_wins(ato):
    cs = build_chunks(ato, {"effective_fy": "2025-26"}, TODAY)
    assert {c.metadata["effective_fy"] for c in cs} == {"2025-26"}
    assert cs[0].metadata["fy_source"] == "manifest"


def test_find_fy_mentions_pre_2000():
    assert find_fy_mentions("1990–91 and 1999–2000") == ["1990-91", "1999-00"]


def test_future_fy_not_used_as_effective(ato):
    cs = build_chunks(ato, {"effective_fy": "TODO"}, date(2025, 10, 1))   # "today" is before the 2026 cap
    assert cs[0].metadata["effective_fy"] == "2025-26"   # "to 30 June 2026" closes 2025-26; 2026-27 is in the future


def test_current_fy_only_policy_drops_history(ato):
    cs = build_chunks(ato, {"effective_fy": "2026-27", "section_policy": "current_fy_only"}, TODAY)
    for c in cs:
        m = c.metadata["fy_mentions"]
        assert not m or "2026-27" in m


def test_colon_lead_stays_with_list(ms):
    cs = build_chunks(ms, {"effective_fy": "n/a"}, TODAY)
    fees = next(c for c in cs if "buy/sell spread" in c.text)
    assert "Keep an eye out for these fee names:" in fees.text


def test_every_chunk_has_header_and_flat_scalar_metadata(ato, ms):
    for page in (ato, ms):
        for c in build_chunks(page, {"effective_fy": "TODO", "topic": "t", "persona": "Sam"}, TODAY):
            assert c.text.startswith(page.title)
            assert all(isinstance(v, (str, int, float, bool)) for v in c.metadata.values())
            assert c.metadata["url"] == page.url


def test_chunk_ids_deterministic_and_unique(ato):
    a = [c.id for c in build_chunks(ato, {}, TODAY)]
    b = [c.id for c in build_chunks(ato, {}, TODAY)]
    assert a == b and len(set(a)) == len(a)


def test_long_paragraph_split_with_overlap():
    sent = "This is a fairly ordinary sentence about super."
    text = " ".join([sent.replace("ordinary", f"ordinary{i}") for i in range(40)])
    parts = split_long(text, 300, 100)
    assert len(parts) > 3 and all(len(p) <= 450 for p in parts)
    assert parts[0].split(". ")[-1] in parts[1]            # overlap carried over


def test_large_table_split_repeats_caption():
    from ingest.extract import Block, Page
    rows = [f"Year: {i} | Rate: {i}%" for i in range(300)]
    blk = Block("table", "Table X\n" + "\n".join(rows), ("Rates",), caption="Table X", rows=rows)
    page = Page(ATO_URL, "ATO", "regulator_guidance", "Rates", "", "", "", "", [blk])
    cs = build_chunks(page, {}, TODAY)
    assert len(cs) > 1 and all("Table X" in c.text for c in cs)
    assert sum(c.text.count("Year:") for c in cs) == 300


# --- full pipeline, offline embeddings ---

def test_pipeline_end_to_end_with_hashing_embedder(tmp_path):
    emb = HashingEmbeddings()
    coll = open_collection(tmp_path / "chroma", name="pipe_test", reset=True)
    all_chunks = []
    for fname, url, entry in [
        ("ato_concessional_cap.html", ATO_URL, {"url": ATO_URL, "effective_fy": "TODO", "topic": "super_contributions", "persona": "Sam"}),
        ("moneysmart_choosing_super_fund.html", MS_URL, {"url": MS_URL, "effective_fy": "n/a", "topic": "super_basics", "persona": "Sam"}),
    ]:
        chunks, info = process_html(load(fname), entry, TODAY)
        assert info["chunks"] > 0 and not info["warnings"], info
        all_chunks += chunks
    n = index_chunks(all_chunks, emb, coll)
    assert n == coll.count() == len(all_chunks)

    # lexical retrieval sanity: the cap question lands on the ATO cap chunk
    res = coll.query(query_embeddings=[emb.embed_query("What is the concessional contributions cap from 1 July 2026?")],
                     n_results=2, include=["documents", "metadatas"])
    assert "$32,500" in res["documents"][0][0]
    assert res["metadatas"][0][0]["is_example"] is False

    # re-indexing replaces by URL: no duplicates, no orphans
    index_chunks(all_chunks, emb, coll)
    assert coll.count() == len(all_chunks)
    index_chunks([c for c in all_chunks if c.metadata["url"] == MS_URL][:3], emb, coll)
    assert coll.count() == len([c for c in all_chunks if c.metadata["url"] == ATO_URL]) + 3
