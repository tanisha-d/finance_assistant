from datetime import date
from pathlib import Path

from eval.baseline_split import build_recursive_chunks, flatten
from ingest.extract import extract_page
from ingest.run import index_chunks, process_html
from rag.embeddings import HashingEmbeddings
from rag.retrievers import KeywordIndex, fuse, hybrid_search, tokenize, with_current_rate, with_section_tables
from rag.store import open_collection

FIX = Path(__file__).parent / "fixtures"
TODAY = date(2026, 10, 15)
URL = "https://www.ato.gov.au/x/concessional-contributions-cap"
ENTRY = {"url": URL, "effective_fy": "TODO", "topic": "super_contributions", "persona": "Sam"}


def html():
    return (FIX / "ato_concessional_cap.html").read_text(encoding="utf-8")


def test_tokenize_joins_thousands_and_drops_stopwords():
    assert tokenize("What is the cap of $32,500 in 2026-27?") == ["cap", "32500", "2026", "27"]


def test_fuse_rewards_agreement_between_rankings():
    assert fuse([["a", "b", "c"], ["c", "b", "d"]])[:3] == ["c", "b", "a"]
    assert fuse([["a"], []]) == ["a"]


def test_keyword_and_hybrid_search_exclude_examples(tmp_path):
    emb = HashingEmbeddings()
    coll = open_collection(tmp_path / "chroma", name="retr_test", reset=True)
    chunks, _ = process_html(html(), ENTRY, TODAY)
    assert any(c.metadata["is_example"] for c in chunks)
    index_chunks(chunks, emb, coll)
    keywords = KeywordIndex(coll)

    for hits in (keywords.search("concessional contributions cap 32,500", 20),
                 hybrid_search(coll, emb, keywords, "concessional contributions cap 32,500", 20)):
        assert hits and not any(m["is_example"] for _, m, _ in hits)
        ids = [m["chunk_id"] for _, m, _ in hits]
        assert len(ids) == len(set(ids))
    assert "$32,500" in keywords.search("32500", 1)[0][0]
    assert keywords.search("zzzunknownword", 5) == []


def test_recursive_baseline_keeps_headings_and_drops_examples():
    page = extract_page(html(), URL)
    text, starts, sections = flatten(page)
    assert starts == sorted(starts) and len(starts) == len(sections)
    assert "Sam’s" not in text
    heading = next(s for s in sections if s).split(" > ")[0]
    assert heading in text
    chunks = build_recursive_chunks(page, ENTRY, TODAY, title_header=True)
    assert chunks and all(c.text.startswith(page.title + "\n") for c in chunks)
    assert all(not c.metadata["is_example"] and c.metadata["url"] == URL for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)
    assert max(len(c.text) for c in build_recursive_chunks(page, ENTRY, TODAY)) <= 800


def test_pdf_section_tables_come_with_any_part_of_the_section(tmp_path):
    coll = open_collection(tmp_path / "chroma", name="tables_test", reset=True)

    def meta(i, section="Fees", kind="table", page=8):
        return {"chunk_id": f"c{i}", "chunk_index": i, "url": "u.pdf", "page": page, "section": section,
                "content_type": kind, "is_current": True, "is_example": False}

    docs = ["Admin | $1", "Investment | 0.47%", "footnotes to the fee table", "another section's table"]
    metas = [meta(0), meta(1, page=9), meta(2, kind="text", page=9), meta(3, section="Insurance")]
    coll.add(ids=[m["chunk_id"] for m in metas], documents=docs, metadatas=metas,
             embeddings=HashingEmbeddings().embed_documents(docs))

    def ids(*hits):
        return [m["chunk_id"] for _, m, _ in with_section_tables(coll, list(hits))]

    assert ids((docs[2], metas[2], 0.2)) == ["c0", "c1", "c2"]          # footnotes bring the table
    assert ids((docs[1], metas[1], 0.2), (docs[0], metas[0], 0.4)) == ["c0", "c1"]
    web = {**meta(2, kind="text"), "page": 0}
    assert with_section_tables(coll, [(docs[2], web, 0.2)]) == [(docs[2], web, 0.2)]


def test_rate_questions_get_the_current_snapshot_first(tmp_path):
    coll = open_collection(tmp_path / "chroma", name="rate_test", reset=True)
    docs = ["The current cash rate is 4.85%.", "An old rate was 4.60%.", "history row"]
    metas = [{"chunk_id": "now", "section": "Current cash rate", "is_current": True},
             {"chunk_id": "old", "section": "Current cash rate", "is_current": False},
             {"chunk_id": "hist", "section": "", "is_current": True}]
    coll.add(ids=[m["chunk_id"] for m in metas], documents=docs, metadatas=metas,
             embeddings=HashingEmbeddings().embed_documents(docs))
    hits = [(docs[2], metas[2], 0.3)]

    for question in ("Do rate changes affect how much I can borrow?", "How has the cash rate moved?"):
        assert [m["chunk_id"] for _, m, _ in with_current_rate(coll, question, hits)] == ["now", "hist"]
    assert with_current_rate(coll, "What is the concessional contributions cap?", hits) == hits
