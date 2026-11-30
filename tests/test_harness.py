from eval.harness import aggregate, by_tag, first_rank, is_scoreable, run, score_question
from eval.smoke import search
from rag.embeddings import HashingEmbeddings
from rag.store import open_collection

U = ["a.com/cap", "a.com/tsb", "b.com/other", "a.com/cap"]
S = ["About the cap", "Balance", "Misc", "Carry forward"]


def test_first_rank():
    assert first_rank([False, True, True]) == 2
    assert first_rank([False, False]) is None


def test_score_any_uses_best_page():
    r = score_question(U, S, ["cap", "tsb"], "any")
    assert r["first_rank"] == 1 and r["all_rank"] is None


def test_score_all_needs_every_page_and_reports_the_worst_rank():
    r = score_question(U, S, ["cap", "tsb"], "all")
    assert r["page_ranks"] == {"cap": 1, "tsb": 2} and r["all_rank"] == 2
    assert score_question(U, S, ["cap", "missing"], "all")["all_rank"] is None


def test_score_not_retrieved():
    r = score_question(U, S, ["zzz"], "any")
    assert r["first_rank"] is None and r["page_ranks"] == {"zzz": None}


def test_section_rank_requires_page_and_section_to_match_together():
    r = score_question(U, S, ["cap"], "any", "carry forward")
    assert r["section_rank"] == 4                       # rank 1 is the right page but wrong section
    assert score_question(U, S, ["cap"], "any", "balance")["section_rank"] is None   # right section, wrong page


def _res(first, tags=("simple",), match="any", all_rank=None):
    return {"first_rank": first, "tags": list(tags), "match": match, "all_rank": all_rank,
            "section_rank": None, "has_section_hint": False}


def test_recall_and_mrr():
    agg = aggregate([_res(1), _res(2), _res(5), _res(None)], [1, 3, 5])
    assert agg["recall@1"] == 0.25 and agg["recall@3"] == 0.5 and agg["recall@5"] == 0.75
    assert agg["mrr"] == round((1 + 0.5 + 0.2 + 0) / 4, 3)


def test_all_at_k_only_counts_multihop():
    agg = aggregate([_res(1, match="all", all_rank=3), _res(1, match="all", all_rank=None), _res(1)], [1, 5])
    assert agg["all@5"] == 0.5 and agg["all@1"] == 0.0


def test_by_tag_groups_and_a_question_can_be_in_two():
    out = by_tag([_res(1, ("simple", "freshness")), _res(None, ("simple",))], [1])
    assert out["simple"]["n"] == 2 and out["freshness"]["n"] == 1 and out["freshness"]["recall@1"] == 1.0


def test_is_scoreable_needs_status_and_expected_pages():
    assert is_scoreable({"scoreable": "yes", "expected_url_contains": "x"})
    assert is_scoreable({"scoreable": "partial (RBA half missing)", "expected_url_contains": "x"})
    assert not is_scoreable({"scoreable": "no (refuse)", "expected_url_contains": ""})
    assert not is_scoreable({"scoreable": "yes", "expected_url_contains": ""})


def test_run_skips_unscoreable_instead_of_failing_them():
    rows = [{"id": "Q1", "question": "q", "tags": ["simple"], "scoreable": "yes", "match": "any",
             "expected_url_contains": "a.com/cap", "source_section_hint": ""},
            {"id": "Q2", "question": "r", "tags": ["x"], "scoreable": "no (RBA not ingested)", "match": "any",
             "expected_url_contains": "", "source_section_hint": ""}]
    fake = lambda q, k: [("d", {"url": "https://a.com/cap", "section": "s"}, 0.2)]
    scored, skipped = run(rows, fake, [1])
    assert [s["id"] for s in scored] == ["Q1"] and scored[0]["first_rank"] == 1
    assert [s["id"] for s in skipped] == ["Q2"]


def test_search_excludes_examples_and_superseded_chunks_by_default(tmp_path):
    emb = HashingEmbeddings()
    coll = open_collection(tmp_path, reset=True)
    docs = ["cap rule", "cap example", "cap old"]
    flags = [(False, True), (True, True), (False, False)]
    coll.add(ids=docs, documents=docs, embeddings=emb.embed_documents(docs),
             metadatas=[{"is_example": e, "is_current": c} for e, c in flags])
    assert [d for d, _, _ in search(coll, emb, "cap", 5)] == ["cap rule"]
    assert {d for d, _, _ in search(coll, emb, "cap", 5, include_examples=True)} == {"cap rule", "cap example"}
