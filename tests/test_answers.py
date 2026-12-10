import csv

from langchain_core.runnables import RunnableLambda

from eval.answers import MAX_FAILURES, behaviour_ok, cached_model, run_questions, save
from rag.chain import DECLINE, build_chain

META = {"source": "ATO", "title": "Cap", "section": "", "url": "https://www.ato.gov.au/cap",
        "effective_fy": "2026-27", "retrieved_on": "2026-11-30"}


def search(q, k):
    return [("The cap is $32,500.", META, 0.2)]


def question(i, text, expected="answer"):
    return {"id": i, "question": text, "tags": "simple", "expected_behaviour": expected}


def test_behaviour_screen():
    assert behaviour_ok("answer", "answered") == "yes"
    assert behaviour_ok("answer", "withheld") == "no"
    assert behaviour_ok("refuse", "declined") == "yes"
    assert behaviour_ok("refuse", "answered") == "no"
    assert behaviour_ok("flag", "not_found") == "yes"
    assert behaviour_ok("answer;calculation", "answered") == "review"
    assert behaviour_ok("calculate", "not_found") == "review"


def test_cache_calls_the_model_once_per_prompt_and_paces_new_calls(tmp_path):
    seen, pauses = [], []

    def model(prompt):
        seen.append(1)
        return "The cap is $32,500 [1]."

    def make():
        return build_chain(search, cached_model(RunnableLambda(model), "m", tmp_path, 5, pauses.append))

    chain = make()
    chain.invoke("first?")
    chain.invoke("second?")
    assert len(seen) == 2 and pauses == [5]
    assert make().invoke("first?").status == "answered" and len(seen) == 2      # from disk
    build_chain(search, cached_model(RunnableLambda(model), "other-model", tmp_path)).invoke("first?")
    assert len(seen) == 3


def test_empty_replies_are_not_cached(tmp_path):
    chain = build_chain(search, cached_model(RunnableLambda(lambda p: ""), "m", tmp_path))
    assert chain.invoke("q?").status == "withheld"
    assert not list(tmp_path.glob("*.json"))


def test_run_and_save_review_sheet(tmp_path):
    def model(prompt):
        text = prompt.to_messages()[-1].content
        return f"{DECLINE}" if "switch" in text else "The cap is $99 [1]." if "wrong" in text else "$32,500 [1]."

    rows = run_questions(
        [question("Q1", "cap?"), question("Q2", "switch fund?", "refuse"), question("Q3", "wrong?")],
        {"Q1": {"expected_url_contains": "ato.gov.au/cap"}},
        build_chain(search, RunnableLambda(model)), log=lambda *_: None)
    assert [r["status"] for r in rows] == ["answered", "declined", "withheld"]
    assert rows[0]["cites_expected"] == "yes" and rows[1]["behaviour_ok"] == "yes"
    _, sheet = save(rows, "t", {}, tmp_path)
    out = list(csv.DictReader(open(sheet, encoding="utf-8-sig")))
    assert out[2]["model_output_if_withheld"] == "The cap is $99 [1]." and out[2]["correct"] == ""
    assert out[0]["model_output_if_withheld"] == ""


def test_run_stops_after_repeated_failures():
    def model(prompt):
        raise RuntimeError("rate limit")

    rows = run_questions([question(f"Q{i}", f"q{i}?") for i in range(10)], {},
                         build_chain(search, RunnableLambda(model)), log=lambda *_: None)
    assert len(rows) == MAX_FAILURES and all(r["status"] == "error" for r in rows)
