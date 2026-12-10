from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

from rag.chain import (DECLINE, DISCLAIMER, NOT_FOUND, build_chain, check, cited_numbers, normalise,
                       unsupported_figures, Source)

META = {"source": "ATO", "title": "Concessional contributions cap", "section": "Cap amount",
        "url": "https://www.ato.gov.au/cap", "effective_fy": "2026-27", "fy_source": "page_text",
        "retrieved_on": "2026-11-30", "effective_date": "2026-07-02", "page": 0}
TEXT = "From 1 July 2026 the concessional contributions cap is $32,500. Contributions are taxed at 15%."
QUESTION = "What is the concessional cap?"


def search(hits=((TEXT, META, 0.2),)):
    return lambda q, k: list(hits)[:k]


def ask(reply, question=QUESTION, hits=((TEXT, META, 0.2),)):
    return build_chain(search(hits), FakeListChatModel(responses=[reply])).invoke(question)


def test_cited_answer_is_shown_with_source_fy_and_disclaimer():
    a = ask("The cap is $32,500 for 2026-27 [1].")
    assert a.status == "answered" and not a.problems
    out = a.render()
    assert "$32,500" in out and "FY 2026-27" in out and META["url"] in out and DISCLAIMER in out


def test_prompt_carries_sources_question_and_year():
    seen = []

    def model(prompt):
        seen.extend(m.content for m in prompt.to_messages())
        return "The cap is $32,500 [1]."

    build_chain(search(), RunnableLambda(model)).invoke(QUESTION)
    assert "Never add figures" in seen[0]
    assert TEXT in seen[1] and QUESTION in seen[1] and "[1] ATO" in seen[1] and "FY 2026-27" in seen[1]


def test_nothing_relevant_never_calls_the_model():
    def model(prompt):
        raise AssertionError("model must not be called")

    for hits in ((), ((TEXT, META, 0.9),)):
        a = build_chain(search(hits), RunnableLambda(model)).invoke("banana bread?")
        assert a.status == "not_found" and a.text == NOT_FOUND and not a.cited


def test_uncited_or_wrongly_cited_answers_are_withheld():
    for reply in ("The cap is $32,500.", "The cap is $32,500 [7].", "The cap is $32,500 [1][7]."):
        a = ask(reply)
        assert a.status == "withheld" and "$32,500" not in a.text and a.problems


def test_figures_from_memory_or_model_arithmetic_are_withheld():
    for reply in ("The cap is $30,000 [1].", "You would save $1,650 [1].", "Tax is 17% [1]."):
        a = ask(reply)
        assert a.status == "withheld", reply
        assert a.raw == reply and "figures not found" in a.problems[0]


def test_figure_formats_that_match_the_source_or_question_pass():
    assert not unsupported_figures("$32,500, $32.5k, 15 per cent and 15.0%", [TEXT])
    assert not unsupported_figures("on $95k", ["I earn $95,000"])
    assert not unsupported_figures("4.35% in 2026", ["Cash rate | 4.35"])
    assert unsupported_figures("$32,000", [TEXT]) == ["$32,000"]


def test_not_found_and_decline_replies():
    a = ask(f"{NOT_FOUND} The cap is probably $99,000.")
    assert a.status == "not_found" and a.text == NOT_FOUND
    a = ask(f"{DECLINE} Switch to Fund X.")
    assert a.status == "declined" and a.text == DECLINE
    a = ask(f"{DECLINE} Contributions are taxed at 15% [1].")
    assert a.status == "declined" and a.cited and "15%" in a.text


def test_model_punctuation_is_normalised():
    assert cited_numbers(normalise("cap【" "1†L3-L5】 and [1, 2]")) == [1, 2]
    a = check(QUESTION, "The cap is $32,500 in 2026‑27 【1】.", [Source(1, TEXT, META, 0.2)])
    assert a.status == "answered" and "2026-27" in a.text


def test_year_basis_is_labelled_when_page_states_no_year():
    s = Source(1, TEXT, {**META, "fy_source": "retrieved"}, 0.2)
    assert "current when fetched 2026-11-30" in s.citation


def test_old_rate_presented_as_current_is_withheld():
    now = ("Cash rate target > Current cash rate\nThe current cash rate is 4.85%.",
           {**META, "section": "Current cash rate"}, None)
    old = ("Effective Date: 6 Oct 1993 | Cash rate target %: 4.75", {**META, "section": ""}, 0.3)
    question = "What is the cash rate?"

    wrong = ask("The current cash-rate target is 4.75 % [2].", question, hits=(now, old))
    assert wrong.status == "withheld" and "RBA snapshot" in wrong.problems[0]
    assert ask("The cash rate is 4.75% [1].", question, hits=(old,)).status == "withheld"   # no snapshot at all
    assert ask("The current cash rate is 4.85% [1].", question, hits=(now, old)).status == "answered"
    assert ask("In October 1993 the cash rate target was 4.75% [2].", question, hits=(now, old)).status == "answered"
