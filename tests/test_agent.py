from langchain_core.runnables import RunnableLambda

from rag.agent import build_agent, parse_plan, take_turns
from rag.config import MULTIHOP_K, TOP_K


def hit(i, text, dist=0.2):
    meta = {"chunk_id": i, "source": "S", "title": "T", "section": "", "url": f"https://x/{i}",
            "effective_fy": "2026-27", "retrieved_on": "2026-12-10"}
    return (text, meta, dist)


FUNDS = {"A fees": [hit("a1", "Fund A charges 0.47%."), hit("a2", "Fund A text.")],
         "B fees": [hit("b1", "Fund B text."), hit("b2", "Fund B charges 0.83%.")]}


def model(plan_reply, answer_reply):
    def reply(prompt):
        return plan_reply if "You plan searches" in prompt.to_messages()[0].content else answer_reply
    return RunnableLambda(reply)


def test_parse_plan():
    assert parse_plan('{"queries": ["A fees", "B fees"]}', "q") == ["A fees", "B fees"]
    assert parse_plan('```json\n{"queries": ["A", "B", "C", "D", "A"]}\n```', "q") == ["A", "B", "C"]
    for reply in ('{"queries": ["reworded"]}', "no json here", '{"queries": 3}', '{"other": []}', ""):
        assert parse_plan(reply, "the question") == ["the question"], reply


def test_take_turns_interleaves_and_drops_duplicates():
    merged = take_turns([[hit("1", ""), hit("2", ""), hit("3", "")], [hit("4", ""), hit("1", "")]])
    assert [m["chunk_id"] for _, m, _ in merged] == ["1", "4", "2", "3"]


def test_comparison_searches_each_subject_and_cites_both():
    searched = []

    def search(q, k):
        searched.append((q, k))
        return FUNDS[q]

    agent = build_agent(search, model('{"queries": ["A fees", "B fees"]}', "A is 0.47% [1]. B is 0.83% [4]."))
    a = agent.invoke("How do A and B fees compare?")
    assert searched == [("A fees", MULTIHOP_K), ("B fees", MULTIHOP_K)]
    assert a.status == "answered" and [s.metadata["chunk_id"] for s in a.cited] == ["a1", "b2"]
    assert a.queries == ["A fees", "B fees"]


def test_single_lookup_searches_the_question_as_asked():
    searched = []

    def search(q, k):
        searched.append((q, k))
        return FUNDS["A fees"]

    a = build_agent(search, model('{"queries": ["reworded"]}', "A is 0.47% [1].")).invoke("A fee?")
    assert searched == [("A fee?", TOP_K)] and a.status == "answered"


def test_same_checks_as_the_chain():
    a = build_agent(lambda q, k: FUNDS["A fees"], model("{}", "The difference is 0.36% [1].")).invoke("q?")
    assert a.status == "withheld"
    a = build_agent(lambda q, k: [hit("z", "far", 0.9)], model("{}", "x [1]")).invoke("q?")
    assert a.status == "not_found"
