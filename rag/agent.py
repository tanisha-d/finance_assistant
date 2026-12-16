"""
LangGraph agent (PROJECT.md phase 5): multihop and calculation paths.

    plan  ->  retrieve  ->  write
         \->  calculate

`plan` can instead pick a calculation, which rag/calc.py does in Python.

`plan` asks the model whether the question needs separate lookups (comparing two
funds, say). If so, each gets its own search with more chunks, and the results
are merged, taking turns, so one subject cannot crowd out the other. A question
that needs only one lookup is searched exactly as in the linear chain.

The write step is the linear chain's: same prompt, same code checks. Routing to
a refusal is not built yet.
"""

from __future__ import annotations

import json
import re
from datetime import date
from typing import TypedDict

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda
from langgraph.graph import END, START, StateGraph

from rag.calc import calculate, parse_calculation
from rag.chain import NOT_FOUND, PROMPT, Answer, Source, check, prompt_inputs
from rag.config import MAX_DISTANCE, MAX_SUBQUERIES, MULTIHOP_K, TOP_K

PLAN_SYSTEM = f"""You plan searches over Australian personal finance documents (super, tax, home buying, the cash rate).

If the question needs facts about two or more different things that are likely to be on different pages, such as comparing two funds or two ways of saving, write one search query for each thing. Write each as a complete question, such as "What are the annual fees on <fund>'s balanced option?", that makes sense on its own and names the fund, scheme or product it is about.

Otherwise return the question unchanged as the only query. Most questions need only one.

One exception: if the question asks for a number to be worked out and matches one of these calculations, name it instead of writing queries, and copy its inputs from the question as plain numbers ($95k is 95000, 0.6% is 0.6). Never fill in a number the question does not state.
- marginal_rate (income): the tax rate on a given income
- salary_sacrifice (income, amount): tax saved by salary sacrificing an amount into super
- cap_room (contributed): concessional cap left after an amount already contributed
- repayment_change (loan, rate_rise, and rate and years if stated): change in loan repayments when the interest rate rises
- fee_difference (fee_a, fee_b, years, and balance if stated): effect of two different percentage super fees over time
Reply like this: {{{{"calculation": "salary_sacrifice", "inputs": {{{{"income": 80000, "amount": 5000}}}}}}}}

Do not answer the question. Reply with JSON only. For searches, use at most {MAX_SUBQUERIES} queries: {{{{"queries": ["..."]}}}}"""

PLAN_PROMPT = ChatPromptTemplate.from_messages([("system", PLAN_SYSTEM), ("human", "Question: {question}")])


class State(TypedDict, total=False):
    question: str
    queries: list[str]
    calculation: tuple[str, dict] | None
    sources: list[Source]
    answer: Answer


def parse_plan(reply: str, question: str) -> list[str]:
    """The searches to run. Anything unreadable, or a single query, means: search the question as asked."""
    match = re.search(r"\{.*\}", reply, re.S)
    try:
        queries = json.loads(match.group(0))["queries"] if match else []
        queries = list(dict.fromkeys(q.strip() for q in queries if isinstance(q, str) and q.strip()))
    except (ValueError, KeyError, TypeError):
        queries = []
    return queries[:MAX_SUBQUERIES] if len(queries) > 1 else [question]


def take_turns(results: list[list[tuple]]) -> list[tuple]:
    """Merge ranked hit lists: every list's first hit, then every second, without duplicates."""
    merged, seen = [], set()
    for rank in range(max((len(r) for r in results), default=0)):
        for hits in results:
            if rank < len(hits) and hits[rank][1]["chunk_id"] not in seen:
                seen.add(hits[rank][1]["chunk_id"])
                merged.append(hits[rank])
    return merged


def gather(search_fn, queries: list[str], max_distance: float = MAX_DISTANCE) -> list[Source]:
    if len(queries) == 1:
        hits = search_fn(queries[0], TOP_K)
    else:
        k = MULTIHOP_K if len(queries) == 2 else TOP_K        # keeps the prompt within the free tier's limits
        hits = take_turns([search_fn(q, k) for q in queries])
    hits = [h for h in hits if h[2] is None or h[2] <= max_distance]
    return [Source(i, doc, meta, dist) for i, (doc, meta, dist) in enumerate(hits, 1)]


def build_graph(search_fn, llm, find_fn=None, today: date | None = None):
    """
    search_fn(query, k) -> [(document, metadata, distance)]. llm is any LangChain chat model.
    find_fn(url_part, pattern) looks up the rates the calculator needs (rag.retrievers.find_chunks).
    """
    planner = PLAN_PROMPT | llm | StrOutputParser()
    writer = PROMPT | llm | StrOutputParser()

    def plan(state: State) -> State:
        question = state["question"]
        reply = planner.invoke({"question": question})
        return {"queries": parse_plan(reply, question), "calculation": parse_calculation(reply, question)}

    def run_calculation(state: State) -> State:
        kind, inputs = state["calculation"]
        found = calculate(state["question"], kind, inputs, find_fn or (lambda url, pattern: []), today)
        described = ", ".join(f"{name}={value:g}" for name, value in inputs.items())
        return {"answer": found, "queries": [f"calculation: {kind}({described})"]}

    def retrieve(state: State) -> State:
        return {"sources": gather(search_fn, state["queries"])}

    def answer(state: State) -> State:
        question, sources = state["question"], state["sources"]
        if not sources:
            return {"answer": Answer(question, NOT_FOUND, "not_found")}
        return {"answer": check(question, writer.invoke(prompt_inputs(question, sources)), sources)}

    graph = StateGraph(State)
    graph.add_node("plan", plan)
    graph.add_node("retrieve", retrieve)
    graph.add_node("write", answer)
    graph.add_edge(START, "plan")
    graph.add_node("calculate", run_calculation)
    graph.add_conditional_edges("plan", lambda s: "calculate" if s.get("calculation") else "retrieve",
                                ["calculate", "retrieve"])
    graph.add_edge("calculate", END)
    graph.add_edge("retrieve", "write")
    graph.add_edge("write", END)
    return graph.compile()


def build_agent(search_fn, llm, find_fn=None, today: date | None = None) -> Runnable:
    """Takes a question and returns an Answer, like rag.chain.build_chain. `queries` records the plan."""
    graph = build_graph(search_fn, llm, find_fn, today)

    def run(question: str) -> Answer:
        state = graph.invoke({"question": question})
        state["answer"].queries = state["queries"]
        return state["answer"]

    return RunnableLambda(run)
