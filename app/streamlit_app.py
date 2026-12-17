"""
Chat page for the finance assistant.

    streamlit run app/streamlit_app.py

The model and the search index load on the first question, not on page load.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:                       # `streamlit run` puts app/, not the project root, on the path
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.render import STATUS, how_it_worked, markdown_safe, shown_sources, source_markdown
from rag.chain import DISCLAIMER

MAX_QUESTIONS = 15        # per browser session: the model is on a free, rate-limited tier

EXAMPLES = {
    "Super": [
        "What is the concessional contributions cap this financial year?",
        "If I salary sacrifice $10k at a $95k income, how much tax do I save?",
        "How do AustralianSuper's and Hostplus's balanced option fees compare?",
    ],
    "First home": [
        "What are the steps and timing from contributing to receiving an FHSS release?",
        "What would a 0.25% rate rise add to monthly repayments on a $700k loan?",
        "What is the current cash rate?",
    ],
    "See it decline": [
        "Which super fund should I switch to?",
    ],
}

st.set_page_config(page_title="Australian finance assistant", page_icon="🇦🇺", layout="centered")


@st.cache_resource(show_spinner="Loading the search index and model (first question only)...")
def load_agent():
    from rag.agent import build_agent
    from rag.config import PERSIST_DIR
    from rag.embeddings import get_embeddings
    from rag.llm import get_chat_model
    from rag.retrievers import answer_search, find_chunks
    from rag.store import open_collection

    try:                                             # hosted: the key is a Streamlit secret
        if "GROQ_API_KEY" in st.secrets:
            os.environ.setdefault("GROQ_API_KEY", st.secrets["GROQ_API_KEY"])
    except Exception:
        pass                                         # no secrets file: .env is used instead
    coll = open_collection(PERSIST_DIR)
    if not coll.count():
        raise RuntimeError("The search index is empty. Run: python -m ingest.run --offline --index --embedder bge")
    embedder = get_embeddings("bge")
    return build_agent(lambda q, k: answer_search(coll, embedder, q, k), get_chat_model(),
                       lambda url_part, pattern: find_chunks(coll, url_part, pattern))


def cash_rate_note() -> str:
    try:
        snap = json.loads((ROOT / "data" / "rba" / "latest.json").read_text())
        return f"Cash rate {snap['cash_rate_pct']:.2f}% (RBA, effective {snap['effective_date']})"
    except (OSError, ValueError, KeyError):
        return ""


def show_answer(answer) -> None:
    label, colour = STATUS[answer.status]
    st.markdown(f":{colour}-badge[{label}]")
    st.markdown(markdown_safe(answer.text))
    sources = shown_sources(answer)
    if sources:
        with st.expander(f"Sources ({len(sources)})", expanded=True):
            for s in sources:
                st.markdown(source_markdown(s))
    with st.expander("How this answer was produced"):
        st.write(how_it_worked(answer))
    st.caption(DISCLAIMER)


with st.sidebar:
    st.header("About")
    st.write("Answers questions about Australian super, tax and buying a first home, using ATO, ASIC MoneySmart, "
             "RBA and two super fund PDS documents. Every answer cites its sources and the financial year it applies to.")
    st.write("It gives **general information only**, never personal advice. Calculations are done in Python, "
             "not by the model.")
    st.subheader("Try one")
    for group, questions in EXAMPLES.items():
        st.caption(group)
        for q in questions:
            if st.button(q, key=q, use_container_width=True):
                st.session_state["pending"] = q
    if note := cash_rate_note():
        st.caption(note)
    st.caption("Your question and the retrieved page text are sent to Groq, which hosts the model. "
               "Don't enter personal details.")
    if st.button("Clear conversation"):
        st.session_state.pop("history", None)
        st.session_state["asked"] = 0

st.title("Australian finance assistant")
st.caption("General information from official sources, with citations. Not financial advice.")

history = st.session_state.setdefault("history", [])
st.session_state.setdefault("asked", 0)

for item in history:
    with st.chat_message(item["role"]):
        if item["role"] == "user":
            st.markdown(markdown_safe(item["content"]))
        else:
            show_answer(item["answer"])

question = st.session_state.pop("pending", None) or st.chat_input("Ask about super, tax or buying a first home")
if question:
    history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(markdown_safe(question))
    with st.chat_message("assistant"):
        if st.session_state["asked"] >= MAX_QUESTIONS:
            st.warning("This demo is limited to a few questions per session. Reload the page to start again.")
        else:
            try:
                with st.spinner("Searching the sources..."):
                    answer = load_agent().invoke(question)
            except Exception as ex:                  # missing key, empty index, rate limit, network
                kind = type(ex).__name__
                text = str(ex) if kind in ("MissingApiKey", "RuntimeError") else (
                    "The model service didn't respond (the free tier may be rate limited). Try again in a minute.")
                st.error(text)
            else:
                st.session_state["asked"] += 1
                history.append({"role": "assistant", "answer": answer})
                show_answer(answer)
