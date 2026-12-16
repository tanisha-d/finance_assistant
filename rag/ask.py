"""
Ask the RAG chain a question.

    python -m rag.ask "What is the concessional contributions cap this financial year?"
    python -m rag.ask "..." --dry-run      # show retrieval and the prompt; no model, no API key
    python -m rag.ask "..." --debug        # also show retrieved chunks and the raw model output
    python -m rag.ask "..." --agent        # LangGraph agent: splits comparison questions into searches

The question and the retrieved page text are sent to Groq, which hosts the model.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rag.agent import build_agent
from rag.chain import NOT_FOUND, PROMPT, build_chain, prompt_inputs, retrieve
from rag.config import PERSIST_DIR, TOP_K
from rag.embeddings import get_embeddings
from rag.llm import MissingApiKey, get_chat_model
from rag.retrievers import answer_search, find_chunks
from rag.store import open_collection


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=TOP_K)
    ap.add_argument("--model", help="Groq model id (default: ANSWER_MODEL)")
    ap.add_argument("--persist-dir", type=Path, default=PERSIST_DIR)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--agent", action="store_true")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")    # Windows consoles default to cp1252

    coll = open_collection(args.persist_dir)
    if not coll.count():
        print(f"The index at {args.persist_dir} is empty. Run: python -m ingest.run --index --embedder bge",
              file=sys.stderr)
        return 1
    embedder = get_embeddings("bge")

    def search_fn(q, k):
        return answer_search(coll, embedder, q, k)

    def find_fn(url_part, pattern):
        return find_chunks(coll, url_part, pattern)

    def distance(s):
        return "  -  " if s.distance is None else f"{s.distance:.3f}"     # pinned and looked-up chunks have none

    if args.dry_run:
        sources = retrieve(search_fn, args.question, args.k)
        if not sources:
            print(f"{NOT_FOUND} (nothing within the relevance threshold; the model would not be called)")
            return 0
        for message in PROMPT.invoke(prompt_inputs(args.question, sources)).to_messages():
            print(f"===== {message.type} =====\n{message.content}\n")
        print("Distances:", ", ".join(f"[{s.number}] {distance(s)}" for s in sources))
        return 0

    try:
        llm = get_chat_model(args.model)
    except MissingApiKey as ex:
        print(ex, file=sys.stderr)
        return 2
    try:
        runner = build_agent(search_fn, llm, find_fn) if args.agent else build_chain(search_fn, llm, args.k)
        answer = runner.invoke(args.question)
    except Exception as ex:                      # network, rate-limit or model-availability errors
        print(f"The model call failed: {type(ex).__name__}: {ex}", file=sys.stderr)
        return 1

    if args.debug:
        if answer.queries:
            print("searches:", " | ".join(answer.queries))
        for s in answer.retrieved:
            print(f"[{s.number}] {distance(s)}  {s.metadata['title']} > {s.metadata['section'][:60]}")
        print(f"\n--- raw model output ---\n{answer.raw}\n--- status: {answer.status} ---")
        for p in answer.problems:
            print("problem:", p)
        print()
    print(answer.render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
