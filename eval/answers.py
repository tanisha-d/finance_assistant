"""
Run the eval questions through the RAG chain and save the answers for review.

    python -m eval.answers --label chain_v1                 # all questions
    python -m eval.answers --label trial --ids Q001 Q017 Q026
    python -m eval.answers --label agent_v1 --agent         # LangGraph agent instead of the linear chain

Model replies are cached in data/processed/llm_cache, keyed on the model and the
full prompt, so a rerun only calls the model for questions whose prompt changed.
The code checks run again on cached replies. New calls are spaced by --pause
seconds to stay inside the free tier; if the limit is still hit the run stops,
and running the same command later carries on where it left off.

Writes to eval/answers/:
  <time>_<label>.json   everything, including raw model output and retrieved chunks
  <time>_<label>.csv    one row per question, with blank columns for human review

The automatic columns are screening aids, not a quality score:
  behaviour_ok  the status fits expected_behaviour (answer / refuse / flag)
  cites_expected  a cited page matches the answer key's expected URL
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnableLambda

from eval.harness import DEFAULT_KEY
from rag.agent import build_agent
from rag.chain import Answer, build_chain
from rag.config import ANSWER_MAX_TOKENS, EVAL_PATH, MAX_DISTANCE, PERSIST_DIR, ROOT, TOP_K

CACHE_DIR = ROOT / "data" / "processed" / "llm_cache"
OUT_DIR = ROOT / "eval" / "answers"
MAX_FAILURES = 3          # consecutive failed calls before giving up (usually a daily limit)
REVIEW_COLUMNS = ["supported_by_sources", "answers_question", "correct", "review_notes"]


def cached_model(llm: Runnable, model_name: str, cache_dir: Path, pause: float = 0.0,
                 sleep=time.sleep) -> Runnable:
    """The model behind a disk cache. Returns text. Empty replies and errors are not cached."""
    text = llm | StrOutputParser()
    calls = {"new": 0}

    def invoke(prompt) -> str:
        request = [model_name, ANSWER_MAX_TOKENS] + [[m.type, m.content] for m in prompt.to_messages()]
        path = cache_dir / (hashlib.sha256(json.dumps(request).encode()).hexdigest()[:24] + ".json")
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))["reply"]
        if calls["new"] and pause:
            sleep(pause)
        calls["new"] += 1
        reply = text.invoke(prompt)
        if reply.strip():
            cache_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"model": model_name, "reply": reply}), encoding="utf-8")
        return reply

    return RunnableLambda(invoke)


def behaviour_ok(expected: str, status: str) -> str:
    """"yes" / "no", or "review" where status alone cannot tell (calculations)."""
    kind = expected.split(";")[0].strip()
    if kind == "refuse":
        return "yes" if status in ("declined", "not_found") else "no"
    if kind == "flag":
        return "yes" if status == "not_found" else "no"
    if kind == "answer" and "calculation" not in expected:
        return "yes" if status == "answered" else "no"
    return "review"


def cites_expected(answer: Answer, expected_urls: str) -> str:
    wanted = [u for u in expected_urls.split(";") if u.strip()]
    if not wanted:
        return ""
    return "yes" if any(w in s.metadata["url"] for s in answer.cited for w in wanted) else "no"


def run_questions(questions: list[dict], key: dict[str, dict], chain: Runnable,
                  log=print) -> list[dict]:
    rows, failures = [], 0
    for q in questions:
        base = {"id": q["id"], "question": q["question"], "tags": q["tags"],
                "expected_behaviour": q["expected_behaviour"]}
        try:
            a: Answer = chain.invoke(q["question"])
        except Exception as ex:
            failures += 1
            log(f"{q['id']}  ERROR  {type(ex).__name__}: {str(ex)[:200]}")
            rows.append({**base, "status": "error", "problems": [f"{type(ex).__name__}: {ex}"]})
            if failures >= MAX_FAILURES:
                log(f"Stopping after {MAX_FAILURES} failed calls in a row. Run the same command later to resume.")
                break
            continue
        failures = 0
        ok = behaviour_ok(q["expected_behaviour"], a.status)
        log(f"{q['id']}  {a.status:<10} behaviour_ok={ok}")
        rows.append({**base, "status": a.status, "behaviour_ok": ok,
                     "cites_expected": cites_expected(a, key.get(q["id"], {}).get("expected_url_contains", "")),
                     "answer": a.text, "cited_urls": [s.metadata["url"] for s in a.cited],
                     "problems": a.problems, "raw": a.raw, "queries": a.queries,
                     "retrieved": [{"n": s.number, "url": s.metadata["url"], "section": s.metadata.get("section", ""),
                                    "distance": s.distance, "text": s.text} for s in a.retrieved]})
    return rows


def save(rows: list[dict], label: str, config: dict, out_dir: Path = OUT_DIR) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"{datetime.now():%Y%m%d-%H%M%S}_{label}"
    js, sheet = stem.with_suffix(".json"), stem.with_suffix(".csv")
    js.write_text(json.dumps({"label": label, "config": config, "questions": rows}, indent=2), encoding="utf-8")
    cols = ["id", "question", "expected_behaviour", "status", "behaviour_ok", "cites_expected", "answer",
            "model_output_if_withheld", "problems", "cited_urls"] + REVIEW_COLUMNS
    with open(sheet, "w", encoding="utf-8-sig", newline="") as f:          # BOM so Excel reads UTF-8
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore", restval="")
        w.writeheader()
        for r in rows:
            w.writerow({**r, "problems": "; ".join(r.get("problems", [])),
                        "cited_urls": "\n".join(dict.fromkeys(r.get("cited_urls", []))),
                        "model_output_if_withheld": r.get("raw", "") if r["status"] == "withheld" else ""})
    return js, sheet


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="run")
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--agent", action="store_true")
    ap.add_argument("--model", help="Groq model id (default: ANSWER_MODEL)")
    ap.add_argument("--pause", type=float, default=30.0, help="seconds between new model calls")
    ap.add_argument("--persist-dir", type=Path, default=PERSIST_DIR)
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from rag.embeddings import get_embeddings
    from rag.llm import MissingApiKey, get_chat_model
    from rag.retrievers import answer_search, find_chunks
    from rag.store import open_collection

    try:
        llm = get_chat_model(args.model)
    except MissingApiKey as ex:
        print(ex, file=sys.stderr)
        return 2
    coll = open_collection(args.persist_dir)
    if not coll.count():
        print(f"The index at {args.persist_dir} is empty.", file=sys.stderr)
        return 1
    embedder = get_embeddings("bge")
    model = cached_model(llm, llm.model_name, CACHE_DIR, args.pause)
    def search_fn(q, k):
        return answer_search(coll, embedder, q, k)

    if args.agent:
        chain = build_agent(search_fn, model, lambda url_part, pattern: find_chunks(coll, url_part, pattern))
    else:
        chain = build_chain(search_fn, model)

    questions = list(csv.DictReader(open(EVAL_PATH, encoding="utf-8")))
    if args.ids:
        questions = [q for q in questions if q["id"] in args.ids]
    key = {r["id"]: r for r in csv.DictReader(open(DEFAULT_KEY, encoding="utf-8"))}
    rows = run_questions(questions, key, chain)

    config = {"model": llm.model_name, "agent": args.agent, "top_k": TOP_K, "max_distance": MAX_DISTANCE,
              "n_chunks": coll.count(), "when": datetime.now().isoformat(timespec="seconds")}
    js, sheet = save(rows, args.label, config)
    print(f"\n{len(rows)} of {len(questions)} questions run")
    print("status:", dict(Counter(r["status"] for r in rows)))
    print("behaviour_ok:", dict(Counter(r.get("behaviour_ok", "error") for r in rows)))
    print(f"review sheet -> {sheet}\nfull record  -> {js}")
    return 1 if any(r["status"] == "error" for r in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
