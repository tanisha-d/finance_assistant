"""
Retrieval eval harness (PROJECT.md section 6): recall@k and MRR against an answer key.

    python -m eval.harness --label baseline
    python -m eval.harness --label chunk400 --embedder bge --ks 1 3 5 10 30
    python -m eval.harness --label hybrid --retriever hybrid      # or bm25; default dense
    python -m eval.harness --compare eval/results/A.json eval/results/B.json

For every scoreable question it retrieves the top K_MAX chunks, finds where the
expected page(s) first appear, and scores:

  recall@k   fraction of questions with a correct chunk in the top k
  MRR        mean of 1/rank of the first correct chunk (0 if never retrieved)
  all@k      multihop only: fraction where EVERY required page is in the top k
  sec@k      stricter: the chunk's section also matches the answer key's hint

Retrieval is judged by page URL (a chunk is correct if its URL contains one of the
key's `expected_url_contains` strings). Questions that cannot be scored yet (RBA
and PDS not ingested, refuse/flag behaviour, formula-only) are skipped and listed
with their reason, so a skipped question never silently counts as a failure.

Worked-example chunks (is_example=True) are excluded from retrieval, as the
project rules require; --include-examples measures the difference.

Every run is saved to eval/results/ with its settings, so changing one variable
(chunk size, embedder, ...) gives a comparable before/after.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from rag.config import (CHUNK_OVERLAP, CHUNK_SIZE, EVAL_PATH, MIN_SECTION_CHARS, PERSIST_DIR,
                        ROOT, TABLE_MAX_CHARS)

DEFAULT_KEY = ROOT / "data" / "eval_answer_key_DRAFT.csv"
RESULTS_DIR = ROOT / "eval" / "results"
K_MAX = 30


# --- pure scoring (no model, no database; unit-tested) ---------------------------

def first_rank(hits: list[bool]) -> int | None:
    """1-based rank of the first True, or None."""
    for i, h in enumerate(hits, 1):
        if h:
            return i
    return None


def score_question(urls: list[str], sections: list[str], expected: list[str], match: str,
                   section_hint: str = "") -> dict:
    """
    urls/sections are the retrieved chunks in rank order. `expected` are URL
    substrings. Returns the rank of the first correct chunk, the rank at which
    each required page first appears, and (if a hint is given) the section rank.
    """
    per_page = {e: first_rank([e in u for u in urls]) for e in expected}
    found = [r for r in per_page.values() if r]
    first = min(found) if found else None
    all_rank = max(found) if (match == "all" and len(found) == len(expected)) else None
    sec = None
    if section_hint:
        hint = section_hint.lower()
        sec = first_rank([any(e in u for e in expected) and hint in s.lower()
                          for u, s in zip(urls, sections)])
    return {"first_rank": first, "page_ranks": per_page, "all_rank": all_rank, "section_rank": sec}


def aggregate(results: list[dict], ks: list[int]) -> dict:
    """recall@k, MRR, all@k and sec@k over a list of per-question score dicts."""
    n = len(results)
    if not n:
        return {"n": 0}
    out = {"n": n, "mrr": round(sum(1 / r["first_rank"] for r in results if r["first_rank"]) / n, 3)}
    for k in ks:
        out[f"recall@{k}"] = round(sum(bool(r["first_rank"] and r["first_rank"] <= k) for r in results) / n, 3)
    multi = [r for r in results if r["match"] == "all"]
    if multi:
        for k in ks:
            out[f"all@{k}"] = round(sum(bool(r["all_rank"] and r["all_rank"] <= k) for r in multi) / len(multi), 3)
    sec = [r for r in results if r.get("has_section_hint")]
    if sec:
        for k in ks:
            out[f"sec@{k}"] = round(sum(bool(r["section_rank"] and r["section_rank"] <= k) for r in sec) / len(sec), 3)
    return out


def by_tag(results: list[dict], ks: list[int]) -> dict[str, dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        for t in r["tags"]:
            groups[t].append(r)
    return {t: aggregate(rs, ks) for t, rs in sorted(groups.items())}


def is_scoreable(row: dict) -> bool:
    return row["scoreable"].lower().startswith(("yes", "partial")) and bool(row["expected_url_contains"].strip())


# --- running ----------------------------------------------------------------------

def load_questions(path: Path = EVAL_PATH, key_path: Path = DEFAULT_KEY) -> list[dict]:
    qs = {r["id"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}
    rows = []
    for k in csv.DictReader(open(key_path, encoding="utf-8")):
        q = qs.get(k["id"])
        if q is None:
            continue
        rows.append({**k, "question": q["question"], "tags": [t for t in q["tags"].split(";") if t]})
    return rows


def run(rows: list[dict], search_fn, ks: list[int]) -> tuple[list[dict], list[dict]]:
    """search_fn(question, k) -> [(doc, metadata, distance)]. Returns (scored, skipped)."""
    scored, skipped = [], []
    for r in rows:
        if not is_scoreable(r):
            skipped.append({"id": r["id"], "reason": r["scoreable"], "question": r["question"]})
            continue
        hits = search_fn(r["question"], K_MAX)
        urls = [m["url"] for _, m, _ in hits]
        sections = [m.get("section", "") for _, m, _ in hits]
        expected = [e for e in r["expected_url_contains"].split(";") if e]
        s = score_question(urls, sections, expected, r["match"], r["source_section_hint"])
        scored.append({"id": r["id"], "question": r["question"], "tags": r["tags"], "match": r["match"],
                       "partial": r["scoreable"].lower().startswith("partial"),
                       "has_section_hint": bool(r["source_section_hint"].strip()),
                       "top_distance": round(hits[0][2], 3) if hits and hits[0][2] is not None else None, **s})
    return scored, skipped


def report(scored: list[dict], skipped: list[dict], ks: list[int]) -> dict:
    overall = aggregate(scored, ks)
    tags = by_tag(scored, ks)
    cols = ["n", "mrr"] + [f"recall@{k}" for k in ks]
    print(f"\n{'':<14}" + "".join(f"{c:>11}" for c in cols))
    for name, agg in [("OVERALL", overall)] + list(tags.items()):
        print(f"{name:<14}" + "".join(f"{agg.get(c, ''):>11}" for c in cols))
    for extra, label in (("all@", "multihop, every required page"), ("sec@", "section also matches the hint")):
        if any(c.startswith(extra) for c in overall):
            print(f"\n{extra}k ({label}): " + "  ".join(f"{k}={overall.get(f'{extra}{k}', '-')}" for k in ks))
    misses = [r for r in scored if not r["first_rank"] or r["first_rank"] > max(k for k in ks if k <= 5)]
    print(f"\nNot in the top {max(k for k in ks if k <= 5)} ({len(misses)}):")
    for r in misses:
        where = f"rank {r['first_rank']}" if r["first_rank"] else f"not in top {K_MAX}"
        print(f"  {r['id']}  {where:<16} {r['question'][:70]}")
    print(f"\nSkipped, not scoreable yet ({len(skipped)}): "
          + ", ".join(f"{s['id']}" for s in skipped))
    return {"overall": overall, "by_tag": tags}


def compare(a_path: Path, b_path: Path) -> None:
    a, b = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (a_path, b_path))
    print(f"A = {a['label']} ({a['config']['chunk_size']} chars, {a['config']['n_chunks']} chunks)")
    print(f"B = {b['label']} ({b['config']['chunk_size']} chars, {b['config']['n_chunks']} chunks)\n")
    keys = [k for k in a["summary"]["overall"] if k != "n"]
    print(f"{'':<14}" + "".join(f"{k:>11}" for k in keys))
    for name, sa, sb in [("OVERALL", a["summary"]["overall"], b["summary"]["overall"])] + [
            (t, a["summary"]["by_tag"][t], b["summary"]["by_tag"].get(t, {})) for t in a["summary"]["by_tag"]]:
        print(f"{name:<14}" + "".join(
            f"{(sb.get(k, 0) - sa.get(k, 0)):>+11.3f}" if k in sb and k in sa else f"{'-':>11}" for k in keys))
    ra = {r["id"]: r["first_rank"] for r in a["questions"]}
    rb = {r["id"]: r["first_rank"] for r in b["questions"]}
    moved = [(i, ra[i], rb.get(i)) for i in ra if ra[i] != rb.get(i)]
    print(f"\nQuestions whose first-hit rank changed ({len(moved)}):")
    for i, x, y in moved:
        print(f"  {i}: {x} -> {y}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="run")
    ap.add_argument("--embedder", default="bge", choices=["bge", "hash"])
    ap.add_argument("--ks", nargs="+", type=int, default=[1, 3, 5, 10, 30])
    ap.add_argument("--key", type=Path, default=DEFAULT_KEY)
    ap.add_argument("--persist-dir", type=Path, default=PERSIST_DIR)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--retriever", default="dense", choices=["dense", "bm25", "hybrid"])
    ap.add_argument("--include-examples", action="store_true",
                    help="also retrieve worked-example chunks (excluded by default)")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--compare", nargs=2, type=Path, metavar=("A.json", "B.json"))
    args = ap.parse_args(argv)
    if args.compare:
        compare(*args.compare)
        return 0

    from rag.embeddings import get_embeddings
    from rag.retrievers import KeywordIndex, dense_search, hybrid_search
    from rag.store import open_collection
    coll, emb = open_collection(args.persist_dir), get_embeddings(args.embedder)
    rows = load_questions(key_path=args.key)
    if args.ids:
        rows = [r for r in rows if r["id"] in args.ids]
    ks = sorted(set(args.ks))
    if args.retriever == "dense":
        def search_fn(q, k):
            return dense_search(coll, emb, q, k, args.include_examples)
    else:
        keywords = KeywordIndex(coll, args.include_examples)
        if args.retriever == "bm25":
            search_fn = keywords.search
        else:
            def search_fn(q, k):
                return hybrid_search(coll, emb, keywords, q, k, args.include_examples)
    scored, skipped = run(rows, search_fn, ks)
    if args.embedder == "hash":
        print("WARNING: --embedder hash has no semantic understanding; these scores only prove the plumbing.")
    summary = report(scored, skipped, ks)

    if not args.no_save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_{args.label}.json"
        out.write_text(json.dumps({
            "label": args.label, "when": datetime.now().isoformat(timespec="seconds"),
            "config": {"embedder": args.embedder, "retriever": args.retriever, "chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP,
                       "min_section_chars": MIN_SECTION_CHARS, "table_max_chars": TABLE_MAX_CHARS,
                       "n_chunks": coll.count(), "include_examples": args.include_examples, "ks": ks, "key": str(args.key.name)},
            "summary": summary, "questions": scored, "skipped": skipped}, indent=2), encoding="utf-8")
        print(f"\nsaved -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
