"""
Retrieval smoke test: run every eval question against the index and print the
top hits. Eyeball it before building the real harness. With --embedder hash it
only proves the plumbing works; judge quality with --embedder bge.

    python -m eval.smoke --embedder bge -k 3 --ids Q001 Q030
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from rag.config import EVAL_PATH, PERSIST_DIR
from rag.embeddings import get_embeddings
from rag.retrievers import dense_search as search
from rag.store import open_collection


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default="bge", choices=["bge", "hash"])
    ap.add_argument("-k", type=int, default=3)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--persist-dir", type=Path, default=PERSIST_DIR)
    ap.add_argument("--include-examples", action="store_true", help="also retrieve worked-example chunks")
    a = ap.parse_args()
    coll, emb = open_collection(a.persist_dir), get_embeddings(a.embedder)
    for row in csv.DictReader(open(EVAL_PATH, encoding="utf-8")):
        if a.ids and row["id"] not in a.ids:
            continue
        print(f"\n{row['id']} [{row['source_doc']}] {row['question']}")
        for doc, m, d in search(coll, emb, row["question"], a.k, a.include_examples):
            ex = " (example)" if m["is_example"] else ""
            print(f"  {d:.3f}  {m['title']} > {m['section'][:60]}{ex}  [{m['effective_fy']}]")


if __name__ == "__main__":
    main()
