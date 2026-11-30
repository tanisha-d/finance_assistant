"""
Ingestion pipeline: manifest -> fetch (cached) -> extract -> chunk -> (embed -> Chroma).

    python -m ingest.run --report                 # fetch + chunk, print a report, write chunks.jsonl
    python -m ingest.run --offline --report       # cache only, no network
    python -m ingest.run --index --embedder bge   # also embed and write to Chroma
    python -m ingest.run --only concessional      # URLs containing a substring

Embedding is separate from chunking on purpose: chunks.jsonl is inspectable,
and chunking experiments don't need the model.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from ingest.chunking import Chunk, build_chunks
from ingest.extract import extract_page
from ingest.http import Fetcher
from ingest.manifest import is_pdf, load_manifest
from ingest.pdf import extract_pdf
from rag.config import PERSIST_DIR, ROOT
from rag.fy import fy_label

PROCESSED = ROOT / "data" / "processed"


def _summarise(page, chunks: list[Chunk], entry: dict, today: date) -> tuple[list[Chunk], dict]:
    sizes = [len(c.text) for c in chunks]
    cur = fy_label(today)
    warns = []
    if not chunks:
        warns.append("NO CHUNKS")
    eff = chunks[0].metadata["effective_fy"] if chunks else "n/a"
    if eff not in ("n/a",) and eff < cur:
        warns.append(f"stale? effective_fy {eff} < current {cur}")
    if sizes and min(sizes) < 120:
        warns.append(f"tiny chunk ({min(sizes)} chars)")
    if page.doc_type == "product_disclosure_statement" and not page.page_updated:
        warns.append("no issue date found in the first pages of the PDF")
    info = {"url": entry["url"], "title": page.title, "chunks": len(chunks),
            "min": min(sizes, default=0), "max": max(sizes, default=0),
            "effective_fy": eff, "page_updated": page.page_updated,
            "examples": sum(c.metadata["is_example"] for c in chunks),
            "tables": sum(c.metadata["content_type"] == "table" for c in chunks),
            "warnings": warns}
    return chunks, info


def process_html(html: str, entry: dict, today: date) -> tuple[list[Chunk], dict]:
    page = extract_page(html, entry["url"])
    return _summarise(page, build_chunks(page, entry, today), entry, today)


def process_pdf(data: bytes, entry: dict, today: date) -> tuple[list[Chunk], dict]:
    page = extract_pdf(data, entry)
    return _summarise(page, build_chunks(page, entry, today), entry, today)


def index_chunks(chunks: list[Chunk], embedder, collection, batch: int = 64) -> int:
    """Replace-by-URL upsert: re-ingesting a page never leaves stale chunks behind."""
    by_url: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_url.setdefault(c.metadata["url"], []).append(c)
    n = 0
    for url, cs in by_url.items():
        collection.delete(where={"url": url})
        for i in range(0, len(cs), batch):
            part = cs[i:i + batch]
            collection.add(ids=[c.id for c in part], documents=[c.text for c in part],
                           embeddings=embedder.embed_documents([c.text for c in part]),
                           metadatas=[c.metadata for c in part])
            n += len(part)
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", nargs="*", type=Path, help="manifest files (default: config/discovered_*.yaml)")
    ap.add_argument("--only", help="only URLs containing this substring")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--offline", action="store_true", help="use the disk cache only")
    ap.add_argument("--refresh", action="store_true", help="ignore the cache and re-fetch")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--index", action="store_true")
    ap.add_argument("--embedder", default="bge", choices=["bge", "hash"])
    ap.add_argument("--persist-dir", type=Path, default=PERSIST_DIR)
    ap.add_argument("--reset", action="store_true", help="drop the collection before indexing")
    ap.add_argument("--today", type=date.fromisoformat, default=date.today())
    args = ap.parse_args(argv)

    entries, warns = load_manifest(args.manifest)
    if args.only:
        entries = [e for e in entries if args.only in e["url"]]
    if args.limit:
        entries = entries[:args.limit]
    for w in warns:
        print("manifest:", w, file=sys.stderr)

    fetcher = Fetcher()
    all_chunks: list[Chunk] = []
    infos, failures = [], []
    for e in entries:
        try:
            if is_pdf(e["url"]):
                data, origin = fetcher.get_bytes(e["url"], refresh=args.refresh, offline=args.offline)
                chunks, info = process_pdf(data, e, args.today)
            else:
                html, origin = fetcher.get(e["url"], refresh=args.refresh, offline=args.offline)
                chunks, info = process_html(html, e, args.today)
        except Exception as ex:                      # one bad page must not stop the run
            failures.append((e["url"], f"{type(ex).__name__}: {ex}"))
            print(f"FAIL {e['url']}\n     {type(ex).__name__}: {ex}", file=sys.stderr)
            continue
        info["origin"] = origin
        infos.append(info)
        all_chunks += chunks

    PROCESSED.mkdir(parents=True, exist_ok=True)
    out = PROCESSED / "chunks.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps({"id": c.id, "text": c.text, "metadata": c.metadata}, ensure_ascii=False) + "\n")

    if args.report or not args.index:
        print(f"\n{'chunks':>6} {'min':>5} {'max':>5} {'fy':>8} {'ex':>3} {'tbl':>3}  url")
        for i in infos:
            print(f"{i['chunks']:>6} {i['min']:>5} {i['max']:>5} {i['effective_fy']:>8} {i['examples']:>3} "
                  f"{i['tables']:>3}  {i['url'].split('.gov.au')[-1]}")
            for w in i["warnings"]:
                print(f"{'':>34}! {w}")
        print(f"\n{len(infos)} pages ok, {len(failures)} failed, {len(all_chunks)} chunks -> {out}")

    if args.index and all_chunks:
        from rag.embeddings import get_embeddings
        from rag.store import open_collection
        coll = open_collection(args.persist_dir, reset=args.reset)
        n = index_chunks(all_chunks, get_embeddings(args.embedder), coll)
        print(f"indexed {n} chunks into {args.persist_dir} (embedder={args.embedder}); collection size {coll.count()}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
