"""
Control for the chunking experiment (PROJECT.md s12): LangChain's plain
RecursiveCharacterTextSplitter in place of the structure-aware chunker.

    python -m eval.baseline_split --persist-dir <temp dir>                  # plain
    python -m eval.baseline_split --persist-dir <temp dir> --title-header   # plain + page title
    python -m eval.harness --label recursive_800 --persist-dir <temp dir>

Everything except chunking is the same as `ingest.run`: pages, extraction,
chunk size and overlap, metadata. To keep the comparison fair, headings stay in
the text (a plain text dump of a page has them) and worked examples are dropped,
as structure-aware retrieval never returns them. `section` is filled in from the
chunk's position for section scoring only; it is not embedded.

Reads the page cache only. Never point --persist-dir at the real index.
"""

from __future__ import annotations

import argparse
import bisect
from datetime import date
from functools import partial
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

import ingest.run as run
from ingest.chunking import Chunk, build_chunks
from ingest.extract import Page
from ingest.rba_watch import index_latest
from rag.config import CHUNK_OVERLAP, CHUNK_SIZE, PERSIST_DIR, make_chunk_id
from rag.fy import find_fy_mentions, fy_label


def flatten(page: Page) -> tuple[str, list[int], list[str]]:
    """Page as one string with headings inline, plus the offset where each section starts."""
    parts: list[str] = []
    starts: list[int] = []
    sections: list[str] = []
    length, prev = 0, ()
    for b in page.blocks:
        if b.is_example:
            continue
        shared = 0
        while shared < min(len(prev), len(b.path)) and prev[shared] == b.path[shared]:
            shared += 1
        piece = "\n".join([*b.path[shared:], b.text])
        starts.append(length)
        sections.append(" > ".join(b.path))
        parts.append(piece)
        length += len(piece) + 2                    # blocks are separated by a blank line
        prev = b.path
    return "\n\n".join(parts), starts, sections


def build_recursive_chunks(page: Page, entry: dict, retrieved_on: date, size: int = CHUNK_SIZE,
                           overlap: int = CHUNK_OVERLAP, title_header: bool = False) -> list[Chunk]:
    structured = build_chunks(page, entry, retrieved_on)    # only for its page-level metadata
    if not structured:
        return []
    template = structured[0].metadata
    text, starts, sections = flatten(page)
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap, add_start_index=True)
    cur_fy = fy_label(retrieved_on)
    chunks: list[Chunk] = []
    for doc in splitter.create_documents([text]):
        body = doc.page_content
        mentions = find_fy_mentions(body)
        if entry.get("section_policy") == "current_fy_only" and mentions and cur_fy not in mentions:
            continue
        middle = doc.metadata["start_index"] + len(body) // 2
        section = sections[max(bisect.bisect_right(starts, middle) - 1, 0)]
        idx = len(chunks)
        meta = {**template, "chunk_id": make_chunk_id(page.url, section, idx), "section": section,
                "chunk_index": idx, "content_type": "text", "fy_mentions": ",".join(mentions),
                "is_example": False, "page": 0}
        chunks.append(Chunk(meta["chunk_id"], f"{page.title}\n{body}" if title_header else body, meta))
    return chunks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--persist-dir", type=Path, required=True)
    ap.add_argument("--title-header", action="store_true")
    ap.add_argument("--embedder", default="bge", choices=["bge", "hash"])
    args = ap.parse_args(argv)
    if args.persist_dir.resolve() == Path(PERSIST_DIR).resolve():
        ap.error("--persist-dir must not be the real index")

    original = run.build_chunks, run.PROCESSED
    run.build_chunks = partial(build_recursive_chunks, title_header=args.title_header)
    run.PROCESSED = args.persist_dir.parent / f"{args.persist_dir.name}_processed"
    try:
        code = run.main(["--offline", "--index", "--embedder", args.embedder, "--reset",
                         "--persist-dir", str(args.persist_dir)])
        index_latest(persist_dir=args.persist_dir, embedder=args.embedder)
    finally:
        run.build_chunks, run.PROCESSED = original
    return code


if __name__ == "__main__":
    raise SystemExit(main())
