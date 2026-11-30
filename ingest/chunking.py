"""
Page blocks -> chunks.

Rules, in priority order:
  1. Chunks never cross a H2 boundary (a different topic) and never mix a
     worked example with normative text (is_example is a per-chunk flag).
  2. A heading path is attached to every chunk, both as metadata (for
     citation) and as a header line in the text (so the embedding knows the
     chunk is about "Carry forward unused cap amounts", not just some numbers).
  3. A sentence ending in ":" stays glued to the list that follows it.
  4. Short sections are merged forward rather than embedded as stubs.
  5. Small tables stay whole; large ones are split by row with the caption
     repeated, so every piece is understandable alone.
  6. Only a single paragraph longer than CHUNK_SIZE is split mid-text, on
     sentence boundaries, with CHUNK_OVERLAP carried over.

Chunk sizes are in characters, and are experiment variables (PROJECT.md s6).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from ingest.extract import Block, Page
from rag.config import (CHUNK_OVERLAP, CHUNK_SIZE, MIN_SECTION_CHARS, TABLE_MAX_CHARS,
                        ChunkMetadata, make_chunk_id)
from rag.fy import find_fy_mentions, fy_label

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9$\"'(])")


@dataclass
class Chunk:
    id: str
    text: str            # what is embedded and shown to the LLM (header + body)
    metadata: dict


# --- splitting helpers ------------------------------------------------------

def split_long(text: str, size: int, overlap: int) -> list[str]:
    """Split one over-long block on sentence (or line) boundaries, with overlap."""
    units = [u for u in re.split(r"\n|" + _SENTENCE.pattern, text) if u and u.strip()]
    out, cur = [], []
    cur_len = 0
    for u in units:
        if cur and cur_len + len(u) + 1 > size:
            out.append(" ".join(cur))
            keep, kept = [], 0
            for prev in reversed(cur):               # carry trailing units as overlap
                if kept + len(prev) > overlap:
                    break
                keep.insert(0, prev)
                kept += len(prev) + 1
            cur, cur_len = keep, kept
        cur.append(u)
        cur_len += len(u) + 1
    if cur:
        out.append(" ".join(cur))
    # A single unit longer than size (no punctuation): hard cut.
    final = []
    for piece in out:
        while len(piece) > size * 1.5:
            final.append(piece[:size])
            piece = piece[size - overlap:]
        final.append(piece)
    return final


def _glue_colon_leads(blocks: list[Block]) -> list[Block]:
    out: list[Block] = []
    i = 0
    while i < len(blocks):
        b = blocks[i]
        nxt = blocks[i + 1] if i + 1 < len(blocks) else None
        if (b.kind == "text" and b.text.endswith(":") and nxt is not None
                and nxt.kind == "text" and nxt.path == b.path and nxt.is_example == b.is_example):
            out.append(Block("text", b.text + "\n" + nxt.text, b.path, b.is_example))
            i += 2
        else:
            out.append(b)
            i += 1
    return out


# --- sectioning -------------------------------------------------------------

@dataclass
class _Section:
    path: tuple[str, ...]
    is_example: bool
    blocks: list[Block]

    @property
    def chars(self) -> int:
        return sum(len(b.text) for b in self.blocks)


def _sections(blocks: list[Block]) -> list[_Section]:
    secs: list[_Section] = []
    for b in blocks:
        if secs and secs[-1].path == b.path and secs[-1].is_example == b.is_example:
            secs[-1].blocks.append(b)
        else:
            secs.append(_Section(b.path, b.is_example, [b]))
    return secs


def _merge_small(secs: list[_Section]) -> list[_Section]:
    """Merge undersized sections into a neighbour inside the same H2 and example-ness."""
    def same_scope(a: _Section, b: _Section) -> bool:
        return a.is_example == b.is_example and a.path[:1] == b.path[:1]

    out: list[_Section] = []
    i = 0
    while i < len(secs):
        s = secs[i]
        if s.chars < MIN_SECTION_CHARS and i + 1 < len(secs) and same_scope(s, secs[i + 1]):
            nxt = secs[i + 1]
            lead = _heading_lines(s, nxt.path)
            merged = _Section(_common_prefix(s.path, nxt.path) or s.path, s.is_example,
                              lead + s.blocks + _heading_lines(nxt, None) + nxt.blocks)
            secs[i + 1] = merged
        elif s.chars < MIN_SECTION_CHARS and out and same_scope(out[-1], s):
            prev = out[-1]
            prev.blocks += _heading_lines(s, prev.path) + s.blocks
        else:
            out.append(s)
        i += 1
    return out


def _common_prefix(a: tuple[str, ...], b: tuple[str, ...]) -> tuple[str, ...]:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return a[:n]


def _heading_lines(s: _Section, relative_to) -> list[Block]:
    """When sections are merged, keep the sub-heading as a line of text."""
    base = _common_prefix(s.path, relative_to) if relative_to else ()
    extra = s.path[len(base):] if relative_to is not None else s.path[-1:]
    if not extra:
        return []
    return [Block("text", extra[-1], s.path, s.is_example, page=s.blocks[0].page)]


# --- chunk assembly ---------------------------------------------------------

def _pack(blocks: list[Block], size: int, overlap: int) -> list[tuple[str, str, int]]:
    """Return (content_type, body, first_page) pieces for one section."""
    pieces: list[tuple[str, str, int]] = []
    buf: list[str] = []
    buf_len = 0
    buf_page = 0

    def flush():
        nonlocal buf, buf_len, buf_page
        if buf:
            pieces.append(("text", "\n".join(buf), buf_page))
        buf, buf_len, buf_page = [], 0, 0

    for b in blocks:
        if b.kind == "table":
            flush()
            if len(b.text) <= TABLE_MAX_CHARS:
                pieces.append(("table", b.text, b.page))
            else:
                group, glen = [], len(b.caption)
                for row in b.rows:
                    if group and glen + len(row) > TABLE_MAX_CHARS:
                        pieces.append(("table", "\n".join(([b.caption] if b.caption else []) + group), b.page))
                        group, glen = [], len(b.caption)
                    group.append(row)
                    glen += len(row) + 1
                if group:
                    pieces.append(("table", "\n".join(([b.caption] if b.caption else []) + group), b.page))
            continue
        if len(b.text) > size:
            flush()
            for part in split_long(b.text, size, overlap):
                pieces.append(("text", part, b.page))
            continue
        if buf and buf_len + len(b.text) + 1 > size:
            flush()
        if not buf:
            buf_page = b.page
        buf.append(b.text)
        buf_len += len(b.text) + 1
    flush()
    return pieces


def build_chunks(page: Page, entry: dict, retrieved_on: date,
                 size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[Chunk]:
    """
    `entry` is the manifest row: topic, persona, effective_fy ("TODO" | "n/a" |
    "2026-27"), optional section_policy ("current_fy_only").
    """
    cur_fy = fy_label(retrieved_on)
    blocks = _glue_colon_leads(page.blocks)
    secs = _merge_small(_sections(blocks))

    # --- page-level effective FY ---
    declared = str(entry.get("effective_fy", "TODO") or "TODO")
    normative_text = "\n".join(b.text for b in blocks if not b.is_example)
    if declared not in ("TODO", "", "n/a"):      # "n/a" = undated, so infer like TODO
        effective_fy, fy_source = declared, "manifest"
    else:
        cands = [m for m in find_fy_mentions(normative_text) if m <= cur_fy]
        if cands and max(cands) == cur_fy:
            effective_fy, fy_source = cur_fy, "page_text"
        else:
            # No year named, or only past years (a scheme start date, a rule-change
            # boundary). That is history, not the period the page is current for: the
            # page was fetched now, so it is current as at now. Old years stay in
            # fy_mentions. effective_fy is never "n/a".
            effective_fy, fy_source = cur_fy, "retrieved"
    # Date of the data: the page's own "Last updated" if it has one, else the fetch date.
    data_date = page.page_updated or retrieved_on.isoformat()
    chunks: list[Chunk] = []
    idx = 0
    for s in secs:
        section_str = " > ".join(s.path)
        header = f"{page.title} > {section_str}" if section_str else page.title
        for ctype, body, pg in _pack(s.blocks, size, overlap):
            mentions = find_fy_mentions(body)
            if entry.get("section_policy") == "current_fy_only" and mentions and cur_fy not in mentions:
                continue            # historical tables: keep them out of the index
            meta = ChunkMetadata(
                chunk_id=make_chunk_id(page.url, section_str, idx),
                source=page.source, url=page.url, section=section_str,
                doc_type=page.doc_type, topic=str(entry.get("topic", "")),
                effective_fy=effective_fy, retrieved_on=retrieved_on.isoformat(),
                title=page.title, breadcrumb=page.breadcrumb,
                persona=str(entry.get("persona", "")), fy_source=fy_source,
                fy_mentions=",".join(mentions), page_updated=page.page_updated,
                page_code=page.page_code, content_type=ctype, page=pg, chunk_index=idx,
                is_example=s.is_example, effective_date=data_date,
            ).to_dict()
            chunks.append(Chunk(meta["chunk_id"], f"{header}\n{body}", meta))
            idx += 1
    return chunks
