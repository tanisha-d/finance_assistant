"""
HTML -> structured Page (sections of text/table blocks).

No chunking here. This module only decides *what the page says*: it finds the
content region, strips widgets, and walks it into blocks tagged with their
heading path. Chunking works from those blocks, so a bug in either is easy to
localise.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime

from bs4 import BeautifulSoup, Tag

from ingest.sites import SiteProfile, profile_for

_STRIP_TAGS = ("script", "style", "noscript", "svg", "iframe", "form", "nav", "header", "footer")
_HEADINGS = {"h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
_DATE_RE = re.compile(r"(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})")
_QC_RE = re.compile(r"QC\s*(\d+)")


@dataclass
class Block:
    kind: str                 # "text" | "table"
    text: str
    path: tuple[str, ...]     # heading path, e.g. ("Carry forward ...", "Example: ...")
    is_example: bool = False
    caption: str = ""         # tables only
    header: str = ""          # tables only: rendered header line, repeated when split
    rows: list[str] = field(default_factory=list)   # tables only
    page: int = 0             # PDFs only: 1-based source page


@dataclass
class Page:
    url: str
    source: str
    doc_type: str
    title: str
    description: str
    breadcrumb: str
    page_updated: str          # ISO date or ""
    page_code: str
    blocks: list[Block]

    @property
    def text(self) -> str:
        return "\n".join(b.text for b in self.blocks)


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("\xa0", " ")).strip()


def _parse_date(text: str) -> str:
    m = _DATE_RE.search(text)
    if not m:
        return ""
    try:
        return datetime.strptime(f"{m.group(1)} {m.group(2)} {m.group(3)}", "%d %B %Y").date().isoformat()
    except ValueError:
        return ""


def _classes(tag: Tag) -> list[str]:
    c = tag.get("class") or []
    return c if isinstance(c, list) else c.split()


def _select_root(soup: BeautifulSoup, prof: SiteProfile):
    for sel in prof.root.split(","):
        el = soup.select_one(sel.strip())
        if el is not None:
            return el
    return None


def _cell_text(cell: Tag) -> str:
    return clean(cell.get_text(""))


def _render_table(tag: Tag, path, is_example) -> Block | None:
    caption_el = tag.find("caption")
    caption = clean(caption_el.get_text("")) if caption_el else ""
    trs = [tr for tr in tag.find_all("tr")]
    grid = [[_cell_text(c) for c in tr.find_all(["th", "td"])] for tr in trs]
    grid = [r for r in grid if any(r)]
    if not grid:
        return None
    first = trs[0]
    all_th = bool(first.find_all("th")) and not first.find_all("td")
    all_bold = all(c.find(["strong", "b"]) and not c.find_all("td")
                   for c in first.find_all("td")) and bool(first.find_all("td"))
    header = grid[0] if (all_th or all_bold) else []
    body = grid[1:] if header else grid
    rows = []
    for r in body:
        if header and len(header) == len(r):
            rows.append(" | ".join(f"{h}: {v}" for h, v in zip(header, r)))
        else:
            rows.append(" | ".join(r))
    lines = ([caption] if caption else []) + rows
    return Block("table", "\n".join(lines), path, is_example, caption=caption,
                 header="", rows=rows)


def _list_text(tag: Tag) -> str:
    items = []
    for i, li in enumerate(tag.find_all("li", recursive=False), 1):
        t = clean(li.get_text(""))
        if t:
            items.append(f"{i}. {t}" if tag.name == "ol" else f"- {t}")
    return "\n".join(items)


def extract_page(html: str, url: str, prof: SiteProfile | None = None) -> Page:
    prof = prof or profile_for(url)
    soup = BeautifulSoup(html, "lxml")
    root = _select_root(soup, prof)
    if root is None:
        raise ValueError(f"content root {prof.root!r} not found for {url} (page layout changed?)")

    meta_desc = soup.find("meta", attrs={"name": "description"})
    description = clean(meta_desc["content"]) if meta_desc and meta_desc.get("content") else ""
    h1 = soup.find("h1")
    if h1 is not None:
        title = clean(h1.get_text(prof.title_sep))
    else:
        title = clean(soup.title.get_text("")) if soup.title else url
        title = re.split(r"\s+[|–-]\s+", title)[0]

    # Metadata that lives in chrome we are about to remove: read it first.
    page_updated = ""
    if prof.updated:
        el = root.select_one(prof.updated)
        if el is not None:
            page_updated = _parse_date(clean(el.get_text(" ")))
    if prof.updated_meta:                       # lives in <head>, outside the content root
        el = soup.find("meta", attrs={"name": prof.updated_meta})
        try:
            page_updated = date.fromisoformat(str(el["content"])[:10]).isoformat() if el else page_updated
        except (KeyError, ValueError):
            pass
    page_code = ""
    if prof.quick_code:
        el = root.select_one(prof.quick_code)
        if el is not None:
            m = _QC_RE.search(clean(el.get_text("")))
            page_code = f"QC{m.group(1)}" if m else ""
    breadcrumb = ""
    if prof.breadcrumb:
        crumbs = [clean(li.get_text("")) for li in root.select(prof.breadcrumb) if not li.find("button")]
        if crumbs and crumbs[-1] == title:
            crumbs = crumbs[:-1]
        breadcrumb = " > ".join(c for c in crumbs if c)

    # Remove everything that is not page content.
    for sel in prof.drop:
        for el in root.select(sel):
            el.decompose()
    for t in _STRIP_TAGS:
        for el in root.find_all(t):
            el.decompose()
    for a in root.select("a.external"):               # "External Link" screen-reader suffix
        for sp in a.find_all("span"):
            sp.decompose()
    for br in root.find_all("br"):
        br.replace_with(" ")
    for btn in root.find_all("button"):               # glossary tooltip: keep the term only
        btn.replace_with(btn.get_text("") if "tooltip" in _classes(btn) else "")

    blocks: list[Block] = []
    stack: list[tuple[int, str]] = []

    def path() -> tuple[str, ...]:
        return tuple(t for _, t in stack)

    def add_text(text: str, is_example: bool):
        text = text.strip()
        if text:
            blocks.append(Block("text", text, path(), is_example))

    def walk(node: Tag, is_example: bool):
        nonlocal stack
        for child in node.children:
            if not isinstance(child, Tag):
                continue
            name = child.name
            if name in _HEADINGS:
                level = _HEADINGS[name]
                while stack and stack[-1][0] >= level:
                    stack.pop()
                text = clean(child.get_text(""))
                if text:
                    stack.append((level, text))
            elif name == "table":
                blk = _render_table(child, path(), is_example)
                if blk:
                    blocks.append(blk)
            elif name in ("ul", "ol"):
                add_text(_list_text(child), is_example)
            elif name == "p":
                add_text(clean(child.get_text("")), is_example)
            elif name in ("div", "section", "article", "aside", "blockquote", "span", "a"):
                is_ex = is_example or any(c in prof.example_classes for c in _classes(child))
                if is_ex and not is_example:
                    saved = list(stack)
                    walk(child, True)
                    stack = saved          # example headings must not leak into what follows
                else:
                    walk(child, is_ex)
            # anything else (img, hr, ...) carries no text

    walk(root, False)

    # Lead-in sentence from the page description, unless the body already says it.
    body = " ".join(b.text for b in blocks)
    if prof.use_description and description and description not in body:
        blocks.insert(0, Block("text", description, (), False))

    return Page(url=url, source=prof.source, doc_type=prof.doc_type, title=title,
                description=description, breadcrumb=breadcrumb, page_updated=page_updated,
                page_code=page_code, blocks=blocks)
