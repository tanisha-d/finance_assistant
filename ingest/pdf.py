"""
PDF -> structured Page, so a product disclosure statement goes through the same
chunker as a web page.

Same contract as ingest/extract.py: this module only decides *what the document
says* (headings, paragraphs, lists, tables, worked examples) and tags every
block with its heading path and source page. Chunking happens elsewhere.

How structure is recovered from a PDF, which has none of its own:
  * Headings    - lines set larger than the body text, or wholly bold and short.
                  Distinct larger sizes become heading levels, biggest first.
  * Tables      - pdfplumber's ruled-line detection. Each row is rendered as
                  `Column: value | Column: value` so a fee row stands alone.
  * Examples    - a heading starting "Example" opens a worked example until the
                  next heading of the same or a higher level. PDS fee examples
                  use made-up balances and must never be cited as the rule.
  * Furniture   - running headers/footers and page numbers are dropped by
                  finding text that repeats in the page margins.
  * Page number - kept on every block so a chunk can be cited to "page 12".

Known limits (look at the first real PDS before trusting it):
  * Two-column layouts are read top to bottom across the full width.
  * Borderless tables (no ruling lines, no shading) are read as plain text.
"""

from __future__ import annotations

import io
import re
import statistics
from collections import Counter
from dataclasses import dataclass

import pdfplumber

from ingest.extract import Block, Page, _parse_date, clean

_MAX_HEADING_SHARE = 0.12            # a heading size may cover at most this share of all characters
_MARGIN = 0.07                       # top/bottom fraction of a page treated as header/footer zone
_BULLET = re.compile(r"^\s*(?:[•●▪◦‣·*]|[-–—])\s+(?P<t>.+)$")
_NUMBERED = re.compile(r"^\s*(?:\(?[a-z]\)|\(?\d{1,2}\)|\d{1,2}\.|[a-z]\.)\s+(?P<t>.+)$")
_PAGE_NO = re.compile(r"^(?:page\s*)?\d{1,3}(?:\s*(?:of|/)\s*\d{1,3})?$", re.I)
_LEADERS = re.compile(r"\.{4,}\s*\d+\s*$")                  # table-of-contents dot leaders
_DATE_CUE = re.compile(r"(issue[d]?|dated?|effective|prepared|as at|updated)", re.I)
_ANY_DATE = re.compile(r"\d{1,2}\s*(?:January|February|March|April|May|June|July|August|"
                       r"September|October|November|December)\s*\d{4}")
_ISSUE_CUE = re.compile(r"issue[d]?|issue\s*date|date\s*of\s*issue", re.I)


@dataclass
class _Line:
    text: str
    size: float
    bold: bool
    top: float
    bottom: float
    x0: float
    page: int
    heading: bool = False          # set once classified, so wrapped headings can be joined


# --- font helpers -------------------------------------------------------------

def _is_bold(fontname: str) -> bool:
    f = (fontname or "").lower()
    return any(k in f for k in ("bold", "black", "heavy", "semibold", "demi", "medium"))


def _line_style(chars: list[dict]) -> tuple[float, bool]:
    body = [c for c in chars if c.get("text", " ").strip()]
    if not body:
        return 0.0, False
    sizes = Counter(round(c["size"] * 2) / 2 for c in body)
    size = sizes.most_common(1)[0][0]
    bold = all(_is_bold(c.get("fontname", "")) for c in body)
    return size, bold


# --- table rendering ----------------------------------------------------------

def render_table_rows(grid: list[list[str | None]]) -> tuple[list[str], bool]:
    """
    Turn a raw cell grid into self-describing row strings.
    Returns (rows, has_header). Empty rows/columns are dropped; the first row is
    treated as a header when it is fully populated and a body follows.
    """
    cells = [[clean((c or "").replace("\n", " ")) for c in row] for row in grid]
    cells = [r for r in cells if any(r)]
    if not cells:
        return [], False
    keep = [i for i in range(max(len(r) for r in cells)) if any(i < len(r) and r[i] for r in cells)]
    cells = [[r[i] if i < len(r) else "" for i in keep] for r in cells]
    first = cells[0]
    has_header = len(cells) > 1 and len(first) > 1 and sum(bool(c) for c in first) >= len(first) - 1
    header, body = (first, cells[1:]) if has_header else ([], cells)
    rows = []
    for r in body:
        if header:
            parts = [f"{h}: {v}" if h else v for h, v in zip(header, r) if v]
        else:
            parts = [v for v in r if v]
        if parts:
            rows.append(" | ".join(parts))
    return rows, has_header


# --- page layout ----------------------------------------------------------------

def _outside(bboxes):
    def keep(obj) -> bool:
        if obj.get("object_type") != "char":
            return True
        cx, cy = (obj["x0"] + obj["x1"]) / 2, (obj["top"] + obj["bottom"]) / 2
        return not any(x0 <= cx <= x1 and top <= cy <= bottom for x0, top, x1, bottom in bboxes)
    return keep


def _mark_columns(text: str, chars: list[dict], size: float) -> str:
    """
    Put " | " into pdfplumber's own line text wherever two characters are a column
    apart. Borderless tables (no ruling lines) are otherwise read straight across,
    gluing a fee's description to the next column's amount. The text itself is left
    exactly as pdfplumber spaced it; only the marker is added. If the characters
    and the text cannot be aligned, the text is returned unchanged.
    """
    real = [c for c in chars if c.get("text", " ").strip()]
    if len(real) < 2 or size <= 0:
        return text
    real.sort(key=lambda c: (c["x0"]))
    gap = max(12.0, 2.0 * size)
    starts, n = set(), 0                       # letter offsets where a new column begins
    for prev, cur in zip(real, real[1:]):
        n += len(prev["text"].replace(" ", ""))
        if cur["x0"] - prev["x1"] > gap:
            starts.add(n)
    if not starts or n + len(real[-1]["text"].replace(" ", "")) != sum(1 for ch in text if not ch.isspace()):
        return text
    out, seen = [], 0
    for ch in text:
        if ch.isspace():
            out.append(ch)
            continue
        if seen in starts:
            while out and out[-1] == " ":
                out.pop()
            out.append(" | ")
        out.append(ch)
        seen += 1
    return clean("".join(out))


def pick_x_tolerance(pages) -> float:
    """
    Some PDFs set words only ~1pt apart, so pdfplumber's default 3pt merges them
    ("HostplusSuperannuationandPersonalSuper"). Real prose is ~15-18% spaces; if a
    sample comes out far below that, use a tight tolerance instead.
    """
    sample = [p for p in pages[:6]]
    text = " ".join((p.extract_text(x_tolerance=3) or "") for p in sample)
    letters = sum(1 for c in text if not c.isspace())
    if letters < 200:
        return 3.0
    return 0.7 if text.count(" ") / letters < 0.10 else 3.0


def _looks_tabular(rows: list[str], grid: list[list[str | None]]) -> bool:
    """
    pdfplumber also returns shaded call-out boxes and layout frames as 'tables'.
    A real table has short cells; a box holds paragraphs. Boxes are read as prose.
    """
    cells = [clean((c or "").replace("\n", " ")) for row in grid for c in row]
    cells = [c for c in cells if c]
    if not cells:
        return False
    return max(len(c) for c in cells) <= 300 and statistics.mean(len(c) for c in cells) <= 90


def _cells(grid: list[list[str | None]]) -> list[list[str | None]]:
    """Cleaned cells. None (covered by a merged cell) stays distinct from "" (blank)."""
    return [[None if c is None else clean(c.replace("\n", " ")) for c in row] for row in grid]


def _is_spanning_table(grid: list[list[str | None]]) -> bool:
    """
    A real table that also has long full-width cells (footnotes) or wordy
    descriptions, which `_looks_tabular` mistakes for a text box. Fee and tax
    tables look like this: several rows with two or more cells, mostly short.
    """
    multi = [filled for row in _cells(grid) if len(filled := [c for c in row if c]) >= 2]
    return len(multi) >= 3 and statistics.median(len(c) for row in multi for c in row) <= 60


def render_spanning_table(grid: list[list[str | None]]) -> tuple[str, list[str], bool]:
    """
    Returns (caption, rows, is_example). A short title row becomes the caption,
    which the chunker repeats if the table is split. A row whose label cell is
    merged with the row above gets that label, so "$1 per week" and "plus 0.12%"
    both say they are administration fees.
    """
    cells = [r for r in _cells(grid) if any(r)]
    if not cells:
        return "", [], False
    width = max(len(r) for r in cells)
    keep = [i for i in range(width) if any(i < len(r) and r[i] for r in cells)]   # drops border columns
    cells = [[r[i] if i < len(r) else None for i in keep] for r in cells]

    first = [c for c in cells[0] if c]
    is_example = first[0].lower().startswith("example")
    caption = ""
    if len(first) == 1 and len(first[0]) <= 120:
        caption, cells = first[0], cells[1:]

    rows, label = [], ""
    for r in cells:
        filled = [c for c in r if c]
        is_example = is_example or filled[0].lower().startswith("example")
        if r[0] is None and len(filled) >= 2 and label:
            filled = [label, *filled]
        elif r[0] and len(filled) >= 2:
            label = r[0]
        else:
            label = ""                       # a section row or footnote ends the merged label
        rows.append(" | ".join(filled))
    return caption, rows, is_example


def _page_items(page, number: int, x_tol: float = 3.0):
    """Return (lines, tables) for one page. Table text is not repeated in lines."""
    tables = []
    for t in page.find_tables():
        grid = t.extract(x_tolerance=x_tol)
        rows, has_header = render_table_rows(grid)
        if not (rows and len(t.rows) >= 2 and len(t.rows[0].cells) >= 2):
            continue
        if _looks_tabular(rows, grid):
            tables.append((t.bbox, "", rows, False))
        elif _is_spanning_table(grid):
            tables.append((t.bbox, *render_spanning_table(grid)))
    flat = page.filter(_outside([t[0] for t in tables])) if tables else page
    lines = []
    for ln in flat.extract_text_lines(return_chars=True, strip=True, x_tolerance=x_tol):
        text = clean(ln["text"])
        if not text:
            continue
        size, bold = _line_style(ln.get("chars", []))
        text = _mark_columns(text, ln.get("chars", []), size)
        lines.append(_Line(text, size, bold, ln["top"], ln["bottom"], ln["x0"], number))
    return lines, tables


def _furniture_keys(per_page: list[list[_Line]], heights: list[float]) -> set[str]:
    """Normalised text of margin lines that repeat on enough pages to be headers/footers."""
    seen: Counter = Counter()
    for lines, h in zip(per_page, heights):
        keys = {re.sub(r"\d+", "#", ln.text.lower())
                for ln in lines if ln.top < h * _MARGIN or ln.bottom > h * (1 - _MARGIN)}
        seen.update(keys)
    need = max(3, int(0.3 * len(per_page)))
    return {k for k, n in seen.items() if n >= need}


def _is_furniture(ln: _Line, h: float, keys: set[str]) -> bool:
    in_margin = ln.top < h * _MARGIN or ln.bottom > h * (1 - _MARGIN)
    if in_margin and (_PAGE_NO.match(ln.text) or re.sub(r"\d+", "#", ln.text.lower()) in keys):
        return True
    return bool(_LEADERS.search(ln.text))


# --- headings -------------------------------------------------------------------

def _heading_levels(lines: list[_Line]) -> tuple[float, dict[float, int], set[float]]:
    """Body size, {font size: heading level} for sizes clearly above body text, and all body-like sizes."""
    weight: Counter = Counter()
    for ln in lines:
        weight[ln.size] += len(ln.text)
    body = weight.most_common(1)[0][0] if weight else 0.0
    total = sum(weight.values()) or 1
    by_size: dict[float, list[_Line]] = {}
    for ln in lines:
        # A size carrying a big share of all the text is body text (a second body
        # size, footnotes, table text), not a heading level, even if it is bigger
        # than the most common size.
        if ln.size >= body + 1.0 and ln.size >= body * 1.1 and weight[ln.size] / total <= _MAX_HEADING_SHARE:
            by_size.setdefault(ln.size, []).append(ln)
    # A size used by only a few lines on page 1 is the cover title, not a section level.
    sizes = [s for s, ls in by_size.items()
             if not (len(ls) <= 3 and all(x.page == 1 for x in ls))]
    sizes.sort(reverse=True)
    body_sizes = {sz for sz, w in weight.items() if w / total > _MAX_HEADING_SHARE}
    return body, {s: min(2 + i, 4) for i, s in enumerate(sizes)}, body_sizes


def _heading_level(ln: _Line, body: float, levels: dict[float, int], body_sizes: set[float] = frozenset()) -> int:
    if ln.size in levels and len(ln.text) <= 140:
        return levels[ln.size]
    if ln.size >= body + 1.0 and ln.size >= body * 1.1 and ln.size not in body_sizes:
        return 0                      # oversized but not a section level: the cover title
    if (ln.bold and ln.size >= body and len(ln.text) <= 90
            and not ln.text.endswith((".", ",", ";")) and ln.text[:1].isupper()):
        return 5
    return 0


# --- document level -------------------------------------------------------------

def _date_in(text: str) -> str:
    m = _ANY_DATE.search(text)
    if not m:
        return ""
    raw = re.sub(r"(\d)([A-Za-z])", r" ", m.group(0))
    raw = re.sub(r"([A-Za-z])(\d)", r" ", raw)
    return _parse_date(raw)


def _issue_date(cover_lines: list[str], later_lines: list[str]) -> str:
    """
    Date of the document itself, in order of trust: a line saying "issued ...";
    any date on the cover page; a line with a weaker cue ("dated", "effective", ...).
    "As at" dates inside the body (performance figures etc.) are deliberately last.
    """
    for line in cover_lines + later_lines:
        if _ISSUE_CUE.search(line) and (d := _date_in(line)):
            return d
    for line in cover_lines:
        if d := _date_in(line):
            return d
    for line in later_lines:
        if _DATE_CUE.search(line) and (d := _date_in(line)):
            return d
    return ""


def extract_pdf(data: bytes, entry: dict) -> Page:
    """Parse PDF bytes into a Page. `entry` is the manifest row (url, title, fund, ...)."""
    url = entry["url"]
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        meta_title = clean(str((pdf.metadata or {}).get("Title", "") or ""))
        heights = [float(p.height) for p in pdf.pages]
        per_page, per_tables = [], []
        x_tol = pick_x_tolerance(pdf.pages)
        for i, p in enumerate(pdf.pages, 1):
            lines, tables = _page_items(p, i, x_tol)
            per_page.append(lines)
            per_tables.append(tables)

    keys = _furniture_keys(per_page, heights)
    for i, (lines, h) in enumerate(zip(per_page, heights)):
        per_page[i] = [ln for ln in lines if not _is_furniture(ln, h, keys)]

    all_lines = [ln for lines in per_page for ln in lines]
    if not all_lines:
        raise ValueError(f"no extractable text in {url} (scanned PDF? needs OCR)")
    body, levels, body_sizes = _heading_levels(all_lines)

    blocks: list[Block] = []
    stack: list[tuple[int, str]] = []
    example_level = 0                      # heading level that opened the current example, 0 = none

    def path() -> tuple[str, ...]:
        return tuple(t for _, t in stack)

    def flush(units: list[str], page_no: int):
        text = "\n".join(u for u in units if u).strip()
        if text:
            blocks.append(Block("text", text, path(), example_level > 0, page=page_no))

    for page_no, (lines, tables) in enumerate(zip(per_page, per_tables), 1):
        items = [(ln.top, "line", ln) for ln in lines] + [(t[0][1], "table", t[1:]) for t in tables]
        items.sort(key=lambda x: x[0])

        units: list[str] = []
        prev: _Line | None = None
        unit_page = page_no
        for _, kind, payload in items:
            if kind == "table":
                flush(units, unit_page)
                units, prev = [], None
                caption, rows, is_example = payload
                text = "\n".join(([caption] if caption else []) + rows)
                blocks.append(Block("table", text, path(), is_example or example_level > 0,
                                    caption=caption, rows=rows, page=page_no))
                continue
            ln: _Line = payload
            level = _heading_level(ln, body, levels, body_sizes)
            if level:
                # a wrapped heading continues onto the next line at the same level
                if (prev is not None and units == [] and stack and stack[-1][0] == level
                        and prev.size == ln.size and ln.top - prev.bottom < 0.5 * (ln.bottom - ln.top)
                        and prev.heading):
                    stack[-1] = (level, f"{stack[-1][1]} {ln.text}")
                else:
                    flush(units, unit_page)
                    units = []
                    while stack and stack[-1][0] >= level:
                        stack.pop()
                    stack.append((level, ln.text))
                    if example_level and level <= example_level:
                        example_level = 0
                    if re.match(r"(?i)example\b", ln.text):
                        example_level = level
                ln.heading = True
                prev = ln
                continue

            height = max(ln.bottom - ln.top, 1.0)
            new_para = prev is None or prev.heading or (ln.top - prev.bottom) > 0.6 * height
            m = _BULLET.match(ln.text) or _NUMBERED.match(ln.text)
            if m:
                if not units:
                    unit_page = page_no
                units.append("- " + m.group("t"))
            elif new_para and units:
                flush(units, unit_page)
                units, unit_page = [ln.text], page_no
            elif units:
                join = units[-1][:-1] if units[-1].endswith("-") and units[-1][-2:-1].isalpha() else units[-1] + " "
                units[-1] = join + ln.text
            else:
                units, unit_page = [ln.text], page_no
            prev = ln
        flush(units, unit_page)

    skip = [x.lower() for x in (entry.get("skip_sections") or [])]
    if skip:
        blocks = [b for b in blocks if not any(k in h.lower() for h in b.path for k in skip)]
    cover = [ln.text for ln in per_page[0]] if per_page else []
    later = [ln.text for lines in per_page[1:3] for ln in lines]
    fund = str(entry.get("fund") or "").strip()
    title = str(entry.get("title") or meta_title or url.rsplit("/", 1)[-1])
    if fund and fund.lower() not in title.lower():
        title = f"{fund} - {title}"          # the fund name must be in every chunk's header line
    return Page(url=url, source=fund or "PDS", doc_type="product_disclosure_statement", title=title,
                description="", breadcrumb=fund, page_updated=_issue_date(cover, later),
                page_code="", blocks=blocks)
