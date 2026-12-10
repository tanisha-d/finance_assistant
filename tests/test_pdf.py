"""PDF extraction tests on a PDF built in-process, so no real PDS is needed."""

from datetime import date

import pytest

from ingest.chunking import build_chunks
from ingest.extract import Page
from ingest.pdf import _is_spanning_table, extract_pdf, render_spanning_table, render_table_rows
from ingest.run import process_pdf

TODAY = date(2026, 10, 15)
URL = "https://example.com/fund/pds.pdf"
ENTRY = {"url": URL, "title": "Plan PDS", "fund": "TestFund", "effective_fy": "TODO",
         "topic": "super_fees_and_investment_options", "persona": "Sam"}

H, W = 792, 612


def _esc(t: str) -> str:
    return t.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make_pdf(pages: list[list[tuple]]) -> bytes:
    """
    pages: list of ops lists. ("t", font, size, x, y_from_top, text) draws text,
    ("l", x1, y1, x2, y2) draws a line (y from top). Fonts: "R" regular, "B" bold.
    """
    objs: list[bytes] = []
    n_pages = len(pages)
    first_page_obj = 5
    kids = " ".join(f"{first_page_obj + 2 * i} 0 R" for i in range(n_pages))
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>".encode())
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")
    for i, ops in enumerate(pages):
        stream = []
        for op in ops:
            if op[0] == "t":
                _, font, size, x, y, text = op
                f = "F1" if font == "R" else "F2"
                stream.append(f"BT /{f} {size} Tf {x} {H - y} Td ({_esc(text)}) Tj ET")
            else:
                _, x1, y1, x2, y2 = op
                stream.append(f"0.5 w {x1} {H - y1} m {x2} {H - y2} l S")
        body = "\n".join(stream).encode()
        content_obj = first_page_obj + 2 * i + 1
        objs.append((f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {W} {H}] "
                     f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {content_obj} 0 R >>").encode())
        objs.append(b"<< /Length %d >>\nstream\n" % len(body) + body + b"\nendstream")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + o + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return bytes(out)


def furniture(n: int) -> list[tuple]:
    return [("t", "R", 8, 72, 30, "TestFund Plan PDS - Issued 1 July 2026"),
            ("t", "R", 8, 300, 770, f"Page {n}")]


def grid(x0, y0, col_w, row_h, cols, rows):
    ops = []
    for r in range(rows + 1):
        ops.append(("l", x0, y0 + r * row_h, x0 + cols * col_w, y0 + r * row_h))
    for c in range(cols + 1):
        ops.append(("l", x0 + c * col_w, y0, x0 + c * col_w, y0 + rows * row_h))
    return ops


def cell(x0, y0, col_w, row_h, r, c, text, font="R", size=10):
    return ("t", font, size, x0 + c * col_w + 4, y0 + r * row_h + 15, text)


@pytest.fixture(scope="module")
def pdf_bytes():
    p1 = furniture(1) + [
        ("t", "B", 24, 72, 120, "Plan Product Disclosure Statement"),     # cover title
        ("t", "R", 10, 72, 160, "Issued 1 July 2026 by TestFund Pty Ltd."),
        ("t", "B", 16, 72, 210, "Fees and costs"),
        ("t", "R", 10, 72, 240, "The fees you pay reduce your balance over time. Ask your"),
        ("t", "R", 10, 72, 253, "fund if you are unsure which fees apply to you."),
        ("t", "R", 10, 72, 285, "Fees include:"),
        ("t", "R", 10, 72, 300, "- an investment fee"),
        ("t", "R", 10, 72, 313, "- an administration fee"),
    ]
    p2 = furniture(2) + [
        ("t", "B", 12, 72, 100, "Fee table"),
        ("t", "R", 10, 72, 125, "Fees for each investment option are shown below."),
    ] + grid(72, 150, 130, 24, 3, 3) + [
        cell(72, 150, 130, 24, 0, 0, "Option", "B"), cell(72, 150, 130, 24, 0, 1, "Investment fee", "B"),
        cell(72, 150, 130, 24, 0, 2, "Admin fee", "B"),
        cell(72, 150, 130, 24, 1, 0, "Balanced"), cell(72, 150, 130, 24, 1, 1, "0.62% pa"),
        cell(72, 150, 130, 24, 1, 2, "0.10% pa"),
        cell(72, 150, 130, 24, 2, 0, "Growth"), cell(72, 150, 130, 24, 2, 1, "0.70% pa"),
        cell(72, 150, 130, 24, 2, 2, "0.10% pa"),
        ("t", "B", 12, 72, 260, "Example: fees on a $50,000 balance"),
        ("t", "R", 10, 72, 285, "Sam has a balance of $50,000 and pays $310 in investment fees."),
        ("t", "B", 12, 72, 330, "Switching options"),
        ("t", "R", 10, 72, 355, "You can switch between options at any time online."),
    ]
    p3 = furniture(3) + [
        ("t", "B", 16, 72, 100, "Other costs"),
        ("t", "R", 10, 72, 130, "Switches take effect on the next unit price."),
    ]
    return make_pdf([p1, p2, p3])


@pytest.fixture(scope="module")
def page(pdf_bytes) -> Page:
    return extract_pdf(pdf_bytes, ENTRY)


def test_fund_name_in_title_and_source(page):
    assert page.title == "TestFund - Plan PDS"
    assert page.source == "TestFund"
    assert page.doc_type == "product_disclosure_statement"


def test_issue_date_read_from_cover(page):
    assert page.page_updated == "2026-07-01"


def test_running_header_and_page_numbers_dropped(page):
    assert not any(b.text.strip().startswith("Page ") for b in page.blocks)
    assert not any("TestFund Plan PDS - Issued" in b.text for b in page.blocks)


def test_headings_become_paths(page):
    paths = {b.path for b in page.blocks}
    assert ("Fees and costs",) in paths
    assert ("Fees and costs", "Fee table") in paths          # smaller heading nests under the larger
    assert ("Other costs",) in paths
    assert not any("Plan Product Disclosure Statement" in p for b in page.blocks for p in b.path)


def test_list_stays_with_its_lead_in(page):
    fees = next(b for b in page.blocks if "Fees include:" in b.text)
    assert "- an investment fee" in fees.text and "- an administration fee" in fees.text


def test_wrapped_lines_join_into_one_paragraph(page):
    para = next(b for b in page.blocks if b.text.startswith("The fees you pay"))
    assert "Ask your fund if you are unsure" in para.text


def test_table_rows_are_self_describing(page):
    tbl = next(b for b in page.blocks if b.kind == "table")
    assert "Option: Balanced | Investment fee: 0.62% pa | Admin fee: 0.10% pa" in tbl.rows
    assert "Option: Growth | Investment fee: 0.70% pa | Admin fee: 0.10% pa" in tbl.rows
    assert tbl.page == 2


def test_table_text_not_duplicated_as_paragraph(page):
    text_blocks = " ".join(b.text for b in page.blocks if b.kind == "text")
    assert "0.62% pa" not in text_blocks


def test_example_section_is_flagged_and_ends(page):
    ex = [b for b in page.blocks if b.is_example]
    assert ex and all("$50,000" in b.text for b in ex)
    after = next(b for b in page.blocks if "switch between options" in b.text)
    assert not after.is_example


def test_pages_recorded(page):
    assert next(b for b in page.blocks if b.text.startswith("The fees you pay")).page == 1
    assert next(b for b in page.blocks if "next unit price" in b.text).page == 3


def test_chunks_carry_fund_header_page_and_example_flag(page):
    cs = build_chunks(page, ENTRY, TODAY)
    assert cs and all(c.text.startswith("TestFund - Plan PDS") for c in cs)
    assert all(c.metadata["source"] == "TestFund" and c.metadata["page"] >= 1 for c in cs)
    assert any(c.metadata["is_example"] for c in cs)
    assert not any(c.metadata["is_example"] and "0.62%" in c.text for c in cs)
    assert {c.metadata["effective_date"] for c in cs} == {"2026-07-01"}


def test_process_pdf_reports(pdf_bytes):
    chunks, info = process_pdf(pdf_bytes, ENTRY, TODAY)
    assert info["chunks"] == len(chunks) and info["tables"] >= 1 and info["examples"] >= 1
    assert not any("issue date" in w for w in info["warnings"])


def test_pdf_without_text_is_loud():
    blank = make_pdf([[("l", 10, 10, 100, 10)]])
    with pytest.raises(ValueError, match="no extractable text"):
        extract_pdf(blank, ENTRY)


def test_render_table_rows_drops_empty_and_handles_merged_cells():
    rows, header = render_table_rows([["Fee", "Amount", None], ["Admin", "$1", ""], [None, None, None],
                                      ["Switch", "", None]])
    assert header and rows == ["Fee: Admin | Amount: $1", "Fee: Switch"]


# The shape of a real PDS fee summary: border columns, a title row, a label cell
# merged over two rows, and a footnote far longer than any ordinary cell.
FEE_GRID = [
    [None, "", None, None, None],
    ["", "Fees and costs summary\nTestFund Balanced option", None, None, ""],
    ["", "Type of fee or\ncost", "Amount", "How and when paid", ""],
    [None, "Ongoing annual fees and costs1", None, None, None],
    [None, "Administration\nfees and costs", "$1 per week", "Deducted monthly.", None],
    [None, None, "Plus 0.12% p.a.", "Deducted monthly from your balance.", None],
    [None, "Investment fees", "0.47% p.a.", "Deducted from returns.", None],
    [None, "1If your balance is low, fees are capped. " * 12, None, None, None],
]


def test_fee_table_with_long_footnote_is_a_table():
    assert _is_spanning_table(FEE_GRID)
    assert not _is_spanning_table([["A shaded box " * 20, None], ["with paragraphs " * 20, None]])


def test_spanning_table_keeps_title_and_merged_labels():
    caption, rows, is_example = render_spanning_table(FEE_GRID)
    assert caption == "Fees and costs summary TestFund Balanced option" and not is_example
    assert "Administration fees and costs | $1 per week | Deducted monthly." in rows
    assert "Administration fees and costs | Plus 0.12% p.a. | Deducted monthly from your balance." in rows
    assert "Investment fees | 0.47% p.a. | Deducted from returns." in rows
    assert rows[-1].startswith("1If your balance is low")


def test_example_table_is_flagged():
    grid = [["Example of annual fees " * 8, None], ["Admin", "$52"], ["Investment", "0.47%"]]
    assert render_spanning_table(grid)[2]
    grid = [["", "Balance of $50,000"], ["Example - Balanced option", "Balance of $50,000"]]
    assert render_spanning_table(grid)[2]
