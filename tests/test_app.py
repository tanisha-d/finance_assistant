from pathlib import Path

from app.render import how_it_worked, markdown_safe, shown_sources, source_markdown
from rag.chain import Answer, Source

META = {"source": "ATO", "title": "Concessional contributions cap", "section": "About", "url": "https://x/y",
        "effective_fy": "2026-27", "effective_date": "2026-07-02"}


def src(n=1, **extra):
    return Source(n, "text", {**META, **extra}, 0.2)


def test_dollar_signs_are_escaped_so_they_are_not_read_as_maths():
    assert markdown_safe("$10,000 to $95,000") == "\\$10,000 to \\$95,000"


def test_source_line_names_page_year_and_link():
    line = source_markdown(src(2, page=9))
    assert "**[2]**" in line and "page 9" in line and "FY 2026-27" in line and "(https://x/y)" in line
    assert ", page" not in source_markdown(src(1))


def test_withheld_answers_show_closest_matches_others_show_citations():
    cited, other = src(1), src(2)
    assert shown_sources(Answer("q", "t", "answered", cited=[cited], retrieved=[cited, other])) == [cited]
    assert shown_sources(Answer("q", "t", "withheld", retrieved=[cited, other])) == [cited, other]
    assert shown_sources(Answer("q", "t", "not_found")) == []


def test_how_it_worked_describes_each_path():
    assert "calculation" in how_it_worked(Answer("q", "t", "answered", queries=["calculation: cap_room(contributed=1)"]))
    assert "separately" in how_it_worked(Answer("q", "t", "answered", queries=["a", "b"]))
    assert "closest passages" in how_it_worked(Answer("q", "t", "answered", retrieved=[src()]))


def test_page_loads_without_the_model():
    from streamlit.testing.v1 import AppTest

    root = Path(__file__).resolve().parent.parent
    at = AppTest.from_file(str(root / "app" / "streamlit_app.py"), default_timeout=30).run()
    assert not at.exception
    assert at.title[0].value == "Australian finance assistant"
