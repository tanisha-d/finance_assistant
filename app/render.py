"""
What the app shows for an Answer. No Streamlit in here, so it can be tested.
"""

from __future__ import annotations

from rag.chain import Answer, Source

STATUS = {
    "answered": ("Answered from sources", "green"),
    "declined": ("General information only: I can't advise on this", "orange"),
    "not_found": ("Not found in my sources", "gray"),
    "withheld": ("Answer withheld: it failed a safety check", "red"),
}


def markdown_safe(text: str) -> str:
    """Streamlit renders $...$ as maths, which garbles "$10,000 ... $95,000". Escape the dollar signs."""
    return text.replace("$", "\\$")


def source_markdown(s: Source) -> str:
    m = s.metadata
    where = " > ".join(p for p in (m.get("title", ""), m.get("section", "")) if p)
    page = f", page {m['page']}" if m.get("page") else ""
    dated = f", dated {m['effective_date']}" if m.get("effective_date") else ""
    return f"**[{s.number}]** {markdown_safe(where)}{page}  \n{m.get('source', '')} · {s.period}{dated} · [open page]({m['url']})"


def shown_sources(answer: Answer) -> list[Source]:
    """The sources cited, or for a withheld answer the closest matches (as the command line does)."""
    return answer.cited or (answer.retrieved[:3] if answer.status == "withheld" else [])


def how_it_worked(answer: Answer) -> str:
    if any(q.startswith("calculation:") for q in answer.queries):
        return ("This was a calculation. The model only chose which one and copied the numbers from your question. "
                "The rates came from the pages cited and the arithmetic was done in Python.")
    if len(answer.queries) > 1:
        return "Searched separately for: " + "; ".join(f"“{q}”" for q in answer.queries)
    return f"Searched the documents for your question and passed the {len(answer.retrieved)} closest passages to the model."
