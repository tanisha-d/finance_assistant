"""
Per-site extraction profiles.

Each government site wraps its real content in different chrome, so "take
<main>" is wrong for at least one of them (ATO has no <main>). A profile says
where the content lives and which widgets inside it are not content. These
were derived from the live DOM, and the two fixtures in tests/fixtures lock
the behaviour in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from urllib.parse import urlparse


@dataclass(frozen=True)
class SiteProfile:
    source: str                       # value of the `source` metadata field
    doc_type: str
    root: str                         # CSS selector of the content region
    drop: tuple[str, ...] = ()        # widgets inside the region that are not content
    updated: str = ""                 # selector of the "Last updated" element
    quick_code: str = ""              # selector of an ATO-style quick code
    breadcrumb: str = ""              # selector of breadcrumb <li>s
    example_classes: tuple[str, ...] = ("example",)   # containers of illustrative worked examples
    updated_meta: str = ""            # name of a <meta> tag holding the publication date (ISO)
    title_sep: str = ""               # joins the parts of a multi-element <h1>
    use_description: bool = True      # lead the page with its meta description


ATO = SiteProfile(
    source="ATO",
    doc_type="regulator_guidance",
    root="section#content",
    drop=(
        "#breadcrumb-nav", "#content-header", "#content-nav", "#page-qc", "#page-print",
        "[class*=PrintAndDownload]", "[class*=MasterCardNavigation]", "a.button",
        ".visuallyHidden", ".sr-only",
    ),
    updated="[class*=RclPublicationDate]",
    quick_code="#quickCode",
    breadcrumb="#breadcrumb-nav li",
)

MONEYSMART = SiteProfile(
    source="ASIC MoneySmart",
    doc_type="consumer_guidance",
    root="main#mainContent",
    drop=(
        "#hero", "p.last-updated", "ul#onthispage", "#h2-scroll-tracker", "#askContainer",
        ".video", ".endSummary", ".image", ".tooltiptext",
    ),
    updated="p.last-updated",
    example_classes=("left-gradient-box", "example"),
)

RBA = SiteProfile(
    source="RBA",
    doc_type="central_bank",
    root="main, #content, body",
    drop=(".complementary", ".box-enquiries", "a.anchor-pdf"),   # related links, contacts, downloads
    updated="",
    updated_meta="dc.date",
    title_sep=" ",                    # "...November 2026" and "3. Outlook" are separate spans
    use_description=False,            # RBA descriptions only repeat the title
)

_BY_HOST = {
    "ato.gov.au": ATO,
    "moneysmart.gov.au": MONEYSMART,
    "rba.gov.au": RBA,
}


def profile_for(url: str) -> SiteProfile:
    host = (urlparse(url).hostname or "").lower()
    for suffix, prof in _BY_HOST.items():
        if host == suffix or host.endswith("." + suffix):
            return prof
    raise KeyError(f"no site profile for {host!r}; add one in ingest/sites.py")
