"""
Australian financial-year helpers (1 July to 30 June).

Labels look like "2026-27". They sort correctly as plain strings, which the
freshness checks rely on ("2025-26" < "2026-27").
"""

from __future__ import annotations

import re
from datetime import date

# "2026-27", "2026–27", "2026–2027". The second part must be the next year,
# which rejects things like "2024-05" (year-month) or "2024–2026" (a span).
_RANGE = re.compile(r"(?<!\d)((?:19|20)\d{2})\s*[‐-―\-/]\s*(20\d{2}|\d{2})(?!\d)")
# ATO prose often says "From 1 July 2026, the cap is ..." without ever writing
# "2026-27". "1 July Y" opens FY Y-(Y+1); "30 June Y" closes FY (Y-1)-Y.
_FROM_1_JULY = re.compile(r"\b1\s+July\s+(20\d{2})\b")
_TO_30_JUNE = re.compile(r"\b30\s+June\s+(20\d{2})\b")


def start_year_label(year: int) -> str:
    return f"{year}-{(year + 1) % 100:02d}"


def fy_label(d: date) -> str:
    return start_year_label(d.year if d.month >= 7 else d.year - 1)


def fy_start(label: str) -> date:
    return date(int(label[:4]), 7, 1)


def find_fy_mentions(text: str) -> list[str]:
    """Sorted, de-duplicated FY labels mentioned in `text`."""
    found: set[str] = set()
    for m in _RANGE.finditer(text):
        y1, y2 = int(m.group(1)), int(m.group(2)[-2:])
        if (y1 + 1) % 100 == y2:
            found.add(start_year_label(y1))
    for m in _FROM_1_JULY.finditer(text):
        found.add(start_year_label(int(m.group(1))))
    for m in _TO_30_JUNE.finditer(text):
        found.add(start_year_label(int(m.group(1)) - 1))
    return sorted(found)
