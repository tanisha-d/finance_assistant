"""Load the curated discovered_*.yaml manifests into one list of pages to ingest."""

from __future__ import annotations

from pathlib import Path

import yaml

from rag.config import ROOT

CONFIG_DIR = ROOT / "config"


def is_pdf(url: str) -> bool:
    return url.lower().split("?")[0].endswith(".pdf") or ".pdf." in url.lower().split("?")[0]


def load_manifest(paths: list[Path] | None = None) -> tuple[list[dict], list[str]]:
    """Return (entries to ingest, warnings). Only `include: true` rows, de-duplicated by URL."""
    paths = paths or sorted(CONFIG_DIR.glob("discovered_*.yaml"))
    entries: list[dict] = []
    warnings: list[str] = []
    seen: set[str] = set()
    for p in paths:
        data = yaml.safe_load(Path(p).read_text(encoding="utf-8")) or {}
        for row in data.get("pages", []) or []:
            if not row.get("include"):
                continue
            url = row["url"]
            if url in seen:
                warnings.append(f"duplicate URL skipped ({Path(p).name}): {url}")
                continue
            seen.add(url)
            entries.append({**row, "_manifest": Path(p).name})
    return entries, warnings
