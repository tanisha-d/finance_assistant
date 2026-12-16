"""
Central configuration and the chunk metadata schema.

The metadata schema is the most important thing in this file. Retrofitting
metadata across an already-built corpus is painful, so every ingestion script
produces the same fields from day one.
"""

from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib

# --- Paths ------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "sources.yaml"
RAW_DIR = ROOT / "data" / "raw"
EVAL_PATH = ROOT / "data" / "eval_questions.csv"
PERSIST_DIR = ROOT / "chroma_db"

# --- Models -----------------------------------------------------------------

EMBED_MODEL = "BAAI/bge-base-en-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-base"   # Phase 5.5 only

COLLECTION = "au_finance"

# --- Chunking ---------------------------------------------------------------
# Starting values. These are eval experiment variables, not settled choices -
# see PROJECT.md section 6.

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
MIN_SECTION_CHARS = 250    # smaller sibling sections are merged into the next one
TABLE_MAX_CHARS = 1000     # tables up to this size stay in a single chunk

# --- Retrieval --------------------------------------------------------------

TOP_K = 5                # chunks passed to the prompt
CANDIDATE_K = 30         # retrieved before reranking (Phase 5.5)
# Chunks further than this cosine distance are ignored; if none are left the chain
# says it found nothing. Only a backstop for clearly unrelated questions: on- and
# off-topic distances overlap (PROJECT.md s15).
MAX_DISTANCE = 0.45

# --- Generation -------------------------------------------------------------

ANSWER_MODEL = "openai/gpt-oss-120b"   # open-weight model, hosted by Groq
ANSWER_BASE_URL = "https://api.groq.com/openai/v1"
ANSWER_MAX_TOKENS = 1500               # includes the model's reasoning tokens

# --- Agent (multihop) -------------------------------------------------------

MAX_SUBQUERIES = 3
# Assumptions the calculator states when the question does not give them
ASSUMED_LOAN_RATE = 0.06
ASSUMED_LOAN_YEARS = 30
ASSUMED_BALANCE = 50_000
ASSUMED_RETURN = 0.07
CURRENT_RATE_SECTION = "Current cash rate"   # section name of the RBA snapshot chunk
MULTIHOP_K = 8           # chunks per search when there are two; Hostplus's fee table ranks 7th


@dataclass
class ChunkMetadata:
    """
    Metadata attached to every chunk. Chroma requires flat scalar values,
    so no nested structures.

    Fields exist for specific reasons:
      source, url, section  -> citation back to a specific paragraph
      effective_fy          -> freshness filtering and answer labelling
      retrieved_on          -> staleness detection on the corpus itself
      doc_type, topic       -> metadata pre-filtering during retrieval
    """

    chunk_id: str
    source: str            # "ATO", "ASIC MoneySmart", "RBA", ...
    url: str
    section: str           # heading the chunk came from
    doc_type: str          # regulator_guidance | consumer_guidance | ...
    topic: str             # super_contributions | home_buying | ...
    effective_fy: str      # "2026-27": the period the page is current for; never "n/a" for ingested pages
    retrieved_on: str      # ISO date the source was fetched

    # --- optional context ---
    title: str = ""            # page title
    breadcrumb: str = ""       # "Parent > Child" trail from the source site
    persona: str = ""          # Sam | Priya | Both
    # How effective_fy was decided: manifest | page_text | retrieved | none.
    # "retrieved" = the page names only past years (start dates, rule-change
    # boundaries), so it is tagged current as at the fetch date.
    # "n/a" with source "none" means the page states no financial year at all.
    fy_source: str = ""
    fy_mentions: str = ""      # comma-separated FY labels found in THIS chunk
    page_updated: str = ""     # ISO date from the page's own "Last updated"
    page_code: str = ""        # ATO quick code, e.g. QC19749
    content_type: str = "text"  # text | table
    page: int = 0              # PDFs only: 1-based page the chunk starts on (for citations)
    chunk_index: int = 0
    # Worked examples carry illustrative figures (e.g. a fictional "Sam's"
    # cap history). They must not be cited as the rule, so they are flagged.
    is_example: bool = False
    # Date of the data: the page's own "Last updated" (else the fetch date); for
    # the RBA, the decision's effective date.
    # For time-sensitive sources that get re-scraped (e.g. the RBA cash rate).
    # Older snapshots stay in the index with is_current=False, so retrieval
    # can filter to the current value without losing history.
    effective_date: str = ""
    is_current: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


def make_chunk_id(url: str, section: str, index: int) -> str:
    """
    Deterministic chunk ID so re-ingesting updates rows rather than
    duplicating them.
    """
    return hashlib.sha256(
        f"{url}|{section}|{index}".encode()
    ).hexdigest()[:16]
