"""
Phase 1 ingestion: one ATO page -> chunks -> embeddings -> Chroma.

Deliberately handles a single source. Generalise only after this works
and you have retrieval scores against eval_questions.csv (Q001-Q005).

Install:
    pip install langchain langchain-community langchain-huggingface \
                chromadb sentence-transformers beautifulsoup4 requests

Run:
    python ingest_ato.py
"""

from datetime import date
import hashlib
import requests
from bs4 import BeautifulSoup

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document


# --- Config -----------------------------------------------------------------

SOURCE_URL = (
    "https://www.ato.gov.au/individuals-and-families/super-for-individuals-"
    "and-families/super/growing-your-super/super-contributions-too-much-"
    "can-mean-extra-tax/concessional-contributions-cap"
)

# The financial year the figures on the page apply to. Set this by READING
# the page, not by assuming. This is the field the freshness eval depends on.
EFFECTIVE_FY = "TODO-set-after-reading-page"   # e.g. "2026-27"

DOC_TYPE = "regulator_guidance"
SOURCE_NAME = "ATO"

PERSIST_DIR = "./chroma_db"
COLLECTION = "au_finance"

EMBED_MODEL = "BAAI/bge-base-en-v1.5"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


# --- Fetch ------------------------------------------------------------------

def fetch_html(url: str) -> str:
    resp = requests.get(
        url,
        timeout=30,
        headers={"User-Agent": "au-finance-rag/0.1 (portfolio project)"},
    )
    resp.raise_for_status()
    return resp.text


def extract_sections(html: str):
    """
    Return [(heading, text)] so each chunk can carry the heading it came from.

    Section-aware splitting beats blind character splitting on regulator pages,
    where headings ("Exceeding the cap") carry most of the retrieval signal.
    Inspect the real markup and adjust the selectors below - every site differs.
    """
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
        tag.decompose()

    main = soup.find("main") or soup.find("article") or soup.body
    if main is None:
        raise RuntimeError("Could not locate main content - inspect the markup.")

    sections = []
    current_heading = "Introduction"
    buffer: list[str] = []

    for el in main.find_all(["h1", "h2", "h3", "p", "li", "td", "th"]):
        if el.name in ("h1", "h2", "h3"):
            if buffer:
                sections.append((current_heading, "\n".join(buffer)))
                buffer = []
            current_heading = el.get_text(strip=True)
        else:
            text = el.get_text(" ", strip=True)
            if text:
                buffer.append(text)

    if buffer:
        sections.append((current_heading, "\n".join(buffer)))

    return [(h, t) for h, t in sections if len(t) > 50]


# --- Chunk ------------------------------------------------------------------

def build_documents(sections, retrieved_on: str) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    docs: list[Document] = []
    for heading, text in sections:
        for i, chunk in enumerate(splitter.split_text(text)):
            # Prefixing the heading gives the embedding model context it would
            # otherwise lose once the chunk is detached from the page.
            content = f"{heading}\n\n{chunk}"

            uid = hashlib.sha256(
                f"{SOURCE_URL}|{heading}|{i}".encode()
            ).hexdigest()[:16]

            docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "chunk_id": uid,
                        "source": SOURCE_NAME,
                        "url": SOURCE_URL,
                        "section": heading,
                        "doc_type": DOC_TYPE,
                        "effective_fy": EFFECTIVE_FY,
                        "retrieved_on": retrieved_on,
                        "topic": "super_contributions",
                    },
                )
            )
    return docs


# --- Index ------------------------------------------------------------------

def index_documents(docs: list[Document]) -> Chroma:
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )

    store = Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=PERSIST_DIR,
    )

    # Deterministic IDs make re-runs idempotent instead of duplicating chunks.
    store.add_documents(docs, ids=[d.metadata["chunk_id"] for d in docs])
    return store


# --- Smoke test -------------------------------------------------------------

SMOKE_QUERIES = [
    "What is the concessional contributions cap this financial year?",
    "Do employer SG contributions count toward the concessional cap?",
    "What happens if I exceed the concessional cap?",
    "Difference between concessional and non-concessional contributions",
    "Can I carry forward unused concessional cap?",
]


def smoke_test(store: Chroma, k: int = 3) -> None:
    for q in SMOKE_QUERIES:
        print(f"\n{'=' * 70}\nQ: {q}")
        for rank, (doc, score) in enumerate(
            store.similarity_search_with_score(q, k=k), start=1
        ):
            print(f"\n  [{rank}] score={score:.4f} "
                  f"section={doc.metadata['section']!r} "
                  f"fy={doc.metadata['effective_fy']}")
            print(f"      {doc.page_content[:200].replace(chr(10), ' ')}...")


def main() -> None:
    retrieved_on = date.today().isoformat()

    print(f"Fetching {SOURCE_URL}")
    sections = extract_sections(fetch_html(SOURCE_URL))
    print(f"Extracted {len(sections)} sections")

    docs = build_documents(sections, retrieved_on)
    print(f"Built {len(docs)} chunks")

    store = index_documents(docs)
    print(f"Indexed into {PERSIST_DIR} (collection={COLLECTION!r})")

    smoke_test(store)


if __name__ == "__main__":
    main()
