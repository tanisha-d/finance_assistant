"""
The one place the Chroma collection is opened, so every writer and reader
agrees on the settings.

Cosine distance is set explicitly. Chroma defaults to L2; with normalised
vectors the *ranking* is identical, but L2 distances are not on a scale that
makes a "no relevant source" confidence threshold easy to reason about
(cosine distance 0 = identical, ~1 = unrelated).
"""

from __future__ import annotations

from pathlib import Path

from rag.config import COLLECTION, PERSIST_DIR


def open_collection(persist_dir: Path | str = PERSIST_DIR, name: str = COLLECTION, reset: bool = False):
    import chromadb

    client = chromadb.PersistentClient(path=str(persist_dir))
    if reset:
        try:
            client.delete_collection(name)
        except Exception:        # collection did not exist
            pass
    return client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})
