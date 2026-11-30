"""
Embedding models behind one tiny interface: embed_documents / embed_query.

`bge` is the real model (Hugging Face, runs locally). `hash` is a deterministic
bag-of-words stand-in with NO semantic understanding. It exists so the whole
pipeline can be exercised offline (tests, CI, machines without the model
downloaded). Never evaluate retrieval quality with it.

Documents and queries are embedded differently on purpose: BGE v1.5 is trained
so that *queries* carry an instruction prefix and *passages* do not.
"""

from __future__ import annotations

import math
import re
import zlib

from rag.config import EMBED_MODEL

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class BgeEmbeddings:
    def __init__(self, model_name: str = EMBED_MODEL, batch_size: int = 32, device: str | None = None):
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer   # heavy import, lazily
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vecs = self._load().encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True,
            show_progress_bar=len(texts) > 64,
        )
        return vecs.tolist()

    def embed_query(self, text: str) -> list[float]:
        vec = self._load().encode(BGE_QUERY_PREFIX + text, normalize_embeddings=True)
        return vec.tolist()


_TOKEN = re.compile(r"[a-z0-9$%]+")


class HashingEmbeddings:
    """Deterministic lexical stand-in. crc32 (not hash()) so it is stable across runs."""

    model_name = "hashing-bow"

    def __init__(self, dim: int = 512):
        self.dim = dim

    @staticmethod
    def _tokens(text: str) -> list[str]:
        out = []
        for t in _TOKEN.findall(text.lower()):
            if len(t) > 3 and t.endswith("s"):      # crude plural folding
                t = t[:-1]
            out.append(t)
        return out

    def _embed(self, text: str) -> list[float]:
        counts: dict[int, int] = {}
        for t in self._tokens(text):
            i = zlib.crc32(t.encode()) % self.dim
            counts[i] = counts.get(i, 0) + 1
        vec = [0.0] * self.dim
        for i, c in counts.items():
            vec[i] = 1.0 + math.log(c)
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def get_embeddings(kind: str = "bge"):
    if kind == "bge":
        return BgeEmbeddings()
    if kind == "hash":
        return HashingEmbeddings()
    raise ValueError(f"unknown embedder {kind!r} (expected 'bge' or 'hash')")
