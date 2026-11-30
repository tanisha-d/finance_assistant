"""
Retrieval strategies: dense (embeddings), keyword (BM25) and hybrid.

Hybrid runs both searches and merges them with Reciprocal Rank Fusion: a chunk
scores 1/(60 + rank) in each list it appears in, and the scores are added. Only
ranks are used, so cosine distances and BM25 scores never need to be put on the
same scale.

Every search returns [(document, metadata, cosine distance or None)], best first.
"""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

RRF_K = 60       # the usual constant; larger values flatten the gap between ranks
POOL = 50        # candidates taken from each search before fusing

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be been but by can do does for from has have how i if in is it its me my "
    "of on or should so that the their them there these they this to was what when where which "
    "who will with would you your".split())


def search_filter(include_examples: bool = False) -> dict:
    """Worked examples are excluded by default: their figures are illustrative, never the rule."""
    where: dict = {"is_current": True}
    if not include_examples:
        where = {"$and": [where, {"is_example": False}]}
    return where


def dense_search(coll, embedder, question: str, k: int = 5, include_examples: bool = False):
    res = coll.query(query_embeddings=[embedder.embed_query(question)], n_results=k,
                     where=search_filter(include_examples), include=["documents", "metadatas", "distances"])
    return list(zip(res["documents"][0], res["metadatas"][0], res["distances"][0]))


def tokenize(text: str) -> list[str]:
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text.lower())      # "$32,500" and "32500" match
    return [t for t in _TOKEN.findall(text) if t not in _STOPWORDS]


class KeywordIndex:
    """BM25 over the same chunks dense search can see. Built in memory from the collection."""

    def __init__(self, coll, include_examples: bool = False):
        res = coll.get(where=search_filter(include_examples), include=["documents", "metadatas"])
        self.docs = res["documents"]
        self.metas = res["metadatas"]
        tokens = [tokenize(d) for d in self.docs]
        self.terms = [set(t) for t in tokens]
        self.bm25 = BM25Okapi(tokens) if tokens else None

    def search(self, question: str, k: int = 5):
        query = tokenize(question)
        if not self.bm25 or not query:
            return []
        scores = self.bm25.get_scores(query)
        matching = [i for i, terms in enumerate(self.terms) if terms.intersection(query)]
        matching.sort(key=lambda i: (-scores[i], self.metas[i]["chunk_id"]))
        return [(self.docs[i], self.metas[i], None) for i in matching[:k]]


def fuse(rankings: list[list[str]], c: int = RRF_K) -> list[str]:
    """Reciprocal Rank Fusion of ranked id lists; ties keep first-seen order."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1 / (c + rank)
    return sorted(scores, key=lambda item: -scores[item])


def hybrid_search(coll, embedder, keywords: KeywordIndex, question: str, k: int = 5,
                  include_examples: bool = False, pool: int = POOL):
    """`keywords` must have been built with the same include_examples setting."""
    pool = max(pool, k)
    dense = dense_search(coll, embedder, question, pool, include_examples)
    sparse = keywords.search(question, pool)
    hits = {m["chunk_id"]: (d, m, dist) for d, m, dist in sparse}
    hits.update({m["chunk_id"]: (d, m, dist) for d, m, dist in dense})     # keeps the distance
    order = fuse([[m["chunk_id"] for _, m, _ in dense], [m["chunk_id"] for _, m, _ in sparse]])
    return [hits[i] for i in order[:k]]
