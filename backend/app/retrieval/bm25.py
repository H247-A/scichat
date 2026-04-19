"""BM25 keyword retrieval.

We build one BM25 index per paper, lazily, and cache it in memory. For a
portfolio project this is fine; for production you'd persist the index
alongside the vectors. BM25 complements semantic search — it catches
exact-term matches ("BLEU-4", "lambda", model names) that embeddings can
mis-rank.
"""
from __future__ import annotations

import re
from functools import lru_cache

from rank_bm25 import BM25Okapi

from app.models import Chunk
from app.storage import chroma


def _tokenize(text: str) -> list[str]:
    # Lowercase + split on non-alphanumeric. Keeps numbers and hyphenated
    # terms intact enough for BM25's purposes.
    return re.findall(r"[a-z0-9]+", text.lower())


class _PaperBM25:
    """BM25 index for one paper's CHUNK-level docs."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        tokenized = [_tokenize(c.text) for c in chunks]
        # Guard against empty papers to keep BM25Okapi from choking.
        self._bm25 = BM25Okapi(tokenized) if tokenized else None

    def query(self, question: str, top_k: int) -> list[tuple[Chunk, float]]:
        if self._bm25 is None or not self._chunks:
            return []
        scores = self._bm25.get_scores(_tokenize(question))
        indexed = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
        return [(self._chunks[i], float(s)) for i, s in indexed if s > 0]


@lru_cache(maxsize=32)
def _index_for(paper_id: str) -> _PaperBM25:
    """Build (and cache) a BM25 index for a paper from ChromaDB."""
    return _PaperBM25(chroma.get_all_chunks(paper_id))


def search(question: str, paper_id: str, top_k: int) -> list[tuple[Chunk, float]]:
    return _index_for(paper_id).query(question, top_k)


def invalidate(paper_id: str) -> None:
    """Call after re-ingesting a paper so the cached index rebuilds."""
    _index_for.cache_clear()  # simple; we don't have enough papers to need finer-grained
