"""Cross-encoder reranking.

After we pull top-N chunks with hybrid retrieval, we rerank them with a
cross-encoder — a model that scores (question, chunk) pairs directly
rather than comparing pre-computed embeddings. Slower per pair but
dramatically more accurate. We only rerank ~10-20 candidates so the cost
is bounded.

This is the single biggest quality lever in the whole pipeline. Skipping
it is the #1 reason toy RAG systems hallucinate.
"""
from __future__ import annotations

import logging
from functools import lru_cache

from sentence_transformers import CrossEncoder

from app.config import settings
from app.models import Chunk, RetrievedChunk

log = logging.getLogger(__name__)


@lru_cache
def _model() -> CrossEncoder:
    log.info("loading cross-encoder: %s", settings.reranker_model)
    return CrossEncoder(settings.reranker_model, device="cpu")


def rerank(
    question: str,
    candidates: list[tuple[Chunk, float]],
    top_k: int,
) -> list[RetrievedChunk]:
    """Score each (question, chunk) pair with the cross-encoder.

    Returns RetrievedChunk objects sorted by reranker score, truncated to
    top_k. The original retrieval score is discarded — the cross-encoder
    output is what matters now.
    """
    if not candidates:
        return []

    pairs = [[question, c.text] for c, _ in candidates]
    scores = _model().predict(pairs, show_progress_bar=False)

    reranked = sorted(
        [RetrievedChunk(chunk=c, score=float(s)) for (c, _), s in zip(candidates, scores, strict=True)],
        key=lambda r: r.score,
        reverse=True,
    )
    return reranked[:top_k]
