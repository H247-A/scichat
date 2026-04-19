"""Hybrid retrieval — semantic (dense) + BM25 (sparse) via Reciprocal Rank Fusion.

Why RRF? Semantic scores (cosine similarity) and BM25 scores are on
different scales and can't be added directly. RRF sidesteps this by
working on ranks only: if a chunk is ranked #1 by semantic and #3 by
BM25, it gets 1/(1+k) + 1/(3+k) in the final score. Simple, robust, and
what Elastic/Weaviate/Vespa all use under the hood.

The fused list then gets reranked by the cross-encoder for final top-K.
"""
from __future__ import annotations

import logging

from app.config import settings
from app.ingest.embedder import embed_one
from app.models import ChunkLevel, RetrievedChunk
from app.retrieval import bm25, reranker
from app.retrieval.fusion import rrf_fuse
from app.storage import chroma

log = logging.getLogger(__name__)


def retrieve(question: str, paper_id: str) -> list[RetrievedChunk]:
    """Full retrieval: semantic + BM25 → RRF fusion → cross-encoder rerank.

    Returns top `rerank_top_k` chunks for the generation step.
    """
    top_k = settings.retrieval_top_k

    # 1. Semantic search
    q_embed = embed_one(question)
    semantic_hits = chroma.query_by_embedding(
        q_embed, top_k=top_k, paper_id=paper_id, level=ChunkLevel.CHUNK,
    )

    # 2. Keyword search
    lexical_hits = bm25.search(question, paper_id, top_k=top_k)

    log.debug(
        "retrieve paper=%s sem=%d lex=%d",
        paper_id, len(semantic_hits), len(lexical_hits),
    )

    # 3. Fuse with RRF
    fused = rrf_fuse(semantic_hits, lexical_hits)[: top_k + 5]  # slight over-fetch for the reranker

    # 4. Cross-encoder rerank → final top_k
    return reranker.rerank(question, fused, top_k=settings.rerank_top_k)
