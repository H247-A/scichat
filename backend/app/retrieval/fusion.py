"""RRF fusion — extracted to a tiny module so tests can import it without
dragging in sentence-transformers (which the full retrieval pipeline loads)."""
from __future__ import annotations

from collections import defaultdict

from app.models import Chunk

# RRF's k parameter — standard value from the literature. Controls how
# aggressively rank #1 outweighs rank #10. 60 is the Elastic default.
RRF_K = 60


def rrf_fuse(
    semantic: list[tuple[Chunk, float]],
    lexical: list[tuple[Chunk, float]],
) -> list[tuple[Chunk, float]]:
    """Reciprocal Rank Fusion. Higher fused score = better."""
    fused_scores: dict[str, float] = defaultdict(float)
    chunk_lookup: dict[str, Chunk] = {}

    for rank, (chunk, _) in enumerate(semantic):
        fused_scores[chunk.id] += 1.0 / (RRF_K + rank + 1)
        chunk_lookup[chunk.id] = chunk

    for rank, (chunk, _) in enumerate(lexical):
        fused_scores[chunk.id] += 1.0 / (RRF_K + rank + 1)
        chunk_lookup[chunk.id] = chunk

    return sorted(
        [(chunk_lookup[cid], score) for cid, score in fused_scores.items()],
        key=lambda x: x[1],
        reverse=True,
    )
