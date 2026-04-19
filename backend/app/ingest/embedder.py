"""Embedding model wrapper.

sentence-transformers loads a torch model on import. We load once per
process, cache globally, and expose a simple `embed(texts) -> vectors`.
"""
from __future__ import annotations

import logging
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.config import settings

log = logging.getLogger(__name__)


@lru_cache
def _model() -> SentenceTransformer:
    log.info("loading embedding model: %s", settings.embedding_model)
    # device="cpu" is the default but make it explicit for clarity.
    return SentenceTransformer(settings.embedding_model, device="cpu")


def embed(texts: list[str]) -> list[list[float]]:
    """Encode texts into unit-normalized embeddings (suitable for cosine)."""
    if not texts:
        return []
    vectors = _model().encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=32,
    )
    return vectors.tolist()


def embed_one(text: str) -> list[float]:
    return embed([text])[0]
