"""ChromaDB client wrapper.

Centralizes all ChromaDB interactions so the rest of the app works with
our own `Chunk` model, not Chroma's raw dict format. This also lets us
swap vector databases later without touching the retrieval/generation
code.
"""
from __future__ import annotations

import logging
from functools import lru_cache

import chromadb
from chromadb.api import ClientAPI
from chromadb.config import Settings as ChromaSettings

from app.config import settings
from app.models import Chunk, ChunkLevel

log = logging.getLogger(__name__)


@lru_cache
def get_client() -> ClientAPI:
    """Connect to ChromaDB (remote over HTTP in Docker, or embedded locally)."""
    if settings.chroma_host in ("", "localhost") and settings.chroma_port == 0:
        # Embedded mode for tests / notebooks
        return chromadb.PersistentClient(path="data/chroma", settings=ChromaSettings(anonymized_telemetry=False))
    return chromadb.HttpClient(
        host=settings.chroma_host,
        port=settings.chroma_port,
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def get_collection():
    client = get_client()
    return client.get_or_create_collection(
        name=settings.chroma_collection,
        metadata={"hnsw:space": "cosine"},
    )


def upsert_chunks(chunks: list[Chunk], embeddings: list[list[float]]) -> None:
    """Insert or update chunks with their embeddings."""
    if not chunks:
        return
    collection = get_collection()
    collection.upsert(
        ids=[c.id for c in chunks],
        embeddings=embeddings,
        documents=[c.text for c in chunks],
        metadatas=[_chunk_to_metadata(c) for c in chunks],
    )
    log.info("upserted %d chunks to chroma", len(chunks))


def query_by_embedding(
    embedding: list[float],
    top_k: int,
    paper_id: str | None = None,
    level: ChunkLevel = ChunkLevel.CHUNK,
) -> list[tuple[Chunk, float]]:
    """Vector search. Returns (chunk, similarity_score) pairs.

    Score is 1 - distance, so higher is more similar.
    """
    collection = get_collection()
    where: dict = {"level": level.value}
    if paper_id:
        where["paper_id"] = paper_id

    # Multiple conditions on a Chroma `where` need $and.
    if len(where) > 1:
        where = {"$and": [{k: v} for k, v in where.items()]}

    res = collection.query(
        query_embeddings=[embedding],
        n_results=top_k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    ids = res["ids"][0]
    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0]

    out: list[tuple[Chunk, float]] = []
    for cid, doc, meta, dist in zip(ids, docs, metas, dists, strict=True):
        chunk = _metadata_to_chunk(cid, doc, meta)
        out.append((chunk, 1.0 - float(dist)))
    return out


def get_paper_summary(paper_id: str) -> Chunk | None:
    """Fetch the pre-computed paper-level summary chunk."""
    collection = get_collection()
    res = collection.get(
        where={"$and": [{"paper_id": paper_id}, {"level": ChunkLevel.PAPER.value}]},
        include=["documents", "metadatas"],
    )
    if not res["ids"]:
        return None
    return _metadata_to_chunk(res["ids"][0], res["documents"][0], res["metadatas"][0])


def get_section_summaries(paper_id: str) -> list[Chunk]:
    """Fetch all section-level summary chunks for a paper, ordered."""
    collection = get_collection()
    res = collection.get(
        where={"$and": [{"paper_id": paper_id}, {"level": ChunkLevel.SECTION.value}]},
        include=["documents", "metadatas"],
    )
    chunks = [
        _metadata_to_chunk(cid, doc, meta)
        for cid, doc, meta in zip(res["ids"], res["documents"], res["metadatas"], strict=True)
    ]
    chunks.sort(key=lambda c: c.index)
    return chunks


def get_all_chunks(paper_id: str) -> list[Chunk]:
    """Fetch every raw chunk for a paper, in order."""
    collection = get_collection()
    res = collection.get(
        where={"$and": [{"paper_id": paper_id}, {"level": ChunkLevel.CHUNK.value}]},
        include=["documents", "metadatas"],
    )
    chunks = [
        _metadata_to_chunk(cid, doc, meta)
        for cid, doc, meta in zip(res["ids"], res["documents"], res["metadatas"], strict=True)
    ]
    chunks.sort(key=lambda c: c.index)
    return chunks


def _chunk_to_metadata(c: Chunk) -> dict:
    # Chroma metadata values must be scalars (str | int | float | bool).
    return {
        "paper_id": c.paper_id,
        "level": c.level.value,
        "section": c.section or "",
        "page": c.page if c.page is not None else -1,
        "index": c.index,
        "summary": c.summary or "",
    }


def _metadata_to_chunk(cid: str, doc: str, meta: dict) -> Chunk:
    return Chunk(
        id=cid,
        paper_id=meta["paper_id"],
        level=ChunkLevel(meta["level"]),
        text=doc,
        section=meta["section"] or None,
        page=meta["page"] if meta["page"] != -1 else None,
        index=int(meta.get("index", 0)),
        summary=meta["summary"] or None,
    )
