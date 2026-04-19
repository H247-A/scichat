"""Chunk extracted sections into token-sized pieces.

We use a recursive-split strategy: try to keep paragraphs whole; if too
long, fall back to sentences; if still too long, fall back to token-count
slicing. This preserves local context and avoids chopping mid-thought.

Token counting uses tiktoken (cl100k_base) — a reasonable proxy across
modern models. Chunks are sized by tokens, not characters, because that's
what LLM context windows actually care about.
"""
from __future__ import annotations

import re
import uuid

import tiktoken

from app.config import settings
from app.ingest.pdf import Section
from app.models import Chunk, ChunkLevel


class _WordTokenizer:
    """Whitespace-preserving word tokenizer used when tiktoken is unavailable.

    Encodes to word indices, decodes by joining with spaces. Token counts
    approximate GPT-4 tokens at a ratio of roughly 1.3x, which is close
    enough for chunking decisions — the chunk size knob becomes "~300 words"
    instead of "400 tokens." Good enough for offline/test environments.
    """

    def __init__(self) -> None:
        self._words: list[str] = []

    def encode(self, text: str) -> list[int]:
        self._words = text.split()
        return list(range(len(self._words)))

    def decode(self, ids: list[int]) -> str:
        return " ".join(self._words[i] for i in ids if 0 <= i < len(self._words))


def _get_encoder():
    """Load tiktoken; fall back to word tokenizer if offline/uncached."""
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:  # noqa: BLE001
        return _WordTokenizer()


_enc = _get_encoder()


def _n_tokens(text: str) -> int:
    return len(_enc.encode(text))


def _split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]


def _split_sentences(text: str) -> list[str]:
    # Lightweight sentence splitter — avoids adding spaCy for one function.
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
    return [s.strip() for s in sentences if s.strip()]


def _greedy_pack(pieces: list[str], max_tokens: int, overlap_tokens: int) -> list[str]:
    """Greedy packing: fill each chunk up to max_tokens, then carry overlap
    forward by a few pieces.
    """
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for piece in pieces:
        piece_tokens = _n_tokens(piece)

        # Edge case: one piece is already too big. Hard-split on tokens.
        if piece_tokens > max_tokens:
            if current:
                chunks.append("\n\n".join(current))
                current = []
                current_tokens = 0
            chunks.extend(_hard_split(piece, max_tokens, overlap_tokens))
            continue

        if current_tokens + piece_tokens > max_tokens and current:
            chunks.append("\n\n".join(current))
            # Keep last ~overlap_tokens worth of pieces for continuity.
            overlap_pieces: list[str] = []
            running = 0
            for p in reversed(current):
                pt = _n_tokens(p)
                if running + pt > overlap_tokens:
                    break
                overlap_pieces.insert(0, p)
                running += pt
            current = overlap_pieces[:]
            current_tokens = running

        current.append(piece)
        current_tokens += piece_tokens

    if current:
        chunks.append("\n\n".join(current))
    return chunks


def _hard_split(text: str, max_tokens: int, overlap: int) -> list[str]:
    """Fallback: slice on tokens with overlap."""
    ids = _enc.encode(text)
    chunks = []
    step = max_tokens - overlap
    for start in range(0, len(ids), step):
        piece_ids = ids[start : start + max_tokens]
        if not piece_ids:
            break
        chunks.append(_enc.decode(piece_ids))
    return chunks


def chunk_section(section: Section, paper_id: str, start_index: int) -> list[Chunk]:
    """Chunk one section into Chunk objects.

    Returns chunks in reading order. Page number is set to the section's
    start page — close enough for citations; nailing exact in-section page
    would need coordinate-level tracking from PyMuPDF.
    """
    max_tokens = settings.chunk_size_tokens
    overlap = settings.chunk_overlap_tokens

    # Try paragraph-level first.
    paragraphs = _split_paragraphs(section.text)
    packed = _greedy_pack(paragraphs, max_tokens, overlap)

    # If any resulting chunk is still too long (rare — single-paragraph
    # section), fall through to sentence-level repacking for that chunk.
    final_texts: list[str] = []
    for chunk_text in packed:
        if _n_tokens(chunk_text) > max_tokens:
            sentences = _split_sentences(chunk_text)
            final_texts.extend(_greedy_pack(sentences, max_tokens, overlap))
        else:
            final_texts.append(chunk_text)

    chunks = []
    for i, text in enumerate(final_texts):
        chunks.append(Chunk(
            id=f"{paper_id}-c-{start_index + i:04d}",
            paper_id=paper_id,
            level=ChunkLevel.CHUNK,
            text=text,
            section=section.title,
            page=section.start_page,
            index=start_index + i,
        ))
    return chunks


def chunk_paper(sections: list[Section], paper_id: str) -> list[Chunk]:
    """Chunk every section in order."""
    chunks: list[Chunk] = []
    idx = 0
    for section in sections:
        sec_chunks = chunk_section(section, paper_id, idx)
        chunks.extend(sec_chunks)
        idx += len(sec_chunks)
    return chunks


def new_paper_id() -> str:
    return f"p-{uuid.uuid4().hex[:10]}"
