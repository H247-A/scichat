"""Tests for the chunker.

Covers paragraph packing, sentence fallback, hard-split fallback, and
chunk object structure.
"""
import pytest

from app.config import settings
from app.ingest.chunker import (
    _greedy_pack,
    _hard_split,
    _n_tokens,
    _split_paragraphs,
    _split_sentences,
    chunk_paper,
)
from app.ingest.pdf import Section


def test_split_paragraphs_handles_blank_lines():
    text = "para one.\n\npara two.\n\n\npara three."
    assert _split_paragraphs(text) == ["para one.", "para two.", "para three."]


def test_split_sentences_basic():
    text = "This is one. This is two! Is this three? Yes."
    s = _split_sentences(text)
    assert len(s) == 4
    assert s[0] == "This is one."


class TestGreedyPack:
    def test_short_inputs_become_one_chunk(self):
        pieces = ["short one", "short two", "short three"]
        chunks = _greedy_pack(pieces, max_tokens=100, overlap_tokens=0)
        assert len(chunks) == 1

    def test_splits_when_over_limit(self):
        pieces = ["word " * 50 for _ in range(10)]  # each piece ~50 tokens
        chunks = _greedy_pack(pieces, max_tokens=100, overlap_tokens=10)
        assert len(chunks) > 1
        for c in chunks:
            assert _n_tokens(c) <= 120  # allow a bit of slack for overlap

    def test_oversized_piece_triggers_hard_split(self):
        big = "word " * 1000  # ~1000 tokens, far over max
        chunks = _greedy_pack([big], max_tokens=100, overlap_tokens=10)
        assert len(chunks) > 5
        for c in chunks:
            assert _n_tokens(c) <= 100


class TestHardSplit:
    def test_respects_max_tokens(self):
        text = "word " * 500
        chunks = _hard_split(text, max_tokens=100, overlap=10)
        assert len(chunks) >= 5
        for c in chunks:
            assert _n_tokens(c) <= 100

    def test_overlap_creates_stride(self):
        text = "a b c d e f g h i j " * 50
        chunks = _hard_split(text, max_tokens=50, overlap=10)
        # Stride = 40, total tokens ~500 → ~13 chunks
        assert 10 <= len(chunks) <= 20


class TestChunkPaper:
    def test_produces_chunks_with_metadata(self):
        sections = [
            Section(title="Introduction", text="word " * 500, start_page=1, end_page=2),
            Section(title="Methods", text="word " * 300, start_page=3, end_page=4),
        ]
        chunks = chunk_paper(sections, paper_id="p-test")
        assert len(chunks) >= 2
        intro_chunks = [c for c in chunks if c.section == "Introduction"]
        methods_chunks = [c for c in chunks if c.section == "Methods"]
        assert intro_chunks, "Introduction should produce at least one chunk"
        assert methods_chunks, "Methods should produce at least one chunk"
        # Indices should be sequential across sections
        indices = [c.index for c in chunks]
        assert indices == sorted(indices)
        assert indices == list(range(len(chunks)))

    def test_respects_configured_chunk_size(self):
        long_text = "word " * 2000  # ~2000 tokens
        sections = [Section(title="X", text=long_text, start_page=1, end_page=1)]
        chunks = chunk_paper(sections, paper_id="p-test")
        # Should split into multiple chunks under the default 400-token limit
        max_tokens_per_chunk = max(_n_tokens(c.text) for c in chunks)
        assert max_tokens_per_chunk <= settings.chunk_size_tokens + 50  # small slack
