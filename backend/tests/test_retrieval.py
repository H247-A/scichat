"""Tests for retrieval building blocks — RRF fusion and BM25 tokenization.

Does not test the full retrieve() pipeline (that needs ChromaDB + models).
Those pieces are exercised by integration tests at demo time.
"""
from app.models import Chunk, ChunkLevel
from app.retrieval.bm25 import _tokenize
from app.retrieval.fusion import rrf_fuse as _rrf_fuse


def _mk_chunk(cid: str, text: str = "x") -> Chunk:
    return Chunk(id=cid, paper_id="p", level=ChunkLevel.CHUNK, text=text)


class TestTokenize:
    def test_lowercases_and_splits(self):
        assert _tokenize("Hello, World!") == ["hello", "world"]

    def test_keeps_numbers(self):
        assert _tokenize("GPT-4 and BLEU-4 at 95%") == ["gpt", "4", "and", "bleu", "4", "at", "95"]

    def test_empty_returns_empty(self):
        assert _tokenize("") == []


class TestRRFFusion:
    def test_both_lists_contribute_score(self):
        c1 = _mk_chunk("a")
        c2 = _mk_chunk("b")
        semantic = [(c1, 0.9), (c2, 0.8)]
        lexical = [(c2, 5.0), (c1, 3.0)]

        fused = _rrf_fuse(semantic, lexical)
        ids = [c.id for c, _ in fused]
        # Both should be present; ordering depends on aggregate reciprocal ranks
        assert set(ids) == {"a", "b"}
        assert len(fused) == 2
        # Scores must be positive and sortable
        scores = [s for _, s in fused]
        assert all(s > 0 for s in scores)
        assert scores == sorted(scores, reverse=True)

    def test_chunk_only_in_one_list_still_ranked(self):
        c1 = _mk_chunk("a")
        c2 = _mk_chunk("b")
        c3 = _mk_chunk("c")
        semantic = [(c1, 0.9), (c2, 0.8)]
        lexical = [(c3, 5.0)]

        fused = _rrf_fuse(semantic, lexical)
        ids = [c.id for c, _ in fused]
        assert set(ids) == {"a", "b", "c"}

    def test_top_of_both_lists_wins(self):
        c1 = _mk_chunk("top")
        c2 = _mk_chunk("other")
        # c1 is rank-1 in both lists
        semantic = [(c1, 0.9), (c2, 0.1)]
        lexical = [(c1, 9.0), (c2, 1.0)]

        fused = _rrf_fuse(semantic, lexical)
        assert fused[0][0].id == "top"

    def test_empty_inputs(self):
        assert _rrf_fuse([], []) == []
