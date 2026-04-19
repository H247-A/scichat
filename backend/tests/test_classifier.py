"""Tests for the question classifier.

The heuristic path is deterministic and testable without any LLM calls.
The LLM fallback is covered by a mock.
"""
from unittest.mock import patch

import pytest

from app.generation import classifier
from app.models import QuestionType


class TestHeuristics:
    @pytest.mark.parametrize("q", [
        "Summarize this paper.",
        "Give me an overview",
        "What are the main contributions?",
        "Explain the paper.",
        "TL;DR",
        "What is this paper about?",
        "Key takeaways?",
    ])
    def test_whole_paper_matches(self, q):
        assert classifier._heuristic_classify(q) is QuestionType.WHOLE_PAPER

    @pytest.mark.parametrize("q", [
        "Compare the methodology and the results.",
        "How does related work motivate their approach?",
        "Walk me through the experiments section.",
        "Methods versus baselines?",
    ])
    def test_multi_section_matches(self, q):
        assert classifier._heuristic_classify(q) is QuestionType.MULTI_SECTION

    @pytest.mark.parametrize("q", [
        "What loss function did they use?",
        "How many parameters in the model?",
        "What datasets were used?",
        "What is the BLEU score?",
    ])
    def test_specific_falls_through(self, q):
        # Heuristic returns None → LLM decides.
        assert classifier._heuristic_classify(q) is None


class TestLLMFallback:
    def test_uses_llm_when_heuristic_none(self):
        with patch("app.generation.classifier.get_llm") as mock_get_llm:
            mock_get_llm.return_value.complete.return_value = "specific"
            result = classifier.classify("What loss function did they use?")
            assert result is QuestionType.SPECIFIC
            mock_get_llm.return_value.complete.assert_called_once()

    def test_llm_response_mapped_to_whole_paper(self):
        with patch("app.generation.classifier.get_llm") as mock_get_llm:
            mock_get_llm.return_value.complete.return_value = "whole_paper"
            result = classifier.classify("Tell me everything")
            assert result is QuestionType.WHOLE_PAPER

    def test_llm_weird_output_defaults_to_specific(self):
        with patch("app.generation.classifier.get_llm") as mock_get_llm:
            mock_get_llm.return_value.complete.return_value = "blah blah whatever"
            result = classifier.classify("Hmm?")
            assert result is QuestionType.SPECIFIC

    def test_heuristic_hit_skips_llm(self):
        with patch("app.generation.classifier.get_llm") as mock_get_llm:
            result = classifier.classify("Summarize the paper.")
            assert result is QuestionType.WHOLE_PAPER
            mock_get_llm.assert_not_called()
