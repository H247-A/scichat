"""Question classifier.

Decides how to answer a question. Three routes:
  - specific      → hybrid retrieval + rerank → RAG
  - whole_paper   → pull pre-computed paper summary
  - multi_section → pull a few section summaries

We use a two-stage approach: a fast regex-based heuristic catches obvious
cases, and an LLM call handles ambiguous ones. This keeps per-query latency
low for the ~70% of questions the heuristic gets right.
"""
from __future__ import annotations

import logging
import re

from app.generation.llm import get_llm
from app.models import QuestionType

log = logging.getLogger(__name__)

# Phrases that almost always signal a whole-paper question.
_WHOLE_PAPER_PATTERNS = [
    r"\bsummariz[ei]\b",
    r"\boverview\b",
    r"\bmain (point|idea|contribution|argument|finding)s?\b",
    r"\bkey (point|idea|contribution|takeaway|finding)s?\b",
    r"\bexplain (this|the) paper\b",
    r"\btl;?dr\b",
    r"\bwhat is (this|the) paper about\b",
]

# Phrases that suggest spanning multiple sections.
_MULTI_SECTION_PATTERNS = [
    r"\bcompar(e|ing|ison)\b",
    r"\b(versus|vs\.?)\b",
    r"\bhow does .+ (relate|connect|link|lead|motivate)\b",
    r"\bwalk me through\b",
    r"\bthroughout the paper\b",
]


_CLASSIFIER_SYSTEM = """You classify questions about a research paper into exactly one of:
- specific: a narrow factual lookup answerable from 1-3 specific paragraphs
- whole_paper: a broad question requiring an overview of the entire paper
- multi_section: a question that requires synthesizing across 2-4 specific sections

Respond with only the label, nothing else."""


def _heuristic_classify(question: str) -> QuestionType | None:
    q = question.lower().strip()
    if any(re.search(p, q) for p in _WHOLE_PAPER_PATTERNS):
        return QuestionType.WHOLE_PAPER
    if any(re.search(p, q) for p in _MULTI_SECTION_PATTERNS):
        return QuestionType.MULTI_SECTION
    # No confident heuristic match — defer to LLM.
    return None


def _llm_classify(question: str) -> QuestionType:
    llm = get_llm()
    raw = llm.complete(system=_CLASSIFIER_SYSTEM, user=question, temperature=0.0, max_tokens=16)
    label = raw.strip().lower().split()[0] if raw.strip() else "specific"
    # Tolerant matching — if the model returns something odd, fall back to specific.
    if "whole" in label or "paper" in label and "whole" in raw.lower():
        return QuestionType.WHOLE_PAPER
    if "multi" in label or "section" in label:
        return QuestionType.MULTI_SECTION
    return QuestionType.SPECIFIC


def classify(question: str) -> QuestionType:
    """Return the best route for this question.

    Fast path via regex heuristics; ambiguous cases go to the LLM.
    """
    if (h := _heuristic_classify(question)) is not None:
        log.debug("classifier hit heuristic: %s", h)
        return h
    result = _llm_classify(question)
    log.debug("classifier used LLM: %s", result)
    return result
