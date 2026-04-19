"""Answerer — ties the router, retriever, and generator together.

Given a question and paper_id, produces an AnswerResponse with citations.
Each question type takes a different path:

  SPECIFIC      → hybrid retrieve → rerank → LLM with excerpts
  WHOLE_PAPER   → pull paper summary → LLM with summary
  MULTI_SECTION → pull all section summaries → LLM with sections
"""
from __future__ import annotations

import logging
import time

from app.generation import prompts
from app.generation.classifier import classify
from app.generation.llm import get_llm
from app.models import AnswerResponse, Citation, QuestionType, RetrievedChunk
from app.retrieval.hybrid import retrieve
from app.storage import chroma

log = logging.getLogger(__name__)


def _snippet(text: str, n: int = 200) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n].rstrip() + "…"


def _answer_specific(question: str, paper_id: str) -> tuple[str, list[Citation]]:
    retrieved: list[RetrievedChunk] = retrieve(question, paper_id)
    if not retrieved:
        return "I couldn't find anything relevant in the paper to answer that.", []

    # Build numbered excerpts for the prompt.
    excerpts = [
        (i + 1, r.chunk.section or "Unknown", r.chunk.text, r.chunk.page)
        for i, r in enumerate(retrieved)
    ]
    system = prompts.SPECIFIC_SYSTEM
    user = prompts.format_specific_prompt(question, excerpts)

    answer = get_llm().complete(system=system, user=user, temperature=0.0, max_tokens=800)
    citations = [
        Citation(
            chunk_id=r.chunk.id,
            paper_id=r.chunk.paper_id,
            section=r.chunk.section,
            page=r.chunk.page,
            snippet=_snippet(r.chunk.text),
        )
        for r in retrieved
    ]
    return answer.strip(), citations


def _answer_whole_paper(question: str, paper_id: str) -> tuple[str, list[Citation]]:
    paper_summary = chroma.get_paper_summary(paper_id)
    if paper_summary is None:
        return "This paper hasn't been fully indexed yet. Please re-ingest.", []

    system = prompts.WHOLE_PAPER_SYSTEM
    user = prompts.format_whole_paper_prompt(question, paper_summary.text)
    answer = get_llm().complete(system=system, user=user, temperature=0.0, max_tokens=1024)

    # One synthetic citation pointing at the paper-level summary.
    citation = Citation(
        chunk_id=paper_summary.id,
        paper_id=paper_id,
        section=None,
        page=None,
        snippet=_snippet(paper_summary.text),
    )
    return answer.strip(), [citation]


def _answer_multi_section(question: str, paper_id: str) -> tuple[str, list[Citation]]:
    sections = chroma.get_section_summaries(paper_id)
    if not sections:
        # Fall back to specific if no section summaries exist (shouldn't happen post-ingest).
        return _answer_specific(question, paper_id)

    pairs = [(s.section or "Unknown", s.text) for s in sections]
    system = prompts.MULTI_SECTION_SYSTEM
    user = prompts.format_multi_section_prompt(question, pairs)
    answer = get_llm().complete(system=system, user=user, temperature=0.0, max_tokens=1024)

    citations = [
        Citation(
            chunk_id=s.id,
            paper_id=paper_id,
            section=s.section,
            page=s.page,
            snippet=_snippet(s.text),
        )
        for s in sections
    ]
    return answer.strip(), citations


def answer(question: str, paper_id: str) -> AnswerResponse:
    """Public entry point."""
    start = time.time()
    qtype = classify(question)
    log.info("answer paper_id=%s qtype=%s q=%r", paper_id, qtype.value, question[:80])

    if qtype is QuestionType.SPECIFIC:
        text, cites = _answer_specific(question, paper_id)
    elif qtype is QuestionType.WHOLE_PAPER:
        text, cites = _answer_whole_paper(question, paper_id)
    else:
        text, cites = _answer_multi_section(question, paper_id)

    latency_ms = int((time.time() - start) * 1000)
    return AnswerResponse(
        answer=text,
        citations=cites,
        question_type=qtype,
        latency_ms=latency_ms,
    )
