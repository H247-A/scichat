"""Shared data models for the whole application.

Keeping types in one file keeps the rest of the codebase import-light.
"""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class ChunkLevel(str, Enum):
    """Where this chunk sits in the hierarchy.

    CHUNK    — raw chunk of the paper (200-500 tokens)
    SECTION  — an LLM-generated summary of one section
    PAPER    — an LLM-generated summary of the full paper
    """
    CHUNK = "chunk"
    SECTION = "section"
    PAPER = "paper"


class Chunk(BaseModel):
    """One retrievable unit of content."""
    id: str
    paper_id: str
    level: ChunkLevel
    text: str
    section: str | None = None
    page: int | None = None
    index: int = 0  # ordering within the paper
    # For CHUNK level, this is filled in at ingest time with a short LLM summary
    summary: str | None = None


class Paper(BaseModel):
    id: str
    title: str
    authors: list[str] = Field(default_factory=list)
    source: str  # "arxiv:2301.12345" or "upload:filename.pdf"
    num_chunks: int = 0


class QuestionType(str, Enum):
    """How the classifier categorized the question."""
    SPECIFIC = "specific"            # factual lookup → hybrid retrieval
    WHOLE_PAPER = "whole_paper"      # broad overview → paper summary
    MULTI_SECTION = "multi_section"  # spans sections → section summaries


class RetrievedChunk(BaseModel):
    """A chunk returned by retrieval, with its relevance score."""
    chunk: Chunk
    score: float


class Citation(BaseModel):
    """One citation in the final answer."""
    chunk_id: str
    paper_id: str
    section: str | None = None
    page: int | None = None
    snippet: str  # first ~200 chars of the cited chunk


class AnswerResponse(BaseModel):
    """Top-level response returned to the frontend."""
    answer: str
    citations: list[Citation]
    question_type: QuestionType
    latency_ms: int
