"""Ingest orchestrator.

Takes a PDF path, produces a fully-populated hierarchical index in
ChromaDB:

  1. Extract pages → sections
  2. Chunk sections into token-sized CHUNK-level pieces
  3. Generate short chunk summaries via the LLM (used for hybrid/rerank)
  4. Aggregate chunk summaries → SECTION-level summaries
  5. Aggregate section summaries → one PAPER-level summary
  6. Embed CHUNK + SECTION + PAPER texts, upsert everything
"""
from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path

from app.generation.llm import get_llm
from app.ingest.chunker import chunk_paper, new_paper_id
from app.ingest.embedder import embed
from app.ingest.pdf import extract_pages, extract_sections, extract_title
from app.models import Chunk, ChunkLevel, Paper
from app.storage import chroma

log = logging.getLogger(__name__)


_CHUNK_SUMMARY_SYS = "You are a concise summarizer. Summarize the given text in one sentence (max 30 words). No preamble."
_SECTION_SUMMARY_SYS = "You are a concise summarizer. Summarize the given section of a research paper in 2-3 sentences covering its key points."
_PAPER_SUMMARY_SYS = """You are summarizing a research paper. Given summaries of its sections, produce a structured overview with:
1) One-sentence TL;DR
2) Key contributions (2-4 bullets)
3) Methodology in brief
4) Main findings

Be precise. Do not add facts not present in the input summaries."""


def _summarize_chunk(llm, text: str) -> str:
    return llm.complete(system=_CHUNK_SUMMARY_SYS, user=text, temperature=0.0, max_tokens=100).strip()


def _summarize_section(llm, title: str, chunk_summaries: list[str]) -> str:
    joined = "\n".join(f"- {s}" for s in chunk_summaries)
    prompt = f"Section title: {title}\n\nChunk summaries:\n{joined}"
    return llm.complete(system=_SECTION_SUMMARY_SYS, user=prompt, temperature=0.0, max_tokens=300).strip()


def _summarize_paper(llm, title: str, section_summaries: list[tuple[str, str]]) -> str:
    joined = "\n\n".join(f"## {sec_title}\n{summary}" for sec_title, summary in section_summaries)
    prompt = f"Paper title: {title}\n\nSection summaries:\n{joined}"
    return llm.complete(system=_PAPER_SUMMARY_SYS, user=prompt, temperature=0.0, max_tokens=600).strip()


def ingest_pdf(pdf_path: str | Path, source: str) -> Paper:
    """Ingest a PDF end-to-end. Returns the stored Paper record."""
    pdf_path = Path(pdf_path)
    log.info("ingest start: %s", pdf_path)

    # 1. Extract
    pages = extract_pages(pdf_path)
    sections = extract_sections(pages)
    title = extract_title(pages)
    paper_id = new_paper_id()
    log.info("paper_id=%s title=%r sections=%d", paper_id, title[:60], len(sections))

    # 2. Chunk
    chunks = chunk_paper(sections, paper_id)
    log.info("created %d chunks", len(chunks))

    # 3. Chunk-level summaries
    llm = get_llm()
    for c in chunks:
        c.summary = _summarize_chunk(llm, c.text)
    log.info("summarized %d chunks", len(chunks))

    # 4. Section-level summaries — group chunks by section title
    by_section: dict[str, list[Chunk]] = defaultdict(list)
    for c in chunks:
        by_section[c.section or "Unknown"].append(c)

    section_chunks: list[Chunk] = []
    section_summaries_ordered: list[tuple[str, str]] = []
    for i, (sec_title, sec_chunk_list) in enumerate(by_section.items()):
        chunk_summaries = [c.summary or "" for c in sec_chunk_list]
        sec_summary = _summarize_section(llm, sec_title, chunk_summaries)
        section_summaries_ordered.append((sec_title, sec_summary))
        section_chunks.append(Chunk(
            id=f"{paper_id}-s-{i:03d}",
            paper_id=paper_id,
            level=ChunkLevel.SECTION,
            text=sec_summary,
            section=sec_title,
            page=sec_chunk_list[0].page,
            index=i,
        ))
    log.info("summarized %d sections", len(section_chunks))

    # 5. Paper-level summary
    paper_summary_text = _summarize_paper(llm, title, section_summaries_ordered)
    paper_chunk = Chunk(
        id=f"{paper_id}-paper",
        paper_id=paper_id,
        level=ChunkLevel.PAPER,
        text=paper_summary_text,
        section=None,
        page=1,
        index=0,
    )
    log.info("generated paper summary (%d chars)", len(paper_summary_text))

    # 6. Embed everything and upsert
    all_for_embed: list[Chunk] = [*chunks, *section_chunks, paper_chunk]
    vectors = embed([c.text for c in all_for_embed])
    chroma.upsert_chunks(all_for_embed, vectors)

    return Paper(
        id=paper_id,
        title=title,
        source=source,
        num_chunks=len(chunks),
    )
