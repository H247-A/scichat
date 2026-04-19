"""Extract text from PDFs, keeping page and section structure.

PyMuPDF gives us text per page. We detect section headings heuristically
(short lines that look like "3 Methodology" or "3.1 Attention"). This lets
later chunking chop on section boundaries, and citations reference real
section names.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF

log = logging.getLogger(__name__)


@dataclass
class Page:
    number: int  # 1-indexed
    text: str


@dataclass
class Section:
    """One logical section of the paper."""
    title: str
    text: str
    start_page: int
    end_page: int


# Matches lines like:
#   "1 Introduction"        "3.2 Attention"        "4. Experiments"
#   "Abstract"              "References"
_HEADING_RE = re.compile(
    r"^\s*(?:(?P<num>\d+(?:\.\d+)*\.?)\s+)?(?P<title>[A-Z][A-Za-z0-9\- ,&:]{2,60})\s*$"
)
_KNOWN_HEADINGS = {
    "abstract", "introduction", "related work", "background", "methods",
    "methodology", "approach", "model", "experiments", "results",
    "discussion", "conclusion", "conclusions", "references",
    "appendix", "acknowledgments", "acknowledgements",
}


def _is_heading(line: str) -> bool:
    line = line.strip()
    if not line or len(line) > 80:
        return False
    if line.lower() in _KNOWN_HEADINGS:
        return True
    m = _HEADING_RE.match(line)
    if not m:
        return False
    # Short title case / numbered section is a heading.
    title = m.group("title")
    words = title.split()
    # Avoid matching regular sentences — headings are short, rarely end in punctuation.
    return len(words) <= 8 and not line.endswith(".")


def extract_pages(pdf_path: str | Path) -> list[Page]:
    """Open a PDF and return one Page per physical page."""
    doc = fitz.open(str(pdf_path))
    pages = []
    for i, page in enumerate(doc):
        pages.append(Page(number=i + 1, text=page.get_text("text")))
    doc.close()
    return pages


def extract_sections(pages: list[Page]) -> list[Section]:
    """Split the paper into sections by detecting heading lines.

    If no headings are detected (rare), returns a single section covering
    the whole paper so the rest of the pipeline still works.
    """
    current_title = "Abstract"
    current_lines: list[str] = []
    current_start_page = 1
    sections: list[Section] = []

    def flush(end_page: int) -> None:
        text = "\n".join(current_lines).strip()
        if text:
            sections.append(Section(
                title=current_title,
                text=text,
                start_page=current_start_page,
                end_page=end_page,
            ))

    for page in pages:
        lines = page.text.splitlines()
        for line in lines:
            if _is_heading(line):
                flush(end_page=page.number)
                current_title = line.strip()
                current_lines = []
                current_start_page = page.number
            else:
                current_lines.append(line)

    # Flush the final section.
    last_page = pages[-1].number if pages else 1
    flush(end_page=last_page)

    if not sections:
        # No headings detected — fall back to whole-paper single section.
        log.warning("no headings detected; treating paper as single section")
        full_text = "\n".join(p.text for p in pages)
        sections = [Section(
            title="(full paper)",
            text=full_text,
            start_page=1,
            end_page=last_page,
        )]

    log.info("extracted %d sections", len(sections))
    return sections


def extract_title(pages: list[Page]) -> str:
    """Grab a plausible title from the first page.

    Heuristic: the first 1-3 non-empty lines, joined. Almost always correct
    for academic papers.
    """
    if not pages:
        return "Untitled"
    for line in pages[0].text.splitlines():
        s = line.strip()
        if len(s) > 10:
            return s[:200]
    return "Untitled"
