"""FastAPI routes.

Five endpoints cover the full feature set:
  POST /papers/arxiv   — ingest by arXiv URL/ID
  POST /papers/upload  — ingest from an uploaded PDF
  POST /ask            — ask a question about an ingested paper
  GET  /papers         — list all ingested papers
  GET  /health         — liveness probe
"""
from __future__ import annotations

import logging
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from app.config import settings
from app.generation.answerer import answer
from app.ingest.arxiv import download_pdf, extract_arxiv_id
from app.ingest.orchestrator import ingest_pdf
from app.models import AnswerResponse, Paper
from app.retrieval import bm25
from app.storage import chroma

log = logging.getLogger(__name__)

router = APIRouter()


# --- Request/response models -------------------------------------------------

class ArxivIngestRequest(BaseModel):
    url_or_id: str


class AskRequest(BaseModel):
    paper_id: str
    question: str


class PaperListItem(BaseModel):
    id: str
    title: str
    source: str
    num_chunks: int


# --- In-memory paper index ---------------------------------------------------
# Papers are canonically stored in Chroma, but we keep a lightweight index
# of Paper metadata in memory for fast listing. In production this would
# move to Postgres.

_paper_index: dict[str, Paper] = {}


# --- Endpoints ---------------------------------------------------------------

@router.get("/health")
def health() -> dict:
    return {"status": "ok", "llm_provider": settings.llm_provider}


@router.post("/papers/arxiv", response_model=Paper)
def ingest_from_arxiv(req: ArxivIngestRequest) -> Paper:
    arxiv_id = extract_arxiv_id(req.url_or_id)
    if not arxiv_id:
        raise HTTPException(status_code=400, detail="Could not extract arXiv ID from input")

    try:
        pdf_path = download_pdf(arxiv_id, settings.papers_dir)
    except Exception as e:  # noqa: BLE001
        log.exception("arxiv download failed")
        raise HTTPException(status_code=502, detail=f"Failed to fetch arXiv PDF: {e}") from e

    paper = ingest_pdf(pdf_path, source=f"arxiv:{arxiv_id}")
    _paper_index[paper.id] = paper
    bm25.invalidate(paper.id)
    return paper


@router.post("/papers/upload", response_model=Paper)
async def ingest_upload(file: UploadFile = File(...), title: str | None = Form(default=None)) -> Paper:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    # Persist to disk first so PyMuPDF can open it by path.
    Path(settings.papers_dir).mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=settings.papers_dir, suffix=".pdf", delete=False
    ) as tmp:
        tmp.write(await file.read())
        tmp_path = Path(tmp.name)

    paper = ingest_pdf(tmp_path, source=f"upload:{file.filename}")
    if title:
        paper.title = title
    _paper_index[paper.id] = paper
    bm25.invalidate(paper.id)
    return paper


@router.get("/papers", response_model=list[PaperListItem])
def list_papers() -> list[PaperListItem]:
    return [
        PaperListItem(id=p.id, title=p.title, source=p.source, num_chunks=p.num_chunks)
        for p in _paper_index.values()
    ]


@router.post("/ask", response_model=AnswerResponse)
def ask(req: AskRequest) -> AnswerResponse:
    if req.paper_id not in _paper_index:
        # Allow asking by paper_id even if server restarted — we can still
        # query Chroma directly. Just hydrate the index entry.
        paper_summary = chroma.get_paper_summary(req.paper_id)
        if paper_summary is None:
            raise HTTPException(status_code=404, detail="Paper not found. Ingest it first.")
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    return answer(req.question.strip(), req.paper_id)
