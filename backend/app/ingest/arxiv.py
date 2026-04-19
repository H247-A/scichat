"""arXiv PDF fetcher.

Accepts URLs like:
  https://arxiv.org/abs/1706.03762
  https://arxiv.org/pdf/1706.03762
  https://arxiv.org/pdf/1706.03762v5.pdf
  1706.03762

Normalizes to an ID and downloads the PDF.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import requests

log = logging.getLogger(__name__)

_ARXIV_ID_RE = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?")


def extract_arxiv_id(text: str) -> str | None:
    m = _ARXIV_ID_RE.search(text)
    return m.group(1) if m else None


def download_pdf(arxiv_id: str, dest_dir: str | Path) -> Path:
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{arxiv_id}.pdf"
    if dest.exists():
        log.info("arxiv pdf cached: %s", dest)
        return dest

    url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    log.info("downloading %s", url)
    r = requests.get(url, timeout=30, headers={"User-Agent": "scichat/0.1"})
    r.raise_for_status()
    dest.write_bytes(r.content)
    return dest
