"""End-to-end evaluation harness.

Loads the ground-truth test set, runs the full pipeline on each question,
and scores the outputs with RAGAS metrics:
  - faithfulness:       does the answer follow from the retrieved context?
  - answer_relevancy:   does the answer address the question?
  - context_precision:  are the retrieved chunks the right ones?
  - context_recall:     did we retrieve enough to answer?

Usage:
  # 1. Ingest the paper
  python -m app.evaluation.run --ingest

  # 2. Run the evaluation (writes results to results.json)
  python -m app.evaluation.run --paper-id <id-from-step-1>

RAGAS itself uses an LLM as judge under the hood. We use the same LLM we
configured for generation — keeps setup simple.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from app.generation.answerer import answer
from app.ingest.arxiv import download_pdf
from app.ingest.orchestrator import ingest_pdf
from app.models import Paper

log = logging.getLogger(__name__)

_TESTSET_PATH = Path(__file__).parent / "testset.json"
_RESULTS_PATH = Path(__file__).parent / "results.json"


def load_testset() -> dict:
    return json.loads(_TESTSET_PATH.read_text())


def ingest_test_paper(papers_dir: str = "data/papers") -> Paper:
    """Download and ingest the test paper (Attention Is All You Need)."""
    testset = load_testset()
    arxiv_id = testset["paper"]["arxiv_id"]
    log.info("ingesting %s for evaluation", arxiv_id)
    pdf_path = download_pdf(arxiv_id, papers_dir)
    return ingest_pdf(pdf_path, source=f"arxiv:{arxiv_id}")


def run_pipeline(paper_id: str) -> list[dict]:
    """Run every question through the pipeline, collecting answers + contexts.

    Returns a list of dicts compatible with RAGAS: question, answer,
    contexts (list[str]), ground_truth.
    """
    testset = load_testset()
    results: list[dict] = []

    for q in testset["questions"]:
        log.info("Q[%s] %s", q["id"], q["question"])
        t0 = time.time()
        response = answer(q["question"], paper_id)
        elapsed = time.time() - t0

        results.append({
            "id": q["id"],
            "question": q["question"],
            "expected_type": q["type"],
            "routed_type": response.question_type.value,
            "answer": response.answer,
            "ground_truth": q["ground_truth"],
            "contexts": [c.snippet for c in response.citations],
            "latency_s": round(elapsed, 2),
        })
    return results


def score_with_ragas(rows: list[dict]) -> dict:
    """Score collected outputs with RAGAS. Returns aggregate metrics."""
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError:
        log.warning("RAGAS or datasets not installed; skipping scoring")
        return {}

    ds = Dataset.from_list([
        {
            "question": r["question"],
            "answer": r["answer"],
            "contexts": r["contexts"],
            "ground_truth": r["ground_truth"],
        }
        for r in rows
    ])

    result = evaluate(
        ds,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )
    return {k: float(v) for k, v in result.items()}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser()
    parser.add_argument("--ingest", action="store_true", help="Ingest the test paper first")
    parser.add_argument("--paper-id", help="Paper ID to evaluate against (skip if using --ingest)")
    parser.add_argument("--skip-scoring", action="store_true", help="Skip RAGAS scoring; just save raw outputs")
    args = parser.parse_args()

    paper_id = args.paper_id
    if args.ingest:
        paper = ingest_test_paper()
        paper_id = paper.id
        log.info("ingested paper_id=%s title=%r", paper_id, paper.title)

    if not paper_id:
        parser.error("Either --ingest or --paper-id is required")

    log.info("running pipeline over %d questions", len(load_testset()["questions"]))
    rows = run_pipeline(paper_id)

    aggregate = {}
    if not args.skip_scoring:
        log.info("scoring with RAGAS …")
        aggregate = score_with_ragas(rows)

    output = {
        "paper_id": paper_id,
        "aggregate": aggregate,
        "rows": rows,
    }
    _RESULTS_PATH.write_text(json.dumps(output, indent=2))
    log.info("wrote %s", _RESULTS_PATH)

    # Print summary
    if aggregate:
        print("\n=== Aggregate scores ===")
        for k, v in aggregate.items():
            print(f"  {k:25s} {v:.3f}")

    # Routing accuracy — how often did the classifier agree with our label?
    correct = sum(1 for r in rows if r["expected_type"] == r["routed_type"])
    print(f"\nRouting accuracy: {correct}/{len(rows)}")

    # Latency summary
    latencies = sorted(r["latency_s"] for r in rows)
    p50 = latencies[len(latencies) // 2]
    p95 = latencies[int(len(latencies) * 0.95)]
    print(f"Latency: p50 {p50}s, p95 {p95}s, max {latencies[-1]}s")


if __name__ == "__main__":
    main()
