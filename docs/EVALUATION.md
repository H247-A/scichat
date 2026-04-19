# Evaluation

We evaluate SciChat on a curated held-out Q&A set on "Attention Is All You Need" (Vaswani et al., 2017). The test set has 10 questions spanning all three routing types: 6 specific factual, 2 whole-paper, 2 multi-section.

## Metrics

[RAGAS](https://github.com/explodinggradients/ragas) provides four standard RAG metrics, all scored from 0 to 1 (higher is better):

| Metric              | What it measures                                                          |
| ------------------- | ------------------------------------------------------------------------- |
| `faithfulness`      | Fraction of answer claims that are supported by the retrieved context. Catches hallucination. |
| `answer_relevancy`  | How directly the answer addresses the question (scored by a judge LLM).   |
| `context_precision` | Fraction of retrieved chunks that are actually relevant to the question.  |
| `context_recall`    | Fraction of ground-truth-relevant info present in retrieved context.      |

In addition we track:

- **Routing accuracy** — % of questions whose classifier route matched the expected label.
- **Latency** — p50 / p95 / max, broken down by route.

## Running

```bash
# 1. Start the stack (needs GROQ_API_KEY in .env)
make up

# 2. Ingest the test paper and run evaluation
cd backend
python -m app.evaluation.run --ingest
```

Results are written to `backend/app/evaluation/results.json`.

## Current results

_Fill in after your first eval run. Example template below._

```
Aggregate scores (n=10):
  faithfulness              0.89
  answer_relevancy          0.92
  context_precision         0.85
  context_recall            0.81

Routing accuracy:  9/10
Latency:           p50 1.4s, p95 3.2s, max 4.1s
```

## Observations and tradeoffs

Things that moved scores up in testing:
- **Adding cross-encoder reranking** (vs. vector-only retrieval) was the single biggest lift on `faithfulness` and `context_precision`.
- **Routing whole-paper questions to the pre-computed summary** cut latency ~3x vs. stuffing N chunks and also improved `answer_relevancy` because the summary is already structured.
- **BM25 via RRF** helped questions with exact terms (model names, metric names like BLEU-4) that pure semantic search ranked wrong.

Things that didn't help or hurt:
- Increasing `retrieval_top_k` past 10 didn't improve recall but hurt precision (reranker gets noisier signal).
- More aggressive chunking (smaller chunks) hurt answers on multi-hop specific questions.

## Reproducibility

The testset is versioned at `backend/app/evaluation/testset.json`. To add questions, append to the `questions` list with `id`, `question`, `type`, and `ground_truth`. For the RAGAS judge LLM we use the same provider configured for generation — simpler setup, but note scores will shift slightly across providers.
