# Architecture

This document explains the design decisions that matter and the alternatives we rejected. For a visual overview see the Mermaid diagram in the root README.

## Guiding principles

1. **Route questions before retrieving.** A summarize-this-paper question and a what-loss-did-they-use question aren't the same problem — throwing them at the same retriever wastes tokens and hurts quality. A fast classifier routes each query to the right strategy.
2. **Index once at ingest time, not every query.** We precompute chunk-level, section-level, and paper-level summaries during ingestion. Query-time is for retrieval and generation, never for expensive aggregation.
3. **Hybrid retrieval over pure semantic.** Dense vectors miss exact-term matches; BM25 misses meaning. Fusing both via RRF catches what either alone would miss. Cross-encoder reranking on the fused top-N is the single biggest quality lever in the pipeline.
4. **Provider-agnostic LLM.** All generation goes through a shared `LLMClient` interface. Swap Groq for OpenAI by changing one env var. Makes the project easy to demo without locking you into a paid vendor.

## Ingestion pipeline

```
PDF
 ├─ PyMuPDF extracts text + page numbers
 ├─ Heuristic section detection splits the paper into logical sections
 ├─ Recursive chunking: paragraph → sentence → token fallback
 ├─ Each chunk:          embed (sentence-transformers) + summarize (LLM, 1 sentence)
 ├─ Each section:        summarize (LLM, 2-3 sentences, grouping chunk summaries)
 ├─ Paper as a whole:    structured summary (LLM, from section summaries)
 └─ Store everything in ChromaDB with `level` metadata
```

Three hierarchy levels coexist in ChromaDB: `CHUNK`, `SECTION`, and `PAPER`. Each query path reads from the level it needs.

### Why this hierarchy

A naive RAG stores only chunks. When asked "summarize this paper," it has two bad options:
- Retrieve a few chunks → incomplete answer
- Retrieve all chunks → stuffs context window, cost explodes, quality degrades ("lost in the middle")

Pre-computing summaries sidesteps this. A summary question goes straight to the paper-level summary — one LLM call, full coverage, fast.

## Query pipeline

```
question
 ├─ Classifier (regex fast-path → LLM fallback)
 ├─ Route:
 │   specific      → hybrid retrieval (semantic + BM25 via RRF) → cross-encoder rerank → LLM
 │   whole_paper   → fetch paper-level summary → LLM
 │   multi_section → fetch all section summaries → LLM
 └─ Response: answer + citations + question_type + latency
```

### Classifier design

Two-stage: regex heuristic first (handles ~60-70% of questions deterministically in microseconds), LLM fallback for ambiguous cases (one extra call, ~200ms). This keeps 99th-percentile latency low while covering every edge case.

### Hybrid retrieval

**Semantic**: question → sentence-transformers embedding → ChromaDB cosine search, top-K.
**Lexical**: BM25 over tokenized chunks, built per-paper, cached in memory.
**Fusion**: Reciprocal Rank Fusion with k=60 (Elastic default). RRF operates on ranks not scores, so it's scale-free and survives weirdly-distributed BM25 scores.

The fused top-N+5 is oversampled, then reranked by a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`). The cross-encoder scores `(question, chunk)` pairs directly rather than comparing pre-computed embeddings; this is slower per pair but dramatically more accurate. Running it on only ~15 candidates keeps latency bounded.

Final top-K (default 3) goes to the LLM with the prompt.

## Storage schema

Every row in ChromaDB has these metadata fields:

| Field      | Type    | Purpose                                       |
| ---------- | ------- | --------------------------------------------- |
| `paper_id` | str     | FK-like pointer to which paper this belongs   |
| `level`    | str     | `chunk`, `section`, or `paper`                |
| `section`  | str     | Section title (empty for paper-level rows)    |
| `page`     | int     | First page of the chunk (-1 for unknown)      |
| `index`    | int     | Ordering within the paper                     |
| `summary`  | str     | LLM-generated summary of the chunk            |

Filters at query time look like `{"paper_id": "p-abc", "level": "chunk"}`.

## Evaluation

The `evaluation/` module runs the full pipeline on a held-out Q&A set and scores with RAGAS:

- `faithfulness` — does the answer follow from retrieved context?
- `answer_relevancy` — does the answer address the question?
- `context_precision` — are retrieved chunks relevant?
- `context_recall` — was enough context retrieved to answer?

We also track:
- **Routing accuracy** — does the classifier route each question to the expected path?
- **Latency** — p50, p95, max across question types.

See `EVALUATION.md` for results.

## What we chose NOT to build (and why)

| Considered         | Rejected because                                                        |
| ------------------ | ----------------------------------------------------------------------- |
| Pinecone/Weaviate  | ChromaDB runs in-process, no separate server for a portfolio project. |
| LangChain          | Opaque abstractions. Hand-rolled pipeline is easier to reason about and to talk through in an interview. |
| Autoencoder anomaly model | Overkill; Isolation Forest-type simplicity won here. (Borrowing principle from the anomaly platform project.) |
| Embedding-based reranker alone | Cross-encoder is much more accurate at top-K ranking. Worth the latency. |
| Streaming LLM responses | Nice UX but adds frontend complexity; we kept responses synchronous and used a typing indicator during the 1-2s wait. |
| Persisted paper index DB | `_paper_index` is in-memory. Portfolio scope; production swap would be Postgres. |
