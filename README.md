# SciChat — Research Paper Assistant

Upload a paper (arXiv URL or PDF). Ask anything. Get answers grounded in the paper, with citations to the exact source chunks.

Unlike a generic RAG tutorial, SciChat **classifies questions** and **routes them to specialized pipelines**:

- Specific factual questions → hybrid retrieval (semantic + BM25) + cross-encoder reranking
- Whole-paper questions → hierarchical summarization over a pre-computed paper index
- Multi-section questions → section-level summary retrieval

Evaluated end-to-end with [RAGAS](https://github.com/explodinggradients/ragas) for faithfulness, answer relevance, and context precision on a held-out test set.

## Architecture

```mermaid
flowchart TB
    subgraph Ingest
        U[arXiv URL / PDF] --> E[Extract text]
        E --> C[Hierarchical chunking]
        C --> EM[Embed chunks]
        C --> SU[Summarize chunks]
        SU --> SS[Section summaries]
        SS --> PS[Paper summary]
        EM --> VDB[(ChromaDB)]
        SU --> VDB
        SS --> VDB
        PS --> VDB
    end

    subgraph Query
        Q[User question] --> CL[Classifier]
        CL -->|specific| HR[Hybrid retrieval + rerank]
        CL -->|whole-paper| HS[Paper summary]
        CL -->|multi-section| SR[Section summaries]
        HR --> G[LLM generation]
        HS --> G
        SR --> G
        G --> A[Answer + citations]
    end

    VDB -.-> HR
    VDB -.-> HS
    VDB -.-> SR
```

## Tech stack

| Layer | Choice | Why |
| --- | --- | --- |
| Backend | Python 3.11, FastAPI | RAG ecosystem is Python-first |
| Frontend | Next.js 14, React, Tailwind | Clean Vercel deploy, modern UI |
| Vector DB | ChromaDB | Free, embedded, no server |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | 80MB, CPU-friendly, strong baseline |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Big quality boost over bi-encoder alone |
| Keyword search | BM25 (`rank-bm25`) | Pairs with semantic for hybrid |
| LLM | Groq (Llama 3.3 70B) | Free, fast, provider-agnostic code |
| PDF parsing | PyMuPDF | Best-in-class text extraction |
| Evaluation | RAGAS | Faithfulness, relevance, precision |

## Quickstart (local)

Requires Docker. You'll also need a free Groq API key from https://console.groq.com.

```bash
cp .env.example .env
# paste your Groq key into .env

make up           # starts backend + chromadb + frontend
make logs         # tails backend logs
make test         # runs backend tests
make evaluate     # runs RAGAS evaluation suite
make down         # shuts everything down
```

Once up:

- Frontend: http://localhost:3000
- Backend docs: http://localhost:8000/docs
- Backend health: http://localhost:8000/health

## Layout

```
scichat/
├── backend/              FastAPI + RAG pipeline
│   ├── app/
│   │   ├── ingest/       PDF → chunks → embeddings → ChromaDB
│   │   ├── retrieval/    Hybrid search + cross-encoder reranking
│   │   ├── generation/   Question classifier + answer synthesis
│   │   ├── evaluation/   RAGAS harness
│   │   ├── storage/      ChromaDB client, schema
│   │   └── api/          FastAPI routes
│   ├── tests/
│   └── requirements.txt
├── frontend/             Next.js 14 app
├── docs/
│   ├── ARCHITECTURE.md
│   └── EVALUATION.md
├── docker-compose.yml
├── Makefile
└── .github/workflows/ci.yml
```

## How it handles different question types

**"What loss function did they use?"** (specific)
Classifier sees a factual lookup → vector search for "loss function" in ChromaDB → top 10 chunks → cross-encoder reranks to top 3 → Groq generates answer citing chunks. ~1.5s.

**"Summarize this paper."** (whole-paper)
Classifier sees a broad question → skip retrieval entirely → pull the pre-computed paper-level summary from the hierarchical index → Groq formats and returns. ~1s.

**"How does their methodology compare to their baselines?"** (multi-section)
Classifier flags section-spanning question → pull section summaries for Methods and Results → Groq compares and synthesizes. ~2s.

The router prevents the two common RAG failure modes: dumping the whole paper when only one chunk was needed (expensive, noisy), and dumping one chunk when the whole paper was needed (incomplete, misleading).

## Evaluation

See [docs/EVALUATION.md](docs/EVALUATION.md) for methodology and current scores on the held-out test set (NeurIPS 2017 "Attention Is All You Need" + 10 curated questions with ground-truth answers).

| Metric | Score |
| --- | --- |
| Faithfulness | TBD after first eval run |
| Answer relevance | TBD |
| Context precision | TBD |

## License

MIT
