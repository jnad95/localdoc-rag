# LocalDoc RAG

A private, fully local Retrieval-Augmented Generation system. Upload your own
documents (PDF, TXT, MD, DOCX), ask questions in a chat UI, and get streamed
answers grounded in your documents with `[filename, p.N]` citations. Nothing
leaves your machine after the first-time model and image downloads.

Built directly against the OpenSearch and Ollama APIs — no LangChain, no
LlamaIndex, no cloud APIs.

## Prerequisites

- Python **3.12**
- Docker Desktop (or Docker Engine + Compose) — runs OpenSearch only
- [Ollama](https://ollama.com) installed natively on the host
- ~16 GB RAM recommended (8 GB works with `llama3.2:3b`)
- ~10 GB free disk space
- Optional: Tesseract OCR binary (+ Poppler for `pdf2image`) for scanned PDFs

> **Linux note:** If OpenSearch exits with a `vm.max_map_count` error, run:
> ```bash
> sudo sysctl -w vm.max_map_count=262144
> ```

## Setup

```bash
# 1. Copy default configuration (optional — defaults work out of the box)
cp .env.example .env

# 2. Start OpenSearch (bound to 127.0.0.1:9200 only)
docker compose up -d

# 3. Pull the local LLM (use llama3.2:3b on 8 GB RAM machines)
ollama pull qwen2.5:7b

# 4. Install Python dependencies in a virtual environment
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Wait until OpenSearch reports healthy before uploading documents:

```bash
curl -sf http://127.0.0.1:9200/_cluster/health
```

## Run

```bash
streamlit run app.py
```

The UI opens at `http://localhost:8501` with three tabs:

- **Chat** — ask questions, stream cited answers, inspect sources and retrieved chunks.
- **Documents** — upload PDF/TXT/MD/DOCX files with live ingestion progress, view indexed docs, delete documents.
- **Search debug** — run raw hybrid BM25 + vector searches (no LLM call) to tune weights and chunking.

## Architecture

```
┌───────────────────────────── laptop ─────────────────────────────┐
│                                                                  │
│  Streamlit UI (app.py, :8501)                                    │
│      │                                                           │
│      ├── src/ingestion.py ──► src/embeddings.py (bge-small)      │
│      │                                  │                        │
│      │                                  ▼                        │
│      ├── src/opensearch_store.py ──► OpenSearch (Docker, :9200)  │
│      │        hybrid search: BM25 + k-NN, fused                  │
│      │                                                           │
│      └── src/rag.py ──► src/ollama_client.py ──► Ollama (:11434) │
│                          qwen2.5:7b, streaming                   │
└──────────────────────────────────────────────────────────────────┘
```

- **Ingestion:** validate → SHA-256 `doc_id` dedup → save original under `data/<doc_id>/` → extract per page (optional OCR on low-text PDF pages) → clean headers/footers/control chars → recursive chunk (paragraph → sentence → word, never crossing page boundaries) → batch embed (`normalize_embeddings=True`) → bulk index into OpenSearch (`refresh=wait_for` on final batch).
- **Query:** optional standalone rewrite (last 6 turns, temp 0) → embed with BGE query prefix → hybrid search (`min_max` normalization + weighted arithmetic mean, BM25 `0.4` + vector `0.6`) → overlap dedup (>70% shared text on same doc+page) + budget cap → grounded prompt → streamed Ollama `/api/chat` response.
- **Privacy:** OpenSearch binds strictly to `127.0.0.1:9200`. After the initial Docker image, Ollama model, and embedding model downloads, the entire app works offline.

## Tests

### Unit tests (no services required)

```bash
pytest
```

### Live smoke test (OpenSearch + Ollama running)

```bash
python scripts/smoke_test.py
```

Indexes `scripts/sample_doc.txt`, checks a grounded cited answer, verifies the
exact no-answer sentence for an unrelated question, and deletes the test document.

## Tuning guide

- **Answers miss obvious keyword matches** → raise `BM25_WEIGHT` (keep `BM25_WEIGHT + VECTOR_WEIGHT = 1.0`). Restart the app — it recreates `hybrid-pipeline` on startup.
- **Answers feel shallow** → raise `CONTEXT_CHUNKS` to `8–10` (slower, uses more RAM).
- **Slow on CPU** → set `OLLAMA_MODEL=llama3.2:3b` in `.env` (or in the sidebar); retrieval quality is unchanged.
- **Better embeddings later** → switch `EMBEDDING_MODEL=BAAI/bge-base-en-v1.5` and `EMBEDDING_DIM=768`, delete the `localdoc_chunks` index, and re-ingest your documents.
- **Long technical docs** → try `CHUNK_SIZE_CHARS=1800` and `CHUNK_OVERLAP_CHARS=250`.

## Configuration reference (`.env`)

See `.env.example` for every configurable setting and its default value.
