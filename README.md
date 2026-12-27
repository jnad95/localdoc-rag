# LocalDoc RAG

A private, fully local Retrieval-Augmented Generation (RAG) system.

- Upload your own documents (`PDF`, `TXT`, `MD`, `DOCX`) in a local Streamlit UI.
- Ask questions in chat and get **streamed** answers grounded in your documents.
- Answers include citations in the form `[filename, p.N]`.
- Retrieval is hybrid: BM25 + vector search (OpenSearch), fused by a search pipeline.
- The LLM runs locally through Ollama. Embeddings run locally with `sentence-transformers`.

**No cloud APIs. No LangChain. No LlamaIndex.** The code calls OpenSearch and Ollama directly.

> Privacy note: OpenSearch is bound to `127.0.0.1:9200` (localhost only) by `docker-compose.yml`. After the one-time downloads described below (Docker image, Ollama model, embedding model), the app can run without internet access.

---

## What you need (prerequisites)

Install these before running the app.

| Requirement | What it is used for | Notes |
|---|---|---|
| **Python 3.12** | Runs the Streamlit app, ingestion, tests | Verify with `python3.12 --version` (or `python3 --version`). |
| **Docker Desktop** (or Docker Engine + Docker Compose v2) | Runs OpenSearch only | Verify with `docker --version` and `docker compose version`. Docker must be running. |
| **Ollama** (native install) | Runs the local LLM | Install from https://ollama.com. Verify with `ollama --version` and `ollama list`. Ollama is **not** run in Docker by this project. |
| **Disk space** | Docker image + models + Python packages | Plan for ~10 GB free (OpenSearch image, an Ollama model, embedding model cache, venv). |
| **RAM** | OpenSearch + embedding model + LLM | ~16 GB recommended. 8 GB machines should use a smaller model (e.g. `llama3.2:3b`). |
| **(Optional) Tesseract OCR binary** | OCR for scanned/image-only PDF pages | Only needed for scanned PDFs. The Python packages `pytesseract`/`pdf2image` are installed by `requirements.txt`, but you still need the system binaries. |
| **(Optional) Poppler** | PDF-to-image rendering for OCR | Needed together with Tesseract for scanned PDF OCR (`pdf2image` uses Poppler). |

### Optional OCR system dependencies (only for scanned PDFs)

If your PDFs already contain selectable text, you do **not** need OCR.

- macOS (Homebrew): `brew install tesseract poppler`
- Ubuntu/Debian: `sudo apt-get install tesseract-ocr poppler-utils`

---

## Project layout (what runs where)

```
┌───────────────────────────── laptop ─────────────────────────────┐
│                                                                  │
│  Streamlit UI (app.py, http://localhost:8501)                    │
│      │                                                           │
│      ├── src/ingestion.py ──► src/embeddings.py (local model)    │
│      │                                  │                        │
│      │                                  ▼                        │
│      ├── src/opensearch_store.py ──► OpenSearch (Docker)         │
│      │        hybrid BM25 + k-NN        127.0.0.1:9200           │
│      │                                                           │
│      └── src/rag.py ──► src/ollama_client.py ──► Ollama          │
│                          streaming /api/chat     127.0.0.1:11434  │
└──────────────────────────────────────────────────────────────────┘
```

- `docker-compose.yml` starts **OpenSearch only** (single node, security plugin disabled for local-only use, bound to `127.0.0.1`).
- Ollama runs natively on the host (default `http://127.0.0.1:11434`).
- Uploaded originals are stored under `./data/<doc_id>/` (gitignored).

---

## End-to-end setup (first time)

Run these commands from the project root (`localdoc-rag/`).

### 1. Get the code

```bash
git clone https://github.com/jnad95/localdoc-rag.git
cd localdoc-rag
```

### 2. (Optional) Create a local `.env`

Defaults work out of the box. Create `.env` only if you want to change a setting:

```bash
cp .env.example .env
```

`.env` is gitignored (do not commit it). See [Configuration reference](#configuration-reference-env) for every setting.

### 3. Start Docker and bring up OpenSearch

Make sure Docker Desktop / Docker Engine is running, then:

```bash
docker compose up -d
```

Wait until OpenSearch is healthy:

```bash
curl -sf http://127.0.0.1:9200/_cluster/health
```

Expected: JSON containing `"status":"green"` or `"status":"yellow"`.  
`yellow` is normal for a single-node cluster with replica shards.

> **Linux only:** if OpenSearch exits with a `vm.max_map_count` error, run:
> ```bash
> sudo sysctl -w vm.max_map_count=262144
> ```
> (Make it persistent per your distro’s sysctl configuration.)

### 4. Start Ollama and pull a model

Make sure Ollama is running, then pull the model configured in `.env` (default: `qwen2.5:7b`):

```bash
ollama pull qwen2.5:7b
```

Verify the model is installed:

```bash
ollama list
```

If you have ~8 GB RAM, use a smaller/faster model instead:

```bash
ollama pull llama3.2:3b
```

Then set `OLLAMA_MODEL=llama3.2:3b` in `.env` (or select it in the app sidebar).

### 5. Create a Python virtual environment and install dependencies

```bash
python3.12 -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

Notes:
- The first run may download the embedding model (`BAAI/bge-small-en-v1.5` by default) from Hugging Face; after that it is cached locally.
- `requirements.txt` includes `pytesseract`/`pdf2image` Python packages; OCR still requires the Tesseract/Poppler system binaries (see prerequisites).

### 6. Run the app

```bash
streamlit run app.py
```

Open the UI at: **http://localhost:8501**

To stop the app: press `Ctrl+C` in the terminal running Streamlit.

---

## Using the app (end-to-end)

1. **Confirm services** (sidebar): OpenSearch should show ✅ and Ollama should show ✅ for the selected model.  
   - If OpenSearch is ❌: run `docker compose up -d` and wait for health.
   - If Ollama is ❌: start Ollama.
   - If Ollama shows “missing model”: run `ollama pull <model>`.
2. **Upload documents** (Documents tab): upload one or more `PDF`, `TXT`, `MD`, or `DOCX` files. Ingestion shows live progress and stores originals under `./data/<doc_id>/`.
3. **Ask questions** (Chat tab): ask a question; the answer streams and includes citations like `[yourfile.pdf, p.2]`. Use “Retrieved chunks (debug)” to inspect what was retrieved.
4. **Debug retrieval** (Search debug tab): run a raw hybrid BM25+vector search (no LLM call) to inspect scores and tune weights/chunking.
5. **Delete a document** (Documents tab): deletes its chunks from OpenSearch and removes its local `./data/<doc_id>/` copy.

### Supported upload types

- `.pdf` (text PDFs; scanned PDFs use OCR only when Tesseract + Poppler are installed)
- `.txt`
- `.md`
- `.docx`

Max upload size is controlled by `MAX_UPLOAD_MB` (default `50`).

---

## Verify the installation

### Unit tests (no running services required)

```bash
source .venv/bin/activate
pytest -q
```

### Live smoke test (requires OpenSearch + Ollama + the configured model)

The smoke test uses the settings from `.env` / defaults (including `OLLAMA_MODEL`). Make sure that model is pulled.

```bash
source .venv/bin/activate
python scripts/smoke_test.py
```

What it does:
- checks OpenSearch health and Ollama/model availability
- ingests `scripts/sample_doc.txt`
- asks a question that must be answered with citations
- asks an unrelated question and expects the exact no-answer response: `I couldn't find that in your documents.`
- deletes the test document and confirms cleanup

---

## Configuration reference (`.env`)

See `.env.example` for the full list. Defaults (from `src/config.py` / `.env.example`):

| Variable | Default | Meaning |
|---|---|---|
| `OPENSEARCH_HOST` | `127.0.0.1` | OpenSearch host |
| `OPENSEARCH_PORT` | `9200` | OpenSearch port |
| `OPENSEARCH_INDEX` | `localdoc_chunks` | Index name |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Ollama base URL |
| `OLLAMA_MODEL` | `qwen2.5:7b` | LLM model name (must be pulled in Ollama) |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Sentence-transformers embedding model |
| `EMBEDDING_DIM` | `384` | Embedding dimension (must match model/index) |
| `CHUNK_SIZE_CHARS` | `1400` | Max chunk size (chars) |
| `CHUNK_OVERLAP_CHARS` | `200` | Chunk overlap (chars) |
| `RETRIEVAL_CANDIDATES` | `20` | Candidates returned by hybrid search |
| `CONTEXT_CHUNKS` | `6` | Chunks sent to the LLM |
| `CONTEXT_MAX_CHARS` | `7000` | Max retrieved text budget in prompt |
| `BM25_WEIGHT` | `0.4` | BM25 weight (hybrid) |
| `VECTOR_WEIGHT` | `0.6` | Vector weight (hybrid) |
| `HYBRID_FUSION` | `rrf` | `rrf` or `min_max` (see note below) |
| `RRF_RANK_CONSTANT` | `60` | RRF rank constant |
| `LLM_TEMPERATURE` | `0.2` | Generation temperature |
| `LLM_NUM_CTX` | `8192` | Model context window |
| `LLM_THINK` | `auto` | `auto` enables thinking only when the selected model advertises it; `true`/`false` force it on/off |
| `MAX_UPLOAD_MB` | `50` | Upload size limit |
| `DATA_DIR` | `./data` | Where original uploads are stored |

**Hybrid fusion note:** the config supports `rrf` and `min_max`. The app registers a `hybrid-pipeline` on startup (see `src/opensearch_store.py`); the active search implementation uses the configured weights/fusion settings. Keep `BM25_WEIGHT + VECTOR_WEIGHT = 1.0` when tuning.

---

## Tuning

- **Keyword misses** → increase `BM25_WEIGHT` (keep `BM25_WEIGHT + VECTOR_WEIGHT = 1.0`). Restart the app.
- **Shallow answers** → increase `CONTEXT_CHUNKS` (e.g. 8–10).
- **Slow on CPU / low RAM** → use `OLLAMA_MODEL=llama3.2:3b`.
- **Different embedding model** → set `EMBEDDING_MODEL` and `EMBEDDING_DIM`, then delete/recreate the OpenSearch index and re-ingest documents (dimensions must match).
- **Long technical docs** → try `CHUNK_SIZE_CHARS=1800` and `CHUNK_OVERLAP_CHARS=250`.

---

## Troubleshooting

- **`docker compose up -d` fails / cannot connect to Docker**: start Docker Desktop (macOS/Windows) or the Docker daemon (Linux), then retry.
- **OpenSearch `vm.max_map_count` error (Linux)**: `sudo sysctl -w vm.max_map_count=262144`.
- **OpenSearch not healthy**: `docker compose ps` and `docker compose logs opensearch --tail=100`.
- **Ollama not reachable**: ensure Ollama is running; check `curl -s http://127.0.0.1:11434/api/tags`.
- **Model missing**: `ollama pull <model>` (must match `OLLAMA_MODEL` / sidebar selection).
- **Port 8501 already in use**: stop the existing Streamlit process or run `streamlit run app.py --server.port 8502`.
- **Scanned PDF has no text extracted**: install Tesseract + Poppler system binaries (see prerequisites), then re-upload.
- **Reset the index (deletes indexed chunks in OpenSearch)**: delete the index and re-ingest documents. Example:
  ```bash
  curl -X DELETE "http://127.0.0.1:9200/localdoc_chunks"
  ```
  Then restart the app (it recreates the index/pipeline) and re-upload documents.

## Stopping / cleanup

```bash
# stop the Streamlit app: Ctrl+C in its terminal

# stop OpenSearch container (keeps the Docker volume/data)
docker compose down

# stop OpenSearch and DELETE the OpenSearch volume (removes indexed vectors)
docker compose down -v
```

Local uploaded originals remain in `./data/` unless you delete them.
