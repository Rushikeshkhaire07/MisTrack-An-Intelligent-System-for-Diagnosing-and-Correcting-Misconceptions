# MisTrack

**MisTrack** is a local-first, neuro-symbolic Python tutoring workbench built to help students
**learn by practicing** — never by copying full solutions. It pairs deterministic static AST analysis (`ast.parse()`, never executing student code) with an adaptive prerequisite curriculum DAG, a Reverse-AST zero-code firewall, and a hybrid documentation RAG pipeline with two-pass fact-checking and hints-only pedagogy.

---

## Why MisTrack?

Most AI coding assistants hand learners complete, copy-pasteable answers — and frequently hallucinate citations when retrieved documents don't match the question. MisTrack solves both problems:

- **Hints & Techniques Only (Zero Full Code):** Live responses follow a structured self-study format — **Core Idea**, **Hints & Techniques**, **Why It Works**, and **Try It Yourself** — with fenced code blocks stripped automatically.
- **Zero Code Execution:** Student snippets are parsed statically with Python's `ast` module — submitted code is never executed.
- **Dual-Pipeline Design:**
  - **Pipeline 02 — CS1 Deterministic Tutor:** Detects **28 research-grounded CS1 misconceptions**, adapts along a **10-node prerequisite DAG**, and enforces zero executable Python leakage through a mathematical **Reverse-AST Gate**.
  - **Pipeline 03 — Grounded Domain RAG:** Hybrid Dense Vector (`ChromaDB` with automatic pure-Python `local_hybrid` fallback) + BM25 + Reciprocal Rank Fusion (RRF) + MMR reranking over curated documentation (`pandas`, `numpy`, `scikit-learn`, `fastapi`, `pytorch`, `python_stdlib`) plus custom `.md`/`.txt`/`.py` ingestion.
- **Anti-Hallucination & Citation Verification:**
  - Filters out generic single-word false matches (e.g., matching only `"data"` will not falsely pull unrelated docs) and drops low-relevance chunks before calling the LLM.
  - Uses a low-temperature **two-pass Cloud verification step** (`draft` at `temperature=0.1` → `fact-check` at `temperature=0.0`) to catch factual errors and strip unsupported `[Source N]` citations.
  - Labels every answer transparently as either **verified doc-grounded** or **general explanation (no doc citations)**.


## Ingesting Custom Documentation (Pipeline 03)

```bash
# Re-index built-in library corpus (and optionally ingest a folder of .md/.txt/.py docs)
python -m backend.ingest_docs --docs-dir path/to/docs --library mylib --version 1.0
```

## Optional Cloud API & ChromaDB Configuration

```bash
# Optional persistent ChromaDB backend (defaults to local_hybrid store in data/chroma_db/)
pip install chromadb

# Optional Cloud API for Pipeline 03 RAG mode (auto-detected)
set GEMINI_API_KEY=your_key
# or OPENAI_API_KEY / ANTHROPIC_API_KEY / MISTRACK_CLOUD_PROVIDER
```

## Quick Start

### 1. Create a virtual environment & install dependencies

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(Optional)* Install persistent ChromaDB (otherwise MisTrack uses its built-in pure-Python `local_hybrid` store):
```bash
pip install chromadb
```

### 2. Configure an LLM backend (optional)

MisTrack works out of the box with deterministic fallback even without any LLM running. For full hints-only AI responses:

- **Cloud API (fastest, ~2–9 s with two-pass fact-checking):**
  ```powershell
  # Windows PowerShell
  $env:GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
  $env:MISTRACK_CLOUD_PROVIDER = "gemini"
  ```
  Also supports `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` (auto-detected when set). **Never commit API keys to Git.**

- **Local Ollama (offline):**
  ```bash
  ollama pull llama3.2:latest
  # Optional: create the MisTrack hints-only Ollama persona
  ollama create mistrack-tutor -f finetune/Modelfile
  ```
  MisTrack automatically detects installed local Ollama models if the default model is unavailable.

### 3. Launch MisTrack

```bash
python run_mistrack.py
```

On startup, `run_mistrack.py` automatically seeds SQLite, indexes the RAG documentation corpus, starts **FastAPI** on **http://127.0.0.1:8000**, and launches **Streamlit** on **http://localhost:8501**.

- **Web UI:** http://localhost:8501
- **Health Check:** http://localhost:8000/api/health
- **Interactive API Docs:** http://localhost:8000/docs
