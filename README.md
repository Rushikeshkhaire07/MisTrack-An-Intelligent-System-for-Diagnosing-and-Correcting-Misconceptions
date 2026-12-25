# MisTrack — Phase 0.5 (CS1 Deterministic Pipeline)

MisTrack Phase 0.5 implements the strictly local, zero-execution neuro-symbolic Python tutoring engine with adaptive DAG learning, a 28-rule research-grounded CS1 misconception database, a mathematical Reverse-AST firewall, and a dark-theme Streamlit Diagnostic Workbench (excluding Docker and deferring interactive Notional Machine visuals to Phase 1).

## Core Architecture (Standard Component Nomenclature)

- **`FastAPIGateway`** (`backend/gateway.py`): Dual-pipeline mode router (`CS1` / `RAG`), sole SQLite coordinator, and telemetry API.
- **`ASTExtractor`** (`backend/ast_extractor.py`): Static analysis via `ast.parse()` (never runs student code) extracting structural misconception vectors and safe `SyntaxError` diagnostics.
- **`TaxonomyMatcher`** (`backend/taxonomy_matcher.py`): Queries `AST_TAXONOMY` in SQLite and binds matched vectors to Socratic rules, correct mental models, and Phase 1 `visual_trigger` hooks.
- **`DAGRegressionEngine`** (`backend/dag_regression.py`): Tracks `failed_turns` (`k`), triggers prerequisite regression along `CURRICULUM_DAG` when `k >= threshold` (default `6`, configurable in UI), and unlocks forward mastery progression on clean passes.
- **`ChromaRAGEngine`** (`backend/rag_engine.py`, `backend/rag_corpus.py`, `backend/ingest_docs.py`): Pipeline 03 — Advanced Domain-Specific RAG with query expansion, hybrid Dense Vector (`ChromaDB` when installed, or built-in pure-Python `local_hybrid` store) + BM25 retrieval, Reciprocal Rank Fusion (RRF), MMR reranking, and confidence-gated abstention over curated Python library docs (`pandas`, `numpy`, `scikit-learn`, `fastapi`, `pytorch`, `python_stdlib`) plus local `.md`/`.txt`/`.py` ingestion.
- **`LLMAdapter`** (`backend/llm_adapter.py`): Dual-mode inference — local **Ollama** (with deterministic Socratic fallback) for `CS1`, and HTTPS **Cloud APIs** (`GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, with Ollama and grounded doc-synthesis fallback) for `RAG` mode (bypasses `ReverseASTGate` to allow runnable code examples and citations).
- **`ReverseASTGate`** (`backend/reverse_ast_gate.py`): Separates `tutor_message` from `visual_trigger` and runs `ast.parse()` (plus code-fence/line-level leak checks) to guarantee zero executable Python code leakage in `CS1` mode.
- **`StreamlitUI`** (`frontend/app.py`): Dark-theme Workbench with a live `CS1 Deterministic Tutor` / `Advanced Domain RAG` mode toggle.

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

## Quick Start (Local, No Docker)

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Pull a local Ollama model (fits comfortably in 8 GB VRAM)
ollama pull qwen2.5-coder:7b

# 4. Launch both FastAPIGateway (port 8000) and StreamlitUI (port 8501)
python run_mistrack.py
```

Open **http://127.0.0.1:8501** in your browser. Even if Ollama is not running, the **Deterministic Socratic Fallback** runs out of the box.

## Running Automated Tests

```bash
pytest -v
```
