"""CLI and helper to ingest built-in library docs and local files into SQLite + ChromaRAGEngine."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from backend.database import db_session, init_db
from backend.rag_corpus import BUILTIN_LIBRARY_DOCS, load_local_docs
from backend.rag_engine import ChromaRAGEngine


def upsert_rag_documents_sqlite(docs: list[dict[str, Any]], db_path: Path | str | None = None) -> int:
    """Persist structured RAG document chunks in SQLite RAG_DOCUMENTS table."""
    resolved = init_db(db_path)
    with db_session(resolved) as conn:
        for doc in docs:
            conn.execute(
                """
                INSERT INTO RAG_DOCUMENTS (
                    doc_id, library, version, symbol, section, title,
                    content, code_example, source_url, tags, updated_at
                )
                VALUES (
                    :doc_id, :library, :version, :symbol, :section, :title,
                    :content, :code_example, :source_url, :tags, datetime('now')
                )
                ON CONFLICT(doc_id) DO UPDATE SET
                    library = excluded.library,
                    version = excluded.version,
                    symbol = excluded.symbol,
                    section = excluded.section,
                    title = excluded.title,
                    content = excluded.content,
                    code_example = excluded.code_example,
                    source_url = excluded.source_url,
                    tags = excluded.tags,
                    updated_at = datetime('now')
                """,
                doc,
            )
        return int(conn.execute("SELECT COUNT(*) FROM RAG_DOCUMENTS").fetchone()[0])


def ingest_corpus(
    docs_dir: Path | str | None = None,
    library: str = "custom",
    version: str = "local",
    reset: bool = False,
    db_path: Path | str | None = None,
    rag_engine: ChromaRAGEngine | None = None,
) -> dict[str, Any]:
    """Ingest built-in library docs (and optionally a local folder) into SQLite and ChromaRAGEngine."""
    docs: list[dict[str, Any]] = list(BUILTIN_LIBRARY_DOCS)
    local_count = 0
    if docs_dir:
        local_docs = load_local_docs(docs_dir, library=library, version=version)
        docs.extend(local_docs)
        local_count = len(local_docs)

    sqlite_count = upsert_rag_documents_sqlite(docs, db_path=db_path)
    engine = rag_engine or ChromaRAGEngine(db_path=db_path)
    indexed_count = engine.sync_from_sqlite(reset=reset) if reset else engine.index_documents(docs, reset=False)

    return {
        "backend": engine.backend_name,
        "builtin_docs": len(BUILTIN_LIBRARY_DOCS),
        "local_docs_added": local_count,
        "sqlite_total": sqlite_count,
        "vector_index_total": indexed_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest domain-specific Python library docs for MisTrack RAG.")
    parser.add_argument("--docs-dir", type=str, default=None, help="Optional directory of .md/.txt/.py files to ingest.")
    parser.add_argument("--library", type=str, default="custom", help="Library label for --docs-dir records.")
    parser.add_argument("--version", type=str, default="local", help="Version label for --docs-dir records.")
    parser.add_argument("--reset", action="store_true", help="Reset vector index before indexing.")
    args = parser.parse_args()

    result = ingest_corpus(
        docs_dir=args.docs_dir,
        library=args.library,
        version=args.version,
        reset=args.reset,
    )
    print(
        f"Indexed MisTrack RAG corpus ({result['backend']}): "
        f"{result['vector_index_total']} chunks ({result['local_docs_added']} local)."
    )


if __name__ == "__main__":
    main()
