"""SQLite database connection and schema initialization for MisTrack Phase 0.5."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "mistrack.db"


def get_db_path() -> Path:
    """Resolve the active SQLite database path from environment or default."""
    env_path = os.getenv("MISTRACK_DB_PATH")
    if env_path:
        path = Path(env_path)
    else:
        path = DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def get_connection(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys and Row factory enabled."""
    resolved = Path(db_path) if db_path else get_db_path()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(resolved), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


@contextmanager
def db_session(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    """Context manager yielding a transactional SQLite connection."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS USERS (
    user_id TEXT PRIMARY KEY,
    username TEXT NOT NULL DEFAULT 'CS1 Student',
    role TEXT NOT NULL DEFAULT 'student',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS CURRICULUM_DAG (
    node_id TEXT PRIMARY KEY,
    concept_name TEXT NOT NULL,
    prerequisite_node_id TEXT,
    difficulty_order INTEGER NOT NULL,
    learning_objective TEXT NOT NULL,
    starter_prompt TEXT NOT NULL,
    starter_code TEXT NOT NULL,
    target_concepts TEXT NOT NULL,
    FOREIGN KEY (prerequisite_node_id) REFERENCES CURRICULUM_DAG(node_id)
);

CREATE TABLE IF NOT EXISTS SESSIONS (
    session_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    pipeline_mode TEXT NOT NULL DEFAULT 'CS1',
    active_node_id TEXT NOT NULL,
    failed_turns INTEGER NOT NULL DEFAULT 0,
    regression_threshold INTEGER NOT NULL DEFAULT 6,
    llm_model TEXT NOT NULL DEFAULT 'qwen2.5-coder:7b',
    use_fallback INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (user_id) REFERENCES USERS(user_id),
    FOREIGN KEY (active_node_id) REFERENCES CURRICULUM_DAG(node_id)
);

CREATE TABLE IF NOT EXISTS AST_TAXONOMY (
    misconception_id TEXT PRIMARY KEY,
    node_id TEXT NOT NULL,
    category TEXT NOT NULL,
    title TEXT NOT NULL,
    ast_target_pattern TEXT NOT NULL,
    misconception_description TEXT NOT NULL,
    correct_mental_model TEXT NOT NULL,
    socratic_baseline TEXT NOT NULL,
    visual_trigger TEXT NOT NULL,
    severity INTEGER NOT NULL DEFAULT 2,
    source_reference TEXT NOT NULL,
    FOREIGN KEY (node_id) REFERENCES CURRICULUM_DAG(node_id)
);

CREATE TABLE IF NOT EXISTS DIALOGUE_LOGS (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    timestamp TEXT NOT NULL DEFAULT (datetime('now')),
    pipeline_mode TEXT NOT NULL DEFAULT 'CS1',
    submitted_code TEXT NOT NULL,
    query_text TEXT NOT NULL DEFAULT '',
    detected_misconception_id TEXT,
    message_text TEXT NOT NULL,
    visual_trigger TEXT NOT NULL,
    retrieved_sources TEXT NOT NULL DEFAULT '[]',
    gate_status TEXT NOT NULL DEFAULT 'APPROVED',
    leak_retries INTEGER NOT NULL DEFAULT 0,
    llm_source TEXT NOT NULL DEFAULT 'fallback',
    FOREIGN KEY (session_id) REFERENCES SESSIONS(session_id),
    FOREIGN KEY (detected_misconception_id) REFERENCES AST_TAXONOMY(misconception_id)
);

CREATE TABLE IF NOT EXISTS RAG_DOCUMENTS (
    doc_id TEXT PRIMARY KEY,
    library TEXT NOT NULL,
    version TEXT NOT NULL DEFAULT 'latest',
    symbol TEXT NOT NULL DEFAULT '',
    section TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    code_example TEXT NOT NULL DEFAULT '',
    source_url TEXT NOT NULL DEFAULT '',
    tags TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS USER_MASTERY (
    mastery_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    node_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'locked',
    attempts INTEGER NOT NULL DEFAULT 0,
    clean_passes INTEGER NOT NULL DEFAULT 0,
    misconceptions_extinguished INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(session_id, node_id),
    FOREIGN KEY (session_id) REFERENCES SESSIONS(session_id),
    FOREIGN KEY (node_id) REFERENCES CURRICULUM_DAG(node_id)
);

CREATE TABLE IF NOT EXISTS ADAPTIVE_EVENTS (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    from_node_id TEXT,
    to_node_id TEXT,
    trigger_failed_turns INTEGER NOT NULL DEFAULT 0,
    details TEXT NOT NULL,
    timestamp TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (session_id) REFERENCES SESSIONS(session_id),
    FOREIGN KEY (from_node_id) REFERENCES CURRICULUM_DAG(node_id),
    FOREIGN KEY (to_node_id) REFERENCES CURRICULUM_DAG(node_id)
);

CREATE INDEX IF NOT EXISTS idx_sessions_user ON SESSIONS(user_id);
CREATE INDEX IF NOT EXISTS idx_taxonomy_pattern ON AST_TAXONOMY(ast_target_pattern);
CREATE INDEX IF NOT EXISTS idx_taxonomy_node ON AST_TAXONOMY(node_id);
CREATE INDEX IF NOT EXISTS idx_dialogue_session ON DIALOGUE_LOGS(session_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_mastery_session ON USER_MASTERY(session_id);
CREATE INDEX IF NOT EXISTS idx_events_session ON ADAPTIVE_EVENTS(session_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_rag_docs_library ON RAG_DOCUMENTS(library);
"""


def _migrate_dialogue_logs(conn: sqlite3.Connection) -> None:
    """Safely add Phase 1 RAG columns to existing DIALOGUE_LOGS tables."""
    cols = {row["name"] for row in conn.execute("PRAGMA table_info(DIALOGUE_LOGS)").fetchall()}
    migrations = [
        ("pipeline_mode", "ALTER TABLE DIALOGUE_LOGS ADD COLUMN pipeline_mode TEXT NOT NULL DEFAULT 'CS1'"),
        ("query_text", "ALTER TABLE DIALOGUE_LOGS ADD COLUMN query_text TEXT NOT NULL DEFAULT ''"),
        ("retrieved_sources", "ALTER TABLE DIALOGUE_LOGS ADD COLUMN retrieved_sources TEXT NOT NULL DEFAULT '[]'"),
    ]
    for col_name, ddl in migrations:
        if col_name not in cols:
            conn.execute(ddl)


def init_db(db_path: Path | str | None = None) -> Path:
    """Create all MisTrack tables, run lightweight migrations, and ensure indexes exist."""
    resolved = Path(db_path) if db_path else get_db_path()
    with db_session(resolved) as conn:
        conn.executescript(SCHEMA_SQL)
        _migrate_dialogue_logs(conn)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_dialogue_mode ON DIALOGUE_LOGS(session_id, pipeline_mode)"
        )
    return resolved
