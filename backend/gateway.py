"""FastAPIGateway: Core deterministic router and persistence controller for MisTrack Phase 0.5."""

from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.ast_extractor import ASTExtractor
from backend.dag_regression import DAGRegressionEngine
from backend.database import db_session
from backend.ingest_docs import ingest_corpus
from backend.llm_adapter import DEFAULT_OLLAMA_MODEL, LLMAdapter
from backend.rag_engine import ChromaRAGEngine
from backend.reverse_ast_gate import ReverseASTGate
from backend.seed_db import seed_database
from backend.taxonomy_matcher import TaxonomyMatcher


class SessionCreateRequest(BaseModel):
    username: str = Field(default="CS1 Student", min_length=1, max_length=64)
    role: str = Field(default="student")
    pipeline_mode: Literal["CS1", "RAG"] = "CS1"
    start_node_id: str = Field(default="N01_VARS_ASSIGN")
    regression_threshold: int = Field(default=6, ge=1, le=20)
    llm_model: str = Field(default=DEFAULT_OLLAMA_MODEL)
    use_fallback: bool = Field(default=True)


class SessionSettingsUpdate(BaseModel):
    pipeline_mode: Literal["CS1", "RAG"] | None = None
    active_node_id: str | None = None
    regression_threshold: int | None = Field(default=None, ge=1, le=20)
    llm_model: str | None = None
    use_fallback: bool | None = None
    reset_failed_turns: bool = False


class AnalyzeCodeRequest(BaseModel):
    session_id: str
    raw_code: str = ""
    query: str = ""
    student_note: str = ""
    pipeline_mode: Literal["CS1", "RAG"] = "CS1"
    library_filter: str | None = None
    top_k: int = Field(default=4, ge=1, le=10)
    cloud_provider: str | None = None
    allow_general_fallback: bool = True


class RAGQueryRequest(BaseModel):
    session_id: str
    query: str = Field(min_length=1)
    raw_code: str = ""
    library_filter: str | None = None
    top_k: int = Field(default=4, ge=1, le=10)
    cloud_provider: str | None = None
    allow_general_fallback: bool = True


class RAGIngestRequest(BaseModel):
    docs_dir: str | None = None
    library: str = Field(default="custom", min_length=1, max_length=64)
    version: str = Field(default="local", min_length=1, max_length=32)
    reset: bool = False


# Singleton pipeline modules (FastAPIGateway remains sole SQLite coordinator)
ast_extractor = ASTExtractor()
taxonomy_matcher = TaxonomyMatcher()
reverse_ast_gate = ReverseASTGate()
llm_adapter = LLMAdapter(gate=reverse_ast_gate)
dag_engine = DAGRegressionEngine()
rag_engine = ChromaRAGEngine()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    seed_database()
    ingest_corpus(rag_engine=rag_engine)
    yield


app = FastAPI(
    title="MisTrack — FastAPIGateway (CS1 + Advanced RAG)",
    description=(
        "Dual-pipeline neuro-symbolic Python tutoring engine: "
        "Pipeline 02 (CS1 Deterministic AST + Reverse-AST Firewall) and "
        "Pipeline 03 (Advanced Domain-Specific Hybrid RAG)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _build_session_snapshot(conn, session_id: str) -> dict[str, Any]:
    session = conn.execute(
        """
        SELECT s.*, u.username, u.role
        FROM SESSIONS s
        JOIN USERS u ON u.user_id = s.user_id
        WHERE s.session_id = ?
        """,
        (session_id,),
    ).fetchone()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    active_node = conn.execute(
        "SELECT * FROM CURRICULUM_DAG WHERE node_id = ?",
        (session["active_node_id"],),
    ).fetchone()

    mastery_rows = conn.execute(
        """
        SELECT c.node_id, c.concept_name, c.prerequisite_node_id, c.difficulty_order,
               c.learning_objective, c.starter_prompt, c.starter_code,
               COALESCE(m.status, 'locked') AS status,
               COALESCE(m.attempts, 0) AS attempts,
               COALESCE(m.clean_passes, 0) AS clean_passes,
               COALESCE(m.misconceptions_extinguished, 0) AS misconceptions_extinguished
        FROM CURRICULUM_DAG c
        LEFT JOIN USER_MASTERY m
            ON m.node_id = c.node_id AND m.session_id = ?
        ORDER BY c.difficulty_order ASC
        """,
        (session_id,),
    ).fetchall()

    logs = conn.execute(
        """
        SELECT l.*, t.title AS misconception_title, t.category AS misconception_category,
               t.misconception_description, t.correct_mental_model, t.source_reference
        FROM DIALOGUE_LOGS l
        LEFT JOIN AST_TAXONOMY t ON t.misconception_id = l.detected_misconception_id
        WHERE l.session_id = ?
        ORDER BY l.log_id DESC
        LIMIT 50
        """,
        (session_id,),
    ).fetchall()

    events = conn.execute(
        """
        SELECT * FROM ADAPTIVE_EVENTS
        WHERE session_id = ?
        ORDER BY event_id DESC
        LIMIT 30
        """,
        (session_id,),
    ).fetchall()

    return {
        "session": dict(session),
        "active_node": dict(active_node) if active_node else None,
        "curriculum_progress": [dict(r) for r in mastery_rows],
        "dialogue_logs": [dict(r) for r in logs],
        "adaptive_events": [dict(r) for r in events],
    }


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    ollama_ok, models = llm_adapter.check_ollama_health()
    cloud_info = llm_adapter.get_cloud_status()
    rag_stats = rag_engine.get_stats()
    with db_session() as conn:
        nodes = conn.execute("SELECT COUNT(*) FROM CURRICULUM_DAG").fetchone()[0]
        taxonomy = conn.execute("SELECT COUNT(*) FROM AST_TAXONOMY").fetchone()[0]
        sessions = conn.execute("SELECT COUNT(*) FROM SESSIONS").fetchone()[0]
        rag_docs = conn.execute("SELECT COUNT(*) FROM RAG_DOCUMENTS").fetchone()[0]
    return {
        "status": "ok",
        "phase": "1.0-dual-pipeline",
        "pipeline_mode": "CS1+RAG",
        "supported_pipelines": ["CS1", "RAG"],
        "curriculum_nodes": nodes,
        "taxonomy_entries": taxonomy,
        "active_sessions": sessions,
        "ollama_reachable": ollama_ok,
        "ollama_models": models,
        "cloud_llm_configured": cloud_info["configured"],
        "cloud_provider": cloud_info["provider"],
        "cloud_model": cloud_info["model"],
        "rag_backend": rag_stats["backend"],
        "rag_chunk_count": rag_stats["total_chunks"],
        "rag_sqlite_docs": rag_docs,
        "rag_libraries": list(rag_stats["libraries"].keys()),
    }


@app.post("/api/sessions")
def create_session(payload: SessionCreateRequest) -> dict[str, Any]:
    user_id = str(uuid.uuid4())
    session_id = str(uuid.uuid4())

    with db_session() as conn:
        node = conn.execute(
            "SELECT node_id FROM CURRICULUM_DAG WHERE node_id = ?",
            (payload.start_node_id,),
        ).fetchone()
        if not node:
            raise HTTPException(status_code=400, detail=f"Invalid start_node_id: {payload.start_node_id}")

        conn.execute(
            "INSERT INTO USERS (user_id, username, role) VALUES (?, ?, ?)",
            (user_id, payload.username, payload.role),
        )
        conn.execute(
            """
            INSERT INTO SESSIONS (
                session_id, user_id, pipeline_mode, active_node_id,
                failed_turns, regression_threshold, llm_model, use_fallback
            )
            VALUES (?, ?, ?, ?, 0, ?, ?, ?)
            """,
            (
                session_id,
                user_id,
                payload.pipeline_mode,
                payload.start_node_id,
                payload.regression_threshold,
                payload.llm_model,
                1 if payload.use_fallback else 0,
            ),
        )
        dag_engine.initialize_session_mastery(conn, session_id, payload.start_node_id)
        return _build_session_snapshot(conn, session_id)


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str) -> dict[str, Any]:
    with db_session() as conn:
        return _build_session_snapshot(conn, session_id)


@app.patch("/api/sessions/{session_id}/settings")
def update_session_settings(session_id: str, payload: SessionSettingsUpdate) -> dict[str, Any]:
    with db_session() as conn:
        existing = conn.execute(
            "SELECT * FROM SESSIONS WHERE session_id = ?", (session_id,)
        ).fetchone()
        if not existing:
            raise HTTPException(status_code=404, detail="Session not found")

        new_node = payload.active_node_id or existing["active_node_id"]
        if payload.active_node_id:
            valid = conn.execute(
                "SELECT 1 FROM CURRICULUM_DAG WHERE node_id = ?", (payload.active_node_id,)
            ).fetchone()
            if not valid:
                raise HTTPException(status_code=400, detail=f"Unknown node_id: {payload.active_node_id}")
            conn.execute(
                """
                UPDATE USER_MASTERY
                SET status = CASE WHEN status = 'mastered' THEN 'mastered' ELSE 'active' END,
                    updated_at = datetime('now')
                WHERE session_id = ? AND node_id = ?
                """,
                (session_id, new_node),
            )

        new_mode = payload.pipeline_mode if payload.pipeline_mode is not None else existing["pipeline_mode"]
        new_threshold = (
            payload.regression_threshold
            if payload.regression_threshold is not None
            else existing["regression_threshold"]
        )
        new_model = payload.llm_model if payload.llm_model is not None else existing["llm_model"]
        new_fallback = (
            (1 if payload.use_fallback else 0)
            if payload.use_fallback is not None
            else existing["use_fallback"]
        )
        new_failed = 0 if (payload.reset_failed_turns or payload.active_node_id) else existing["failed_turns"]

        conn.execute(
            """
            UPDATE SESSIONS
            SET pipeline_mode = ?, active_node_id = ?, failed_turns = ?, regression_threshold = ?,
                llm_model = ?, use_fallback = ?, updated_at = datetime('now')
            WHERE session_id = ?
            """,
            (new_mode, new_node, new_failed, new_threshold, new_model, new_fallback, session_id),
        )
        return _build_session_snapshot(conn, session_id)


@app.get("/api/curriculum")
def list_curriculum() -> dict[str, Any]:
    with db_session() as conn:
        nodes = conn.execute(
            """
            SELECT c.*, COUNT(t.misconception_id) AS misconception_count
            FROM CURRICULUM_DAG c
            LEFT JOIN AST_TAXONOMY t ON t.node_id = c.node_id
            GROUP BY c.node_id
            ORDER BY c.difficulty_order ASC
            """
        ).fetchall()
    return {"nodes": [dict(n) for n in nodes]}


@app.get("/api/taxonomy")
def list_taxonomy() -> dict[str, Any]:
    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT t.*, c.concept_name
            FROM AST_TAXONOMY t
            JOIN CURRICULUM_DAG c ON c.node_id = t.node_id
            ORDER BY c.difficulty_order ASC, t.misconception_id ASC
            """
        ).fetchall()
    return {"taxonomy": [dict(r) for r in rows]}


def _run_rag_pipeline(
    session_id: str,
    query: str,
    raw_code: str = "",
    library_filter: str | None = None,
    top_k: int = 4,
    cloud_provider: str | None = None,
    allow_general_fallback: bool = True,
) -> dict[str, Any]:
    """
    Pipeline 03 — Advanced Domain-Specific RAG Pipeline:
    FastAPIGateway -> ChromaRAGEngine (Hybrid Vector + BM25 + RRF + MMR)
    -> LLMAdapter (Cloud API HTTPS / Ollama / grounded fallback)
    -> direct RAG return (bypasses ASTExtractor & ReverseASTGate) -> SQLite log.
    """
    cleaned_query = query.strip()
    if not cleaned_query:
        raise HTTPException(status_code=400, detail="RAG mode requires a non-empty 'query' string.")

    # Step 1: Read session config and close DB transaction before retrieval / HTTPS calls
    with db_session() as conn:
        session = conn.execute(
            "SELECT * FROM SESSIONS WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        session_dict = dict(session)

    # Step 2: Ensure index is populated (idempotent fast check)
    if rag_engine.count_documents() == 0:
        ingest_corpus(rag_engine=rag_engine)

    # Step 3: Hybrid vector + BM25 + RRF + MMR retrieval + confidence gate
    rag_result = rag_engine.retrieve(
        query=cleaned_query,
        top_k=top_k,
        library_filter=library_filter,
    )

    # Step 4: Dual-mode inference (bypasses ReverseASTGate deliberately)
    rag_gen = llm_adapter.generate_rag_response(
        rag_result=rag_result,
        raw_code=raw_code,
        cloud_provider=cloud_provider,
        ollama_model=session_dict["llm_model"],
        use_fallback=bool(session_dict["use_fallback"]),
        allow_general_fallback=allow_general_fallback,
    )

    # Step 5: Persist RAG interaction as sole SQLite writer
    with db_session() as conn:
        conn.execute(
            "UPDATE SESSIONS SET pipeline_mode = 'RAG', updated_at = datetime('now') WHERE session_id = ?",
            (session_id,),
        )
        cursor = conn.execute(
            """
            INSERT INTO DIALOGUE_LOGS (
                session_id, pipeline_mode, submitted_code, query_text,
                detected_misconception_id, message_text, visual_trigger,
                retrieved_sources, gate_status, leak_retries, llm_source
            )
            VALUES (?, 'RAG', ?, ?, NULL, ?, 'rag_bypass', ?, ?, 0, ?)
            """,
            (
                session_id,
                raw_code,
                cleaned_query,
                rag_gen.answer,
                json.dumps(rag_gen.citations),
                rag_gen.gate_status,
                rag_gen.llm_source,
            ),
        )
        log_id = cursor.lastrowid
        snapshot = _build_session_snapshot(conn, session_id)

    return {
        "log_id": log_id,
        "pipeline_mode": "RAG",
        "rag_response": {
            "answer": rag_gen.answer,
            "citations": rag_gen.citations,
            "llm_source": rag_gen.llm_source,
            "gate_status": rag_gen.gate_status,
            "abstained": rag_gen.abstained,
            "confidence_score": round(rag_gen.confidence_score, 4),
            "backend_used": rag_gen.backend_used,
            "reverse_ast_gate": "BYPASSED_BY_DESIGN",
        },
        "retrieval": rag_result.to_dict(),
        "snapshot": snapshot,
    }


@app.post("/api/rag/query")
def rag_query(payload: RAGQueryRequest) -> dict[str, Any]:
    """Direct endpoint for Pipeline 03 (Advanced Domain-Specific RAG)."""
    return _run_rag_pipeline(
        session_id=payload.session_id,
        query=payload.query,
        raw_code=payload.raw_code,
        library_filter=payload.library_filter,
        top_k=payload.top_k,
        cloud_provider=payload.cloud_provider,
        allow_general_fallback=payload.allow_general_fallback,
    )


@app.get("/api/rag/stats")
def rag_stats() -> dict[str, Any]:
    """Inspect vector index status, indexed libraries, and Cloud API readiness."""
    stats = rag_engine.get_stats()
    cloud = llm_adapter.get_cloud_status()
    with db_session() as conn:
        sqlite_docs = conn.execute("SELECT COUNT(*) FROM RAG_DOCUMENTS").fetchone()[0]
    return {
        **stats,
        "sqlite_documents": sqlite_docs,
        "cloud_llm": cloud,
    }


@app.post("/api/rag/ingest")
def rag_ingest(payload: RAGIngestRequest) -> dict[str, Any]:
    """Re-index built-in documentation and optionally ingest local .md/.txt/.py files."""
    try:
        result = ingest_corpus(
            docs_dir=payload.docs_dir,
            library=payload.library,
            version=payload.version,
            reset=payload.reset,
            rag_engine=rag_engine,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "status": "ok",
        **result,
        "stats": rag_engine.get_stats(),
    }


@app.post("/api/analyze")
def analyze_code(payload: AnalyzeCodeRequest) -> dict[str, Any]:
    """
    Mode Router for MisTrack:
    - pipeline_mode='CS1': ASTExtractor -> TaxonomyMatcher -> DAGRegressionEngine
      -> LLMAdapter (Ollama) -> ReverseASTGate -> SQLite Telemetry.
    - pipeline_mode='RAG': ChromaRAGEngine -> LLMAdapter (Cloud API / fallback)
      -> Direct RAG Return (bypasses AST & ReverseASTGate) -> SQLite Telemetry.
    """
    if payload.pipeline_mode == "RAG":
        return _run_rag_pipeline(
            session_id=payload.session_id,
            query=payload.query or payload.student_note,
            raw_code=payload.raw_code,
            library_filter=payload.library_filter,
            top_k=payload.top_k,
            cloud_provider=payload.cloud_provider,
            allow_general_fallback=payload.allow_general_fallback,
        )

    with db_session() as conn:
        session = conn.execute(
            "SELECT * FROM SESSIONS WHERE session_id = ?",
            (payload.session_id,),
        ).fetchone()
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        session_dict = dict(session)

        active_node = dict(
            conn.execute(
                "SELECT * FROM CURRICULUM_DAG WHERE node_id = ?",
                (session_dict["active_node_id"],),
            ).fetchone()
        )

    # Step 1: Deterministic AST extraction (zero code execution)
    extraction = ast_extractor.extract(payload.raw_code)

    # Step 2: SQLite taxonomy matching
    matches = taxonomy_matcher.match(extraction, active_node_id=active_node["node_id"])
    primary_match = matches[0] if matches else None

    is_clean_pass = extraction.syntax_valid and primary_match is None

    # Step 3: Adaptive DAG Knowledge Tracing (release DB lock before LLM HTTP call)
    with db_session() as conn:
        if is_clean_pass:
            transition = dag_engine.record_clean_pass(conn, payload.session_id)
        else:
            transition = dag_engine.record_failure(
                conn,
                payload.session_id,
                misconception_id=primary_match.misconception_id if primary_match else None,
            )
        conn.execute(
            "UPDATE SESSIONS SET pipeline_mode = 'CS1', updated_at = datetime('now') WHERE session_id = ?",
            (payload.session_id,),
        )
        updated_active_node = dict(
            conn.execute(
                "SELECT * FROM CURRICULUM_DAG WHERE node_id = ?",
                (transition.active_node_id,),
            ).fetchone()
        )

    # Step 4 & 5: LLMAdapter + ReverseASTGate (outside SQLite write lock)
    tutor_result = llm_adapter.generate_socratic_response(
        raw_code=payload.raw_code,
        student_note=payload.student_note,
        match=primary_match,
        active_node=active_node if is_clean_pass else updated_active_node,
        model=session_dict["llm_model"],
        use_fallback=bool(session_dict["use_fallback"]),
        syntax_error=extraction.syntax_error,
        regression_note=transition.note,
        clean_pass=is_clean_pass,
        advanced_to=transition.advanced_to_node,
    )

    # Step 6: Persist telemetry & build updated snapshot in a short write transaction
    with db_session() as conn:
        if tutor_result.leak_retries > 0:
            conn.execute(
                """
                INSERT INTO ADAPTIVE_EVENTS (
                    session_id, event_type, from_node_id, to_node_id, trigger_failed_turns, details
                )
                VALUES (?, 'CODE_LEAK_BLOCKED', ?, ?, ?, ?)
                """,
                (
                    payload.session_id,
                    transition.active_node_id,
                    transition.active_node_id,
                    transition.failed_turns,
                    f"ReverseASTGate blocked {tutor_result.leak_retries} code leak attempt(s): {tutor_result.gate_reason}",
                ),
            )

        cursor = conn.execute(
            """
            INSERT INTO DIALOGUE_LOGS (
                session_id, pipeline_mode, submitted_code, query_text,
                detected_misconception_id, message_text, visual_trigger,
                retrieved_sources, gate_status, leak_retries, llm_source
            )
            VALUES (?, 'CS1', ?, ?, ?, ?, ?, '[]', ?, ?, ?)
            """,
            (
                payload.session_id,
                payload.raw_code,
                payload.student_note,
                primary_match.misconception_id if primary_match else None,
                tutor_result.tutor_message,
                tutor_result.visual_trigger,
                tutor_result.gate_status,
                tutor_result.leak_retries,
                tutor_result.llm_source,
            ),
        )
        log_id = cursor.lastrowid
        snapshot = _build_session_snapshot(conn, payload.session_id)

    return {
        "log_id": log_id,
        "pipeline_mode": "CS1",
        "is_clean_pass": is_clean_pass,
        "extraction": extraction.to_dict(),
        "primary_match": primary_match.to_dict() if primary_match else None,
        "all_matches": [m.to_dict() for m in matches],
        "adaptive_transition": transition.to_dict(),
        "tutor_response": {
            "tutor_message": tutor_result.tutor_message,
            "visual_trigger": tutor_result.visual_trigger,
            "llm_source": tutor_result.llm_source,
            "gate_status": tutor_result.gate_status,
            "leak_retries": tutor_result.leak_retries,
            "gate_reason": tutor_result.gate_reason,
            "interactive_visuals_status": "DEFERRED_TO_PHASE_1",
        },
        "snapshot": snapshot,
    }


@app.get("/api/analytics/{session_id}")
def get_analytics(session_id: str) -> dict[str, Any]:
    with db_session() as conn:
        total_turns = conn.execute(
            "SELECT COUNT(*) FROM DIALOGUE_LOGS WHERE session_id = ? AND pipeline_mode = 'CS1'",
            (session_id,),
        ).fetchone()[0]
        clean_turns = conn.execute(
            """
            SELECT COUNT(*) FROM DIALOGUE_LOGS
            WHERE session_id = ? AND pipeline_mode = 'CS1' AND detected_misconception_id IS NULL
            """,
            (session_id,),
        ).fetchone()[0]
        rag_queries = conn.execute(
            "SELECT COUNT(*) FROM DIALOGUE_LOGS WHERE session_id = ? AND pipeline_mode = 'RAG'",
            (session_id,),
        ).fetchone()[0]
        rag_abstentions = conn.execute(
            """
            SELECT COUNT(*) FROM DIALOGUE_LOGS
            WHERE session_id = ? AND pipeline_mode = 'RAG' AND gate_status = 'ABSTAINED_LOW_CONFIDENCE'
            """,
            (session_id,),
        ).fetchone()[0]
        leaks_blocked = conn.execute(
            "SELECT COALESCE(SUM(leak_retries), 0) FROM DIALOGUE_LOGS WHERE session_id = ? AND pipeline_mode = 'CS1'",
            (session_id,),
        ).fetchone()[0]
        regressions = conn.execute(
            "SELECT COUNT(*) FROM ADAPTIVE_EVENTS WHERE session_id = ? AND event_type = 'REGRESSION'",
            (session_id,),
        ).fetchone()[0]
        mastered_nodes = conn.execute(
            "SELECT COUNT(*) FROM USER_MASTERY WHERE session_id = ? AND status = 'mastered'",
            (session_id,),
        ).fetchone()[0]
        extinguished = conn.execute(
            "SELECT COALESCE(SUM(misconceptions_extinguished), 0) FROM USER_MASTERY WHERE session_id = ?",
            (session_id,),
        ).fetchone()[0]
    return {
        "session_id": session_id,
        "total_submissions": total_turns,
        "clean_submissions": clean_turns,
        "rag_queries": rag_queries,
        "rag_abstentions": rag_abstentions,
        "code_leaks_blocked": leaks_blocked,
        "regression_events": regressions,
        "mastered_nodes": mastered_nodes,
        "misconceptions_extinguished": extinguished,
    }
