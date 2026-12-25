"""End-to-end verification tests for MisTrack Pipeline 03 (Advanced Domain-Specific RAG)."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.database import db_session, init_db
from backend.ingest_docs import ingest_corpus
from backend.llm_adapter import LLMAdapter
from backend.rag_corpus import BUILTIN_LIBRARY_DOCS, load_local_docs
from backend.rag_engine import ChromaRAGEngine
from backend.reverse_ast_gate import ReverseASTGate
from backend.seed_db import seed_database


class TestMisTrackRAGPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.db_path = self.tmp_dir / "test_rag.db"
        self.chroma_dir = self.tmp_dir / "chroma_db"
        self._old_db = os.environ.get("MISTRACK_DB_PATH")
        self._old_chroma = os.environ.get("MISTRACK_CHROMA_DIR")
        os.environ["MISTRACK_DB_PATH"] = str(self.db_path)
        os.environ["MISTRACK_CHROMA_DIR"] = str(self.chroma_dir)

        seed_database(self.db_path)
        self.rag_engine = ChromaRAGEngine(
            persist_dir=self.chroma_dir,
            db_path=self.db_path,
            prefer_chromadb=False,
        )
        self.ingest_summary = ingest_corpus(
            db_path=self.db_path,
            rag_engine=self.rag_engine,
            reset=True,
        )
        self.adapter = LLMAdapter(gate=ReverseASTGate())

    def tearDown(self) -> None:
        if self._old_db is None:
            os.environ.pop("MISTRACK_DB_PATH", None)
        else:
            os.environ["MISTRACK_DB_PATH"] = self._old_db
        if self._old_chroma is None:
            os.environ.pop("MISTRACK_CHROMA_DIR", None)
        else:
            os.environ["MISTRACK_CHROMA_DIR"] = self._old_chroma
        self._tmp.cleanup()

    def test_builtin_corpus_indexed(self) -> None:
        stats = self.rag_engine.get_stats()
        self.assertEqual(self.ingest_summary["builtin_docs"], len(BUILTIN_LIBRARY_DOCS))
        self.assertEqual(stats["total_chunks"], len(BUILTIN_LIBRARY_DOCS))
        for lib in ("pandas", "numpy", "scikit-learn", "fastapi", "pytorch", "python_stdlib"):
            self.assertIn(lib, stats["libraries"])

    def test_hybrid_retrieval_accuracy_across_libraries(self) -> None:
        cases = [
            ("How do I avoid SettingWithCopyWarning with df.loc?", "pandas", "pandas_loc_iloc_copy"),
            ("Explain numpy broadcasting rules with keepdims", "numpy", "numpy_broadcasting_rules"),
            ("How to prevent data leakage with sklearn Pipeline and StandardScaler?", "scikit-learn", "sklearn_pipeline_leakage"),
            ("When should I use async def vs plain def in FastAPI?", "fastapi", "fastapi_sync_vs_async"),
            ("Difference between model.eval() and torch.no_grad()", "pytorch", "pytorch_eval_no_grad"),
            ("How to use collections.Counter most_common?", "python_stdlib", "stdlib_collections_counter"),
        ]
        for query, expected_lib, expected_doc_id in cases:
            with self.subTest(expected=expected_doc_id):
                res = self.rag_engine.retrieve(query, top_k=3)
                self.assertFalse(res.abstained, f"Unexpected abstention for: {query}")
                self.assertEqual(res.chunks[0].library, expected_lib)
                self.assertEqual(res.chunks[0].doc_id, expected_doc_id)
                self.assertGreater(res.confidence_score, 0.25)

    def test_library_filter_and_top_k(self) -> None:
        res = self.rag_engine.retrieve("view copy memory slice", top_k=2, library_filter="numpy")
        self.assertFalse(res.abstained)
        self.assertLessEqual(len(res.chunks), 2)
        self.assertTrue(all(c.library == "numpy" for c in res.chunks))
        self.assertEqual(res.chunks[0].doc_id, "numpy_views_vs_copies")

    def test_confidence_gate_abstains_on_off_domain_query(self) -> None:
        res = self.rag_engine.retrieve("best sourdough bread hydration fermentation schedule", top_k=3)
        self.assertTrue(res.abstained)
        self.assertEqual(res.citations, [])
        gen = self.adapter.generate_rag_response(res)
        self.assertTrue(gen.abstained)
        self.assertEqual(gen.gate_status, "ABSTAINED_LOW_CONFIDENCE")

    def test_rag_response_bypasses_reverse_ast_gate_with_code_examples(self) -> None:
        res = self.rag_engine.retrieve("pd.merge different column names left join", top_k=3)
        gen = self.adapter.generate_rag_response(res, use_fallback=True)
        self.assertFalse(gen.abstained)
        self.assertEqual(gen.gate_status, "BYPASSED_RAG_MODE")
        self.assertEqual(gen.llm_source, "rag_grounded_fallback")
        self.assertIn("```python", gen.answer)
        self.assertIn("pd.merge", gen.answer)
        self.assertGreaterEqual(len(gen.citations), 1)

    def test_local_markdown_and_python_ingestion(self) -> None:
        docs_dir = self.tmp_dir / "custom_docs"
        docs_dir.mkdir()
        (docs_dir / "guide.md").write_text(
            "# Custom Vector Guide\n"
            "Use vector_norm to normalize embeddings.\n\n"
            "```python\n"
            "def vector_norm(v):\n"
            "    return v\n"
            "```\n",
            encoding="utf-8",
        )
        (docs_dir / "helpers.py").write_text(
            '"""Helper utilities."""\n\n'
            "def cosine_distance(a, b):\n"
            '    """Compute cosine distance between two vectors."""\n'
            "    return 0.0\n",
            encoding="utf-8",
        )
        local_docs = load_local_docs(docs_dir, library="mylib", version="0.1")
        self.assertGreaterEqual(len(local_docs), 2)

        summary = ingest_corpus(
            docs_dir=docs_dir,
            library="mylib",
            version="0.1",
            db_path=self.db_path,
            rag_engine=self.rag_engine,
        )
        self.assertGreaterEqual(summary["local_docs_added"], 2)
        res = self.rag_engine.retrieve("cosine_distance between two vectors", top_k=2, library_filter="mylib")
        self.assertFalse(res.abstained)
        self.assertIn("cosine_distance", res.chunks[0].symbol)

    def test_legacy_dialogue_logs_migration(self) -> None:
        legacy_db = self.tmp_dir / "legacy.db"
        conn = sqlite3.connect(str(legacy_db))
        conn.executescript(
            """
            CREATE TABLE USERS (user_id TEXT PRIMARY KEY, username TEXT NOT NULL, role TEXT NOT NULL);
            CREATE TABLE CURRICULUM_DAG (node_id TEXT PRIMARY KEY, concept_name TEXT NOT NULL, prerequisite_node_id TEXT, difficulty_order INTEGER NOT NULL, learning_objective TEXT NOT NULL, starter_prompt TEXT NOT NULL, starter_code TEXT NOT NULL, target_concepts TEXT NOT NULL);
            CREATE TABLE SESSIONS (session_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, pipeline_mode TEXT NOT NULL DEFAULT 'CS1', active_node_id TEXT NOT NULL, failed_turns INTEGER NOT NULL DEFAULT 0, regression_threshold INTEGER NOT NULL DEFAULT 6, llm_model TEXT NOT NULL DEFAULT 'qwen2.5-coder:7b', use_fallback INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL DEFAULT (datetime('now')), updated_at TEXT NOT NULL DEFAULT (datetime('now')));
            CREATE TABLE AST_TAXONOMY (misconception_id TEXT PRIMARY KEY, node_id TEXT NOT NULL, category TEXT NOT NULL, title TEXT NOT NULL, ast_target_pattern TEXT NOT NULL, misconception_description TEXT NOT NULL, correct_mental_model TEXT NOT NULL, socratic_baseline TEXT NOT NULL, visual_trigger TEXT NOT NULL, severity INTEGER NOT NULL DEFAULT 2, source_reference TEXT NOT NULL);
            CREATE TABLE DIALOGUE_LOGS (log_id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, timestamp TEXT NOT NULL DEFAULT (datetime('now')), submitted_code TEXT NOT NULL, detected_misconception_id TEXT, message_text TEXT NOT NULL, visual_trigger TEXT NOT NULL, gate_status TEXT NOT NULL DEFAULT 'APPROVED', leak_retries INTEGER NOT NULL DEFAULT 0, llm_source TEXT NOT NULL DEFAULT 'fallback');
            """
        )
        conn.commit()
        conn.close()

        init_db(legacy_db)
        with db_session(legacy_db) as migrated:
            cols = {row["name"] for row in migrated.execute("PRAGMA table_info(DIALOGUE_LOGS)").fetchall()}
            self.assertIn("pipeline_mode", cols)
            self.assertIn("query_text", cols)
            self.assertIn("retrieved_sources", cols)
            tables = {row["name"] for row in migrated.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            self.assertIn("RAG_DOCUMENTS", tables)

    def test_generic_single_word_does_not_force_false_doc_match(self) -> None:
        res = self.rag_engine.retrieve("what is data analytics", top_k=4)
        self.assertTrue(res.abstained)
        self.assertEqual(res.citations, [])

        # Out-of-range or fabricated [Source N] tags must be stripped cleanly
        cleaned = self.adapter._verify_and_sanitize_citations(
            "Fact one [Source 1]. Bad tag [Source 2]. Another [Source 4].",
            num_sources=1,
        )
        self.assertIn("[Source 1]", cleaned)
        self.assertNotIn("[Source 2]", cleaned)
        self.assertNotIn("[Source 4]", cleaned)

    def test_cloud_api_routing_mocked(self) -> None:
        res = self.rag_engine.retrieve("pandas merge left_on right_on", top_k=2)

        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-key", "MISTRACK_CLOUD_PROVIDER": "openai"}, clear=False):
            with patch.object(self.adapter, "_call_cloud_api", return_value="Use `pd.merge` with `left_on` and `right_on`. [Source 1]") as mock_cloud:
                gen = self.adapter.generate_rag_response(res, use_fallback=False)
                # Pass 1: grounded draft (temp=0.1); Pass 2: strict fact-check verifier (temp=0.0)
                self.assertEqual(mock_cloud.call_count, 2)
                self.assertEqual(mock_cloud.call_args_list[1].kwargs.get("temperature"), 0.0)
                self.assertEqual(gen.gate_status, "BYPASSED_RAG_MODE")
                self.assertTrue(gen.llm_source.startswith("cloud:openai:"))
                self.assertIn("+verified", gen.llm_source)
                self.assertIn("[Source 1]", gen.answer)

    def test_fastapi_gateway_dual_pipeline_if_available(self) -> None:
        try:
            from fastapi.testclient import TestClient
            from backend import gateway
        except ImportError:
            self.skipTest("fastapi not installed in active interpreter")

        gateway.rag_engine = self.rag_engine
        with TestClient(gateway.app) as client:
            health = client.get("/api/health").json()
            self.assertEqual(health["supported_pipelines"], ["CS1", "RAG"])

            session_id = client.post("/api/sessions", json={"use_fallback": True}).json()["session"]["session_id"]

            # Pipeline 02: CS1 mode
            cs1_resp = client.post(
                "/api/analyze",
                json={
                    "session_id": session_id,
                    "pipeline_mode": "CS1",
                    "raw_code": "a = 10\nb = 20\na = b\nb = a\n",
                },
            )
            self.assertEqual(cs1_resp.status_code, 200)
            self.assertEqual(cs1_resp.json()["primary_match"]["misconception_id"], "M01_SWAP_OVERWRITE")

            # Pipeline 03: RAG mode via /api/analyze mode router
            rag_resp = client.post(
                "/api/analyze",
                json={
                    "session_id": session_id,
                    "pipeline_mode": "RAG",
                    "query": "How do I prevent data leakage with sklearn Pipeline?",
                    "library_filter": "scikit-learn",
                    "top_k": 3,
                },
            )
            self.assertEqual(rag_resp.status_code, 200)
            rag_body = rag_resp.json()
            self.assertEqual(rag_body["pipeline_mode"], "RAG")
            self.assertEqual(rag_body["rag_response"]["gate_status"], "BYPASSED_RAG_MODE")
            self.assertIn("```python", rag_body["rag_response"]["answer"])

            # Analytics must keep CS1 and RAG counts strictly separated
            analytics = client.get(f"/api/analytics/{session_id}").json()
            self.assertEqual(analytics["total_submissions"], 1)
            self.assertEqual(analytics["clean_submissions"], 0)
            self.assertEqual(analytics["rag_queries"], 1)


if __name__ == "__main__":
    unittest.main()
