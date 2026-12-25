"""End-to-end verification tests for MisTrack Phase 0.5."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from backend.ast_extractor import ASTExtractor
from backend.dag_regression import DAGRegressionEngine
from backend.database import db_session
from backend.llm_adapter import LLMAdapter
from backend.reverse_ast_gate import ReverseASTGate
from backend.seed_db import seed_database
from backend.taxonomy_matcher import TaxonomyMatcher


class TestMisTrackPhase05(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "test_mistrack.db"
        os.environ["MISTRACK_DB_PATH"] = str(self.db_path)
        self.counts = seed_database(self.db_path)
        self.extractor = ASTExtractor()
        self.matcher = TaxonomyMatcher(self.db_path)
        self.gate = ReverseASTGate()
        self.dag = DAGRegressionEngine()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_database_seeded_completely(self) -> None:
        self.assertEqual(self.counts["curriculum_nodes"], 10)
        self.assertEqual(self.counts["taxonomy_entries"], 28)

    def test_ast_extractor_and_taxonomy_matcher(self) -> None:
        cases = [
            ("a = 10\nb = 20\na = b\nb = a\n", "M01_SWAP_OVERWRITE"),
            ("5 = x\n", "M02_REVERSE_ASSIGNMENT"),
            ("x = 1\nx = 2\n", "M03_DEAD_OVERWRITE"),
            ("x = 5\nx == 10\n", "M04_EQUALITY_FOR_ASSIGN"),
            ("age = '19'\nnext_age = age + 5\n", "M06_STR_INT_MIX"),
            ("choice = 'no'\nif choice == 'yes' or 'y':\n    ok = True\n", "M09_OR_TRUTHY_TRAP"),
            ("n = 5\nwhile n > 0:\n    print(n)\n", "M13_INFINITE_WHILE"),
            ("for i in range(1, 6):\n    total = 0\n    total += i\n", "M15_ACCUMULATOR_RESET"),
            ("scores = [1, 2]\nscores = scores.append(3)\n", "M19_INPLACE_NONE_ASSIGN"),
            ("orig = [1, 2]\nbackup = orig\nbackup.append(3)\n", "M22_LIST_ALIASING"),
            ("def dbl(x):\n    print(x * 2)\nres = dbl(4)\n", "M24_PRINT_VS_RETURN"),
            ("def add_item(x, items=[]):\n    items.append(x)\n    return items\n", "M25_MUTABLE_DEFAULT_ARG"),
            ("count = 0\ndef inc():\n    count = count + 1\n    return count\n", "M27_UNBOUND_LOCAL_GLOBAL"),
            ("def fact(n):\n    return n * fact(n - 1)\n", "M28_RECURSION_NO_BASE"),
        ]
        for code, expected_id in cases:
            with self.subTest(expected=expected_id):
                ext = self.extractor.extract(code)
                matches = self.matcher.match(ext)
                ids = [m.misconception_id for m in matches]
                self.assertIn(expected_id, ids, f"Expected {expected_id}, got {ids}")

    def test_reverse_ast_gate_blocks_code_and_approves_prose(self) -> None:
        # Executable Python payload must be blocked
        leaked = json.dumps({"tutor_message": "a, b = b, a", "visual_trigger": "memory_swap_overwrite"})
        self.assertFalse(self.gate.inspect(leaked).approved)

        # Fenced Python block inside prose must be blocked
        fenced = json.dumps(
            {
                "tutor_message": "Try this instead:\n```python\ntemp = a\na = b\nb = temp\n```",
                "visual_trigger": "memory_swap_overwrite",
            }
        )
        self.assertFalse(self.gate.inspect(fenced).approved)

        # Pure Socratic prose must pass
        safe = json.dumps(
            {
                "tutor_message": "Trace your two assignment lines one at a time. After the first line finishes, where did the original value go?",
                "visual_trigger": "memory_swap_overwrite",
            }
        )
        verdict = self.gate.inspect(safe)
        self.assertTrue(verdict.approved)
        self.assertEqual(verdict.visual_trigger, "memory_swap_overwrite")

    def test_dag_regression_and_forward_advancement(self) -> None:
        with db_session(self.db_path) as conn:
            conn.execute("INSERT INTO USERS (user_id, username, role) VALUES ('u1', 'Tester', 'student')")
            conn.execute(
                """
                INSERT INTO SESSIONS (session_id, user_id, pipeline_mode, active_node_id, failed_turns, regression_threshold)
                VALUES ('s1', 'u1', 'CS1', 'N03_BOOLEAN_CONDITIONALS', 0, 3)
                """
            )
            self.dag.initialize_session_mastery(conn, "s1", "N03_BOOLEAN_CONDITIONALS")

            # Fail 2 times -> stay on N03
            t1 = self.dag.record_failure(conn, "s1", "M09_OR_TRUTHY_TRAP")
            self.assertEqual(t1.transition_type, "NONE")
            self.assertEqual(t1.failed_turns, 1)

            t2 = self.dag.record_failure(conn, "s1", "M09_OR_TRUTHY_TRAP")
            self.assertEqual(t2.transition_type, "NONE")
            self.assertEqual(t2.failed_turns, 2)

            # 3rd failure hits threshold -> regress to N02_TYPES_EXPRESSIONS and reset k=0
            t3 = self.dag.record_failure(conn, "s1", "M09_OR_TRUTHY_TRAP")
            self.assertEqual(t3.transition_type, "REGRESSION")
            self.assertEqual(t3.active_node_id, "N02_TYPES_EXPRESSIONS")
            self.assertEqual(t3.failed_turns, 0)

            # Clean pass on N02 -> master N02 and advance to N03
            t4 = self.dag.record_clean_pass(conn, "s1")
            self.assertEqual(t4.transition_type, "ADVANCEMENT")
            self.assertEqual(t4.active_node_id, "N03_BOOLEAN_CONDITIONALS")

    def test_deterministic_socratic_fallback(self) -> None:
        adapter = LLMAdapter(gate=self.gate)
        ext = self.extractor.extract("original = [1, 2]\nbackup = original\nbackup.append(3)\n")
        matches = self.matcher.match(ext, active_node_id="N07_ALIASING_MUTABILITY")
        res = adapter.generate_socratic_response(
            raw_code="original = [1, 2]\nbackup = original\nbackup.append(3)\n",
            student_note="Why did original change?",
            match=matches[0],
            active_node={"node_id": "N07_ALIASING_MUTABILITY", "concept_name": "Aliasing", "learning_objective": "References"},
            use_fallback=True,
        )
        self.assertEqual(res.gate_status, "APPROVED")
        self.assertEqual(res.llm_source, "deterministic_fallback")
        self.assertEqual(res.visual_trigger, "heap_aliasing_pointers")


if __name__ == "__main__":
    unittest.main()
