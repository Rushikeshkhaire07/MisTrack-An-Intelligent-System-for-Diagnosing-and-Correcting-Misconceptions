"""Export MisTrack's SQLite knowledge base into SFT fine-tuning JSONL datasets.

Generates strictly verified, hints-only (zero full code) training examples from:
  - AST_TAXONOMY (28 CS1 Python misconceptions) -> Socratic zero-code tutoring
  - CURRICULUM_DAG (10 concepts) -> conceptual self-study guidance
  - RAG_DOCUMENTS (20+ library docs) -> grounded hints + exact [Source 1] citations
  - Negative / out-of-corpus examples -> teaches the model NOT to hallucinate citations

Usage:
    python -m backend.build_finetune_dataset
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = ROOT_DIR / "data" / "mistrack.db"
DEFAULT_OUT_DIR = ROOT_DIR / "data" / "finetune"

SYSTEM_CS1 = (
    "You are MisTrack, a Socratic CS1 Python tutor. "
    "Respond ONLY with a valid JSON object containing exactly two string keys: "
    '{"tutor_message": "...", "visual_trigger": "..."}. '
    "STRICT RULE: NEVER output executable Python code, fixed solutions, or markdown code blocks. "
    "Give concise hints and end with a guiding question."
)

SYSTEM_RAG = (
    "You are MisTrack, an accurate self-study Python & library learning mentor whose job is to give "
    "verified hints, clear explanations of *why* techniques work, and practice prompts. "
    "STRICT RULES: "
    "(1) NEVER output full code, complete solutions, runnable snippets, or fenced markdown code blocks (```). "
    "(2) NEVER fabricate APIs, parameters, facts, or citations. "
    "(3) ONLY cite `[Source N]` when that EXACT fact appears in that exact `[Source N]` block. "
    "(4) Format concisely as: **Core Idea**, **Hints & Techniques**, **Why It Works**, and **Try It Yourself**."
)

NEGATIVE_GENERAL_EXAMPLES: list[tuple[str, str]] = [
    (
        "what is data analytics",
        (
            "**Core Idea**\n"
            "Data analytics is the process of inspecting, cleaning, transforming, and modeling raw data "
            "to discover patterns and support evidence-based decisions.\n\n"
            "**Hints & Techniques**\n"
            "* Break the workflow into stages: collection, cleaning, exploratory analysis, modeling, and communication.\n"
            "* Look into descriptive statistics (what happened) vs diagnostic analysis (why it happened).\n"
            "* Explore Python tools for tabular handling (`pandas`) and plotting (`matplotlib`) once you have clean data.\n\n"
            "**Why It Works**\n"
            "Structured metrics replace guesswork with repeatable, verifiable conclusions drawn directly from data.\n\n"
            "**Try It Yourself**\n"
            "Pick one dataset from your daily life and write down three questions you could answer by summarizing it."
        ),
    ),
    (
        "what is python",
        (
            "**Core Idea**\n"
            "Python is a high-level, interpreted programming language designed for readability, fast prototyping, "
            "and a rich ecosystem of libraries.\n\n"
            "**Hints & Techniques**\n"
            "* Notice how Python uses indentation instead of braces to define code blocks.\n"
            "* Explore Python's core paradigms: procedural, object-oriented, and functional styles.\n"
            "* Remember Python is dynamically typed, so variables hold references to typed objects.\n\n"
            "**Why It Works**\n"
            "Clear English-like syntax reduces cognitive overhead so you can focus on problem-solving logic rather than boilerplate.\n\n"
            "**Try It Yourself**\n"
            "Compare how Python expresses a simple loop vs another language you know — what feels simpler or stricter?"
        ),
    ),
    (
        "write python program to reverse a string",
        (
            "**Core Idea**\n"
            "Python supports stepping backwards through any sequence using slice notation with a negative step.\n\n"
            "**Hints & Techniques**\n"
            "* Think about the three slice slots: start, stop, and step.\n"
            "* Consider what leaving start and stop empty while setting step to `-1` does.\n"
            "* Test edge cases mentally: empty strings and single-character strings.\n\n"
            "**Why It Works**\n"
            "A negative step instructs Python's sequence indexing to traverse from the final index back to the beginning.\n\n"
            "**Try It Yourself**\n"
            "Try reversing a word using a single slice expression, then check what happens with an empty string."
        ),
    ),
]


def _make_chat_example(system: str, user: str, assistant: str, source_tag: str) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "metadata": {"source": source_tag},
    }


def _make_gemini_example(system: str, user: str, assistant: str) -> dict[str, str]:
    return {
        "text_input": f"{system}\n\n{user}",
        "output": assistant,
    }


def build_datasets(
    db_path: Path = DEFAULT_DB_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row

    chat_rows: list[dict[str, Any]] = []
    gemini_rows: list[dict[str, str]] = []

    def add(system: str, user: str, assistant: str, tag: str) -> None:
        chat_rows.append(_make_chat_example(system, user, assistant, tag))
        gemini_rows.append(_make_gemini_example(system, user, assistant))

    # 1. CS1 Socratic misconception examples (zero code, strict JSON output)
    taxonomy = conn.execute(
        """
        SELECT t.*, d.concept_name, d.learning_objective
        FROM AST_TAXONOMY t
        LEFT JOIN CURRICULUM_DAG d ON d.node_id = t.node_id
        ORDER BY t.misconception_id
        """
    ).fetchall()
    for row in taxonomy:
        user_prompt = (
            f"Active Concept: {row['concept_name'] or row['node_id']}\n"
            f"Learning Objective: {row['learning_objective'] or ''}\n"
            f"Detected Misconception: {row['title']}\n"
            f"Pattern: {row['ast_target_pattern']}\n"
            f"Misconception Summary: {row['misconception_description']}\n"
            f"Required visual_trigger: {row['visual_trigger']}"
        )
        assistant_payload = json.dumps(
            {
                "tutor_message": (
                    f"I spotted a pattern related to {row['title']}. {row['socratic_baseline']}"
                ),
                "visual_trigger": row["visual_trigger"],
            },
            ensure_ascii=False,
        )
        add(SYSTEM_CS1, user_prompt, assistant_payload, f"taxonomy:{row['misconception_id']}")

        # Second varied phrasing focusing on the correct mental model (still zero code)
        user_prompt_alt = (
            f"Student Question: Why is my approach causing '{row['title']}' "
            f"in {row['concept_name'] or row['node_id']}?\n"
            "Give hints and the mental model without writing code."
        )
        assistant_alt = (
            f"**Core Idea**\n{row['correct_mental_model']}\n\n"
            f"**Hints & Techniques**\n"
            f"* Watch out for the misconception: {row['misconception_description']}\n"
            f"* Focus on the underlying pattern (`{row['ast_target_pattern']}`).\n\n"
            f"**Why It Works**\n{row['correct_mental_model']}\n\n"
            f"**Try It Yourself**\n{row['socratic_baseline']}"
        )
        add(SYSTEM_RAG, user_prompt_alt, assistant_alt, f"taxonomy_hint:{row['misconception_id']}")

    # 2. Curriculum DAG concept-intro examples
    dag_nodes = conn.execute("SELECT * FROM CURRICULUM_DAG ORDER BY difficulty_order").fetchall()
    for node in dag_nodes:
        user_prompt = (
            f"I want to self-study {node['concept_name']}. "
            "Give me a learning hint and starting focus without giving me the solution code."
        )
        assistant_text = (
            f"**Core Idea**\n{node['learning_objective']}\n\n"
            f"**Hints & Techniques**\n"
            f"* Key ideas to focus on: {node['target_concepts']}.\n"
            f"* Start with the prompt mentally before typing: {node['starter_prompt']}\n\n"
            f"**Why It Works**\n"
            f"Breaking `{node['concept_name']}` into small mental checks helps you catch misconceptions early.\n\n"
            f"**Try It Yourself**\n{node['starter_prompt']}"
        )
        add(SYSTEM_RAG, user_prompt, assistant_text, f"dag:{node['node_id']}")

    # 3. Grounded RAG doc examples (strict [Source 1] citation, zero full code)
    rag_docs = conn.execute("SELECT * FROM RAG_DOCUMENTS ORDER BY library, doc_id").fetchall()
    for doc in rag_docs:
        first_sentence = doc["content"].split(".")[0].strip() + "."
        context_block = (
            f"[Source 1] {doc['library']} ({doc['version']}) — {doc['symbol']} | {doc['title']}\n"
            f"{doc['content']}"
        )
        user_prompt = (
            f"Question: Explain {doc['symbol']} in {doc['library']} ({doc['title']}). "
            "Give hints only, no full code.\n\n"
            f"Retrieved Documentation Context:\n{context_block}"
        )
        assistant_text = (
            f"**Core Idea**\n{first_sentence} [Source 1]\n\n"
            f"**Hints & Techniques**\n"
            f"* Key API/concept to practice: `{doc['symbol']}` in `{doc['library']}` ({doc['version']}) [Source 1].\n"
            f"* Read closely how the doc describes its behavior: {doc['content']} [Source 1]\n\n"
            f"**Why It Works**\n"
            f"Applying `{doc['symbol']}` as documented prevents subtle bugs related to {doc['section'].lower()} [Source 1].\n\n"
            f"**Try It Yourself**\n"
            f"Write a tiny experiment using `{doc['symbol']}` and verify the output against the documented behavior above [Source 1]."
        )
        add(SYSTEM_RAG, user_prompt, assistant_text, f"rag:{doc['doc_id']}")

    # 4. Negative / out-of-corpus examples (teaches zero fake citations!)
    for idx, (question, answer) in enumerate(NEGATIVE_GENERAL_EXAMPLES, start=1):
        user_prompt = (
            f"Question: {question}\n\n"
            "Verified Reference Context: NONE (do not include any [Source N] citations)."
        )
        add(SYSTEM_RAG, user_prompt, answer, f"negative_no_citation:{idx}")

    conn.close()

    chat_path = out_dir / "mistrack_sft_chat.jsonl"
    gemini_path = out_dir / "mistrack_gemini_tune.jsonl"

    with chat_path.open("w", encoding="utf-8") as f:
        for row in chat_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with gemini_path.open("w", encoding="utf-8") as f:
        for row in gemini_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "total_examples": len(chat_rows),
        "taxonomy_rows": len(taxonomy),
        "dag_rows": len(dag_nodes),
        "rag_rows": len(rag_docs),
        "negative_rows": len(NEGATIVE_GENERAL_EXAMPLES),
        "chat_jsonl": str(chat_path),
        "gemini_jsonl": str(gemini_path),
    }


if __name__ == "__main__":
    summary = build_datasets()
    print(json.dumps(summary, indent=2))
