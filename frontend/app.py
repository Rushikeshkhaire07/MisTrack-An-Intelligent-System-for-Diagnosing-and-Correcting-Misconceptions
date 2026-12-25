"""StreamlitUI (Phase 0.5): Dark-Theme Neuro-Symbolic Diagnostic Workbench for MisTrack."""

from __future__ import annotations

import html
import json
import os
from typing import Any

import requests
import streamlit as st

API_BASE_URL = os.getenv("MISTRACK_API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="MisTrack Phase 0.5 — Neuro-Symbolic Python Workbench",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Dark Workbench CSS (Obsidian + Indigo + Cyan, zero harsh red)
st.markdown(
    """
    <style>
    :root {
        --bg-canvas: #090D16;
        --bg-panel: #111827;
        --bg-elevated: #161E2E;
        --border-subtle: #1F2937;
        --border-accent: #312E81;
        --indigo: #6366F1;
        --cyan: #22D3EE;
        --emerald: #10B981;
        --amber: #F59E0B;
        --violet: #A78BFA;
        --text-main: #F1F5F9;
        --text-muted: #94A3B8;
    }

    .stApp {
        background: radial-gradient(circle at top right, #111936 0%, #090D16 48%);
        color: var(--text-main);
    }

    section[data-testid="stSidebar"] {
        background-color: #0D1322;
        border-right: 1px solid #1E293B;
    }

    /* Top Telemetry Ribbon */
    .mt-header {
        background: linear-gradient(135deg, #111827 0%, #172038 100%);
        border: 1px solid #26324B;
        border-radius: 12px;
        padding: 16px 22px;
        margin-bottom: 16px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
    }
    .mt-brand {
        font-size: 1.35rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #F8FAFC;
    }
    .mt-brand span {
        color: #22D3EE;
    }
    .mt-phase-pill {
        display: inline-block;
        background: rgba(99, 102, 241, 0.18);
        border: 1px solid rgba(99, 102, 241, 0.55);
        color: #C7D2FE;
        font-size: 0.72rem;
        font-weight: 700;
        padding: 3px 10px;
        border-radius: 999px;
        margin-left: 10px;
        vertical-align: middle;
        letter-spacing: 0.04em;
    }

    .mt-kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 12px;
        margin-bottom: 18px;
    }
    .mt-kpi-card {
        background: #111827;
        border: 1px solid #1F2A40;
        border-radius: 10px;
        padding: 12px 15px;
    }
    .mt-kpi-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 4px;
    }
    .mt-kpi-value {
        font-size: 1.05rem;
        font-weight: 700;
        color: #F8FAFC;
    }
    .mt-kpi-sub {
        font-size: 0.75rem;
        color: #22D3EE;
        margin-top: 2px;
    }

    /* Mission Card */
    .mt-mission {
        background: #111827;
        border: 1px solid #26324B;
        border-left: 4px solid #6366F1;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 14px;
    }
    .mt-mission-title {
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #22D3EE;
        margin-bottom: 4px;
    }
    .mt-mission-heading {
        font-size: 1.08rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-bottom: 6px;
    }
    .mt-mission-body {
        font-size: 0.9rem;
        color: #CBD5E1;
        line-height: 1.48;
    }

    /* Diagnostic Feed Card */
    .mt-diag-card {
        background: #111827;
        border: 1px solid #222F46;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }
    .mt-diag-card.clean {
        border-left: 4px solid #10B981;
    }
    .mt-diag-card.misconception {
        border-left: 4px solid #F59E0B;
    }
    .mt-diag-meta {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 8px;
    }
    .mt-badge {
        font-size: 0.72rem;
        font-weight: 700;
        padding: 2px 9px;
        border-radius: 999px;
        display: inline-block;
    }
    .mt-badge-amber {
        background: rgba(245, 158, 11, 0.16);
        border: 1px solid rgba(245, 158, 11, 0.5);
        color: #FDE68A;
    }
    .mt-badge-emerald {
        background: rgba(16, 185, 129, 0.16);
        border: 1px solid rgba(16, 185, 129, 0.5);
        color: #A7F3D0;
    }
    .mt-badge-cyan {
        background: rgba(34, 211, 238, 0.14);
        border: 1px solid rgba(34, 211, 238, 0.45);
        color: #A5F3FC;
    }
    .mt-badge-indigo {
        background: rgba(99, 102, 241, 0.16);
        border: 1px solid rgba(99, 102, 241, 0.45);
        color: #C7D2FE;
    }
    .mt-diag-prose {
        font-size: 0.94rem;
        color: #F1F5F9;
        line-height: 1.55;
        margin-bottom: 10px;
    }
    .mt-diag-footer {
        font-size: 0.74rem;
        color: #94A3B8;
        border-top: 1px solid #1E293B;
        padding-top: 7px;
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 8px;
    }

    /* Mental Model Split Boxes */
    .mt-mm-box {
        background: #111827;
        border: 1px solid #243047;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }
    .mt-mm-box.faulty { border-top: 3px solid #F59E0B; }
    .mt-mm-box.correct { border-top: 3px solid #10B981; }

    /* DAG Node Row */
    .mt-dag-node {
        background: #111827;
        border: 1px solid #1F2A40;
        border-radius: 9px;
        padding: 10px 14px;
        margin-bottom: 8px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .mt-dag-node.active { border-color: #6366F1; background: #161E35; }
    .mt-dag-node.mastered { border-color: #10B981; }
    .mt-dag-node.regressed { border-color: #F59E0B; }

    /* Monospace Code Editor Styling */
    textarea {
        font-family: 'JetBrains Mono', 'Fira Code', 'Consolas', monospace !important;
        font-size: 0.9rem !important;
        background-color: #0D1322 !important;
        color: #E2E8F0 !important;
        border: 1px solid #26324B !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


PRESET_SNIPPETS: dict[str, dict[str, str]] = {
    "— Load a CS1 Test Preset —": {"code": "", "node": ""},
    "Swap Overwrite (M01 - Variables)": {
        "node": "N01_VARS_ASSIGN",
        "code": "a = 10\nb = 20\na = b\nb = a\n",
    },
    "String + Int Mix (M06 - Types)": {
        "node": "N02_TYPES_EXPRESSIONS",
        "code": "age_text = '19'\nnext_age = age_text + 5\n",
    },
    "Boolean `or` Truthy Trap (M09 - Conditionals)": {
        "node": "N03_BOOLEAN_CONDITIONALS",
        "code": "choice = 'no'\nif choice == 'yes' or 'y':\n    status = 'accepted'\n",
    },
    "Infinite While Loop (M13 - While)": {
        "node": "N04_WHILE_LOOPS",
        "code": "n = 5\nwhile n > 0:\n    print(n)\n",
    },
    "Accumulator Reset Inside Loop (M15 - For)": {
        "node": "N05_FOR_LOOPS_RANGE",
        "code": "for i in range(1, 6):\n    total = 0\n    total = total + i\n",
    },
    "In-Place `append()` Returns None (M19 - Lists)": {
        "node": "N06_LISTS_INDEXING",
        "code": "scores = [10, 20, 30]\nscores = scores.append(40)\n",
    },
    "Mutable List Aliasing (M22 - Aliasing)": {
        "node": "N07_ALIASING_MUTABILITY",
        "code": "original = [1, 2, 3]\nbackup = original\nbackup.append(99)\n",
    },
    "Print vs Return (M24 - Functions)": {
        "node": "N08_FUNCTIONS_RETURN",
        "code": "def double_value(x):\n    print(x * 2)\n\nresult = double_value(7)\n",
    },
    "UnboundLocal Reassignment (M27 - Scope)": {
        "node": "N09_SCOPE_LEGB",
        "code": "count = 0\ndef increment():\n    count = count + 1\n    return count\n",
    },
    "Recursion Missing Base Case (M28 - Recursion)": {
        "node": "N10_RECURSION_BASE",
        "code": "def factorial(n):\n    return n * factorial(n - 1)\n",
    },
    "Clean Solution (Pass & Advance)": {
        "node": "",
        "code": "a = 10\nb = 20\ntemp = a\na = b\nb = temp\n",
    },
}


def api_get(path: str) -> dict[str, Any] | None:
    try:
        r = requests.get(f"{API_BASE_URL}{path}", timeout=6)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        st.error(f"FastAPIGateway unreachable at {API_BASE_URL}: {exc}")
        return None


def api_post(path: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    try:
        r = requests.post(f"{API_BASE_URL}{path}", json=payload, timeout=130)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        st.error(f"Request to {path} failed: {exc}")
        return None


def api_patch(path: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    try:
        r = requests.patch(f"{API_BASE_URL}{path}", json=payload, timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        st.error(f"Update to {path} failed: {exc}")
        return None


def ensure_session() -> None:
    if "snapshot" not in st.session_state or st.session_state["snapshot"] is None:
        health = api_get("/api/health")
        if not health:
            st.stop()
        st.session_state["health"] = health
        installed_models = health.get("ollama_models") or []
        default_model = installed_models[0] if installed_models else "qwen2.5-coder:7b"
        created = api_post(
            "/api/sessions",
            {
                "username": "CS1 Learner",
                "role": "student",
                "start_node_id": "N01_VARS_ASSIGN",
                "regression_threshold": 6,
                "llm_model": default_model,
                "use_fallback": not health.get("ollama_reachable", False),
            },
        )
        if not created:
            st.stop()
        st.session_state["snapshot"] = created
        st.session_state["editor_code"] = created["active_node"]["starter_code"]
        st.session_state["last_analysis"] = None
        st.session_state["last_rag_result"] = None
        st.session_state["reveal_mental_model"] = False


ensure_session()
snapshot: dict[str, Any] = st.session_state["snapshot"]
session_data: dict[str, Any] = snapshot["session"]
active_node: dict[str, Any] = snapshot["active_node"]
curriculum_progress: list[dict[str, Any]] = snapshot["curriculum_progress"]
dialogue_logs: list[dict[str, Any]] = snapshot["dialogue_logs"]
adaptive_events: list[dict[str, Any]] = snapshot["adaptive_events"]
health_info: dict[str, Any] = st.session_state.get("health", {})

# ---------------- SIDEBAR CONTROLS ----------------
with st.sidebar:
    st.markdown("### ⚡ MisTrack Control Deck")
    st.caption("Phase 0.5 • Local Neuro-Symbolic Engine (No Docker)")

    ollama_online = health_info.get("ollama_reachable", False)
    ollama_models = health_info.get("ollama_models", [])
    model_options = list(
        dict.fromkeys(
            ollama_models
            + ["qwen2.5-coder:7b", "llama3.1:8b", "qwen2.5-coder:3b", "llama3.2:3b", "mistral:7b"]
        )
    )

    st.markdown(
        f"**Ollama Engine:** {'🟢 Online' if ollama_online else '🟡 Offline (Fallback Active)'}"
    )

    current_model = session_data.get("llm_model", "qwen2.5-coder:7b")
    model_idx = model_options.index(current_model) if current_model in model_options else 0
    selected_model = st.selectbox("Local Ollama Model", model_options, index=model_idx)

    use_fallback = st.toggle(
        "Deterministic Socratic Fallback",
        value=bool(session_data.get("use_fallback", 1)),
        help="Guarantees instant, zero-leak Socratic guidance from AST_TAXONOMY even without Ollama running.",
    )

    threshold = st.slider(
        "DAG Regression Threshold (k)",
        min_value=1,
        max_value=10,
        value=int(session_data.get("regression_threshold", 6)),
        help="Blueprint default is 6. Lower to 2–3 to demonstrate prerequisite regression quickly.",
    )

    if st.button("Apply Engine Settings", use_container_width=True):
        updated = api_patch(
            f"/api/sessions/{session_data['session_id']}/settings",
            {
                "llm_model": selected_model,
                "use_fallback": use_fallback,
                "regression_threshold": threshold,
            },
        )
        if updated:
            st.session_state["snapshot"] = updated
            st.toast("Session settings updated.")
            st.rerun()

    st.divider()
    st.markdown("#### Quick Node Switcher")
    node_labels = {f"{n['difficulty_order']:02d}. {n['concept_name']}": n["node_id"] for n in curriculum_progress}
    current_label = next(
        (lbl for lbl, nid in node_labels.items() if nid == active_node["node_id"]),
        list(node_labels.keys())[0],
    )
    chosen_node_label = st.selectbox(
        "Jump to Curriculum Node",
        list(node_labels.keys()),
        index=list(node_labels.keys()).index(current_label),
    )
    if st.button("Load Selected Node", use_container_width=True):
        target_nid = node_labels[chosen_node_label]
        updated = api_patch(
            f"/api/sessions/{session_data['session_id']}/settings",
            {"active_node_id": target_nid, "reset_failed_turns": True},
        )
        if updated:
            st.session_state["snapshot"] = updated
            st.session_state["editor_code"] = updated["active_node"]["starter_code"]
            st.session_state["last_analysis"] = None
            st.rerun()

    if st.button("Start Fresh Session", use_container_width=True):
        st.session_state["snapshot"] = None
        st.rerun()

    st.divider()
    st.markdown("#### Pipeline 03 · Advanced RAG")
    rag_backend_label = health_info.get("rag_backend", "local_hybrid")
    rag_chunk_count = health_info.get("rag_chunk_count", 0)
    cloud_configured = health_info.get("cloud_llm_configured", False)
    cloud_provider = health_info.get("cloud_provider", "none")
    st.caption(f"Vector index: `{rag_backend_label}` ({rag_chunk_count} chunks)")
    st.caption(
        f"Cloud API: {cloud_provider} (HTTPS ready)" if cloud_configured else "Cloud API: Offline (Ollama / Grounded Fallback)"
    )
    if st.button("Re-index Library Docs", width="stretch", icon=":material/refresh:"):
        reindexed = api_post("/api/rag/ingest", {"reset": False})
        if reindexed:
            health_refresh = api_get("/api/health")
            if health_refresh:
                st.session_state["health"] = health_refresh
            st.toast(f"Indexed {reindexed.get('vector_index_total', 0)} chunks via {reindexed.get('backend')}.")
            st.rerun()

    st.divider()
    with st.expander("Taxonomy Database (28 CS1 Rules)", expanded=False, on_change="rerun") as tax_exp:
        if tax_exp.open:
            tax_resp = api_get("/api/taxonomy")
            if tax_resp:
                for item in tax_resp["taxonomy"]:
                    st.markdown(f"**{item['misconception_id']}** · {item['title']}")
                    st.caption(f"{item['category']} | Trigger: `{item['visual_trigger']}`")

# ---------------- PIPELINE MODE ROUTER TOGGLE ----------------
MODE_LABELS = {
    "CS1 Deterministic Tutor": "CS1",
    "Advanced Domain RAG": "RAG",
}
selected_mode_label = st.segmented_control(
    "Active pipeline mode",
    options=list(MODE_LABELS.keys()),
    default="CS1 Deterministic Tutor" if session_data.get("pipeline_mode", "CS1") == "CS1" else "Advanced Domain RAG",
    key="pipeline_mode_selector",
)
active_pipeline_mode = MODE_LABELS.get(selected_mode_label or "CS1 Deterministic Tutor", "CS1")

# Split logs by pipeline mode so CS1 telemetry and RAG answers stay strictly separated
cs1_logs = [l for l in dialogue_logs if l.get("pipeline_mode", "CS1") == "CS1"]
rag_logs = [l for l in dialogue_logs if l.get("pipeline_mode") == "RAG"]

# ---------------- TOP TELEMETRY RIBBON ----------------
mastered_count = sum(1 for n in curriculum_progress if n["status"] == "mastered")
total_nodes = len(curriculum_progress)
leaks_blocked = sum(int(l.get("leak_retries", 0)) for l in cs1_logs)
k_val = int(session_data.get("failed_turns", 0))
k_max = int(session_data.get("regression_threshold", 6))
engine_label = "Deterministic Socratic" if session_data.get("use_fallback") else f"Ollama ({session_data.get('llm_model')})"

if active_pipeline_mode == "RAG":
    rag_backend_txt = html.escape(str(health_info.get("rag_backend", "local_hybrid")))
    rag_chunks_txt = int(health_info.get("rag_chunk_count", 0))
    cloud_badge = (
        f"Cloud ({html.escape(str(health_info.get('cloud_provider', 'none')))})"
        if health_info.get("cloud_llm_configured")
        else "Ollama / Grounded Fallback"
    )
    st.markdown(
        f"""
        <div class="mt-header">
            <div>
                <span class="mt-brand">Mis<span>Track</span> Workbench</span>
                <span class="mt-phase-pill">PIPELINE 03 · ADVANCED DOMAIN-SPECIFIC RAG</span>
            </div>
            <div style="font-size:0.82rem; color:#94A3B8;">
                Reverse-AST Gate: <strong style="color:#22D3EE;">Bypassed by Design</strong> &nbsp;|&nbsp;
                Queries Logged: <strong style="color:#10B981;">{len(rag_logs)}</strong>
            </div>
        </div>
        <div class="mt-kpi-grid">
            <div class="mt-kpi-card">
                <div class="mt-kpi-label">Vector Engine</div>
                <div class="mt-kpi-value">{rag_backend_txt}</div>
                <div class="mt-kpi-sub">Hybrid Dense + BM25 + RRF + MMR</div>
            </div>
            <div class="mt-kpi-card">
                <div class="mt-kpi-label">Indexed Corpus</div>
                <div class="mt-kpi-value">{rag_chunks_txt} Chunks</div>
                <div class="mt-kpi-sub">{len(health_info.get('rag_libraries', []))} Libraries Ready</div>
            </div>
            <div class="mt-kpi-card">
                <div class="mt-kpi-label">Inference Route</div>
                <div class="mt-kpi-value">{cloud_badge}</div>
                <div class="mt-kpi-sub">Permits runnable code examples</div>
            </div>
            <div class="mt-kpi-card">
                <div class="mt-kpi-label">Firewall Policy</div>
                <div class="mt-kpi-value">BYPASSED_RAG_MODE</div>
                <div class="mt-kpi-sub">Confidence abstention active</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        f"""
        <div class="mt-header">
            <div>
                <span class="mt-brand">Mis<span>Track</span> Workbench</span>
                <span class="mt-phase-pill">PIPELINE 02 · CS1 DETERMINISTIC PIPELINE</span>
            </div>
            <div style="font-size:0.82rem; color:#94A3B8;">
                Adaptive Learning: <strong style="color:#10B981;">Active</strong> &nbsp;|&nbsp;
                Interactive Visuals: <strong style="color:#A78BFA;">Queued for Phase 1</strong>
            </div>
        </div>
        <div class="mt-kpi-grid">
            <div class="mt-kpi-card">
                <div class="mt-kpi-label">Active DAG Concept</div>
                <div class="mt-kpi-value">{html.escape(str(active_node['node_id']))}</div>
                <div class="mt-kpi-sub">{html.escape(str(active_node['concept_name']))}</div>
            </div>
            <div class="mt-kpi-card">
                <div class="mt-kpi-label">DAG Regression Pressure</div>
                <div class="mt-kpi-value">{k_val} / {k_max} failed turns</div>
                <div class="mt-kpi-sub">Prereq: {html.escape(str(active_node['prerequisite_node_id'] or 'Root Node'))}</div>
            </div>
            <div class="mt-kpi-card">
                <div class="mt-kpi-label">Reverse-AST Firewall</div>
                <div class="mt-kpi-value">0 Code Leaks</div>
                <div class="mt-kpi-sub">{leaks_blocked} LLM leak attempt(s) intercepted</div>
            </div>
            <div class="mt-kpi-card">
                <div class="mt-kpi-label">Curriculum Mastery</div>
                <div class="mt-kpi-value">{mastered_count} / {total_nodes} Nodes</div>
                <div class="mt-kpi-sub">Engine: {html.escape(engine_label)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------- PIPELINE 03: ADVANCED RAG WORKBENCH ----------------
if active_pipeline_mode == "RAG":
    rag_left, rag_right = st.columns([1.05, 0.95], gap="large")

    RAG_SAMPLE_QUERIES = [
        "How do I avoid SettingWithCopyWarning with df.loc?",
        "Explain NumPy broadcasting rules with keepdims",
        "How to prevent data leakage with sklearn Pipeline?",
        "Difference between model.eval() and torch.no_grad()",
        "When to use async def vs plain def in FastAPI?",
    ]
    available_libs = ["All"] + (
        health_info.get("rag_libraries")
        or ["pandas", "numpy", "scikit-learn", "fastapi", "pytorch", "python_stdlib"]
    )

    with rag_left:
        with st.container(border=True):
            st.markdown("#### Library documentation query")
            lib_choice = st.pills(
                "Filter by library",
                options=available_libs,
                default="All",
                key="rag_library_pills",
            )
            sample_pick = st.pills(
                "Quick example questions",
                options=RAG_SAMPLE_QUERIES,
                key="rag_sample_pills",
            )
            if sample_pick and st.session_state.get("_last_rag_sample") != sample_pick:
                st.session_state["_last_rag_sample"] = sample_pick
                st.session_state["rag_query_text"] = sample_pick

            rag_query_input = st.text_input(
                "Ask a domain-specific library or API question",
                placeholder="e.g., How do I merge two pandas DataFrames with different column names?",
                key="rag_query_text",
            )
            rag_code_ctx = st.text_area(
                "Optional code context (passed to LLM, bypasses AST gate)",
                height=130,
                placeholder="Paste your snippet here if you want context-aware API guidance...",
                key="rag_code_context",
            )
            opt_col1, opt_col2 = st.columns(2)
            with opt_col1:
                rag_top_k = st.slider("Top-k retrieved chunks", min_value=1, max_value=8, value=4, key="rag_top_k")
            with opt_col2:
                cloud_choice = st.selectbox(
                    "Cloud API provider",
                    options=["auto", "gemini", "openai", "anthropic"],
                    index=0,
                    key="rag_cloud_provider",
                )

            run_rag_clicked = st.button(
                "Run hybrid RAG retrieval",
                type="primary",
                width="stretch",
                icon=":material/search:",
            )

            if run_rag_clicked:
                if not (rag_query_input or "").strip():
                    st.error("Enter a documentation question before running RAG retrieval.", icon=":material/error:")
                else:
                    with st.spinner("Running ChromaRAGEngine (Dense + BM25 + RRF + MMR) -> LLMAdapter..."):
                        rag_resp = api_post(
                            "/api/rag/query",
                            {
                                "session_id": session_data["session_id"],
                                "query": rag_query_input.strip(),
                                "raw_code": rag_code_ctx or "",
                                "library_filter": None if lib_choice in (None, "All") else lib_choice,
                                "top_k": rag_top_k,
                                "cloud_provider": cloud_choice,
                                "allow_general_fallback": True,
                            },
                        )
                    if rag_resp:
                        st.session_state["last_rag_result"] = rag_resp
                        st.session_state["snapshot"] = rag_resp["snapshot"]
                        st.rerun()

        last_rag = st.session_state.get("last_rag_result")
        if last_rag:
            rr = last_rag["retrieval"]
            rg = last_rag["rag_response"]
            st.markdown("#### Retrieval telemetry")
            m1, m2, m3 = st.columns(3)
            m1.metric("Confidence", f"{rg['confidence_score']:.2f}")
            m2.metric("Latency", f"{rr['latency_ms']:.1f} ms")
            m3.metric("Gate status", rg["gate_status"])
            st.caption(f"Expanded query: `{rr['expanded_query']}`")

    with rag_right:
        tab_rag_ans, tab_rag_src, tab_rag_hist = st.tabs(
            ["Grounded answer", "Retrieved citations", "RAG history"]
        )
        last_rag = st.session_state.get("last_rag_result")

        with tab_rag_ans:
            if not last_rag:
                st.info(
                    "Ask a question about `pandas`, `numpy`, `scikit-learn`, `fastapi`, `pytorch`, or the Python standard library. "
                    "RAG mode bypasses the CS1 Reverse-AST firewall so runnable API code examples and citations are returned directly.",
                    title="Ready for domain-specific RAG",
                )
            else:
                rg = last_rag["rag_response"]
                with st.container(border=True):
                    if rg["abstained"]:
                        st.warning("Abstained due to low retrieval confidence.", title="Confidence gate triggered")
                    st.caption(f"Source: `{rg['llm_source']}` · Backend: `{rg['backend_used']}` · Firewall: `{rg['gate_status']}`")
                    st.markdown(rg["answer"])

        with tab_rag_src:
            if not last_rag or not last_rag["retrieval"]["chunks"]:
                st.info("No retrieved chunks to display yet.")
            else:
                for idx, chunk in enumerate(last_rag["retrieval"]["chunks"], start=1):
                    with st.container(border=True):
                        st.markdown(f"**[Source {idx}] `{chunk['library']}` · `{chunk['symbol']}`** — {chunk['title']}")
                        st.caption(
                            f"Dense: `{chunk['dense_score']:.3f}` · BM25: `{chunk['bm25_score']:.3f}` · "
                            f"RRF: `{chunk['rrf_score']:.4f}` · Confidence: `{chunk['combined_confidence']:.2f}`"
                        )
                        st.markdown(chunk["content"])
                        if chunk.get("code_example"):
                            st.code(chunk["code_example"], language="python")
                        if chunk.get("source_url"):
                            st.caption(f"Ref: {chunk['source_url']}")

        with tab_rag_hist:
            if not rag_logs:
                st.caption("No RAG queries recorded in this session yet.")
            else:
                for item in rag_logs[:10]:
                    with st.container(border=True):
                        st.markdown(f"**Q:** {item.get('query_text') or '(no query)'}")
                        st.caption(f"{item['gate_status']} · Engine: `{item['llm_source']}` · {item['timestamp']}")
                        try:
                            src_list = json.loads(item.get("retrieved_sources") or "[]")
                        except (TypeError, json.JSONDecodeError):
                            src_list = []
                        if src_list:
                            st.caption("Cited: " + ", ".join(f"`{s.get('symbol', '')}`" for s in src_list[:4]))

    st.stop()

# ---------------- SPLIT-PANE CS1 WORKBENCH ----------------
left_col, right_col = st.columns([1.08, 0.92], gap="large")

with left_col:
    st.markdown(
        f"""
        <div class="mt-mission">
            <div class="mt-mission-title">Current Mission · {active_node['node_id']}</div>
            <div class="mt-mission-heading">{active_node['concept_name']}</div>
            <div class="mt-mission-body">
                <strong>Objective:</strong> {active_node['learning_objective']}<br/>
                <strong>Prompt:</strong> {active_node['starter_prompt']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    preset_col1, preset_col2 = st.columns([0.72, 0.28])
    with preset_col1:
        selected_preset = st.selectbox(
            "Quick-Load Test Snippet",
            list(PRESET_SNIPPETS.keys()),
            label_visibility="collapsed",
        )
    with preset_col2:
        if st.button("Load Preset", use_container_width=True):
            preset_info = PRESET_SNIPPETS[selected_preset]
            if preset_info["code"]:
                st.session_state["editor_code"] = preset_info["code"]
                st.rerun()

    raw_code = st.text_area(
        "Python Code Workbench (Analyzed statically via ast.parse — never executed)",
        value=st.session_state.get("editor_code", active_node["starter_code"]),
        height=240,
        key="code_input_area",
    )
    st.session_state["editor_code"] = raw_code

    student_note = st.text_input(
        "Optional Reasoning Note (What do you expect this code to do?)",
        placeholder="e.g., I expected a and b to swap values, or backup to stay separate from original...",
    )

    btn_col1, btn_col2 = st.columns([0.65, 0.35])
    with btn_col1:
        analyze_clicked = st.button(
            "⚡ Run AST Diagnosis & Socratic Check",
            type="primary",
            use_container_width=True,
        )
    with btn_col2:
        if st.button("Reset to Starter Code", use_container_width=True):
            st.session_state["editor_code"] = active_node["starter_code"]
            st.rerun()

    if analyze_clicked:
        with st.spinner("Running ASTExtractor → TaxonomyMatcher → DAGRegressionEngine → ReverseASTGate..."):
            result = api_post(
                "/api/analyze",
                {
                    "session_id": session_data["session_id"],
                    "raw_code": raw_code,
                    "student_note": student_note,
                    "pipeline_mode": "CS1",
                },
            )
        if result:
            st.session_state["last_analysis"] = result
            st.session_state["snapshot"] = result["snapshot"]
            st.session_state["reveal_mental_model"] = False
            # If node changed via advancement or regression, update editor starter code on advancement
            trans_type = result["adaptive_transition"]["transition_type"]
            if trans_type == "ADVANCEMENT":
                st.session_state["editor_code"] = result["snapshot"]["active_node"]["starter_code"]
            st.rerun()

    # Live Structural Telemetry Strip
    last_analysis = st.session_state.get("last_analysis")
    if last_analysis:
        ext = last_analysis["extraction"]
        pm = last_analysis["primary_match"]
        tr = last_analysis["tutor_response"]
        trans = last_analysis["adaptive_transition"]

        st.markdown("#### Structural Pipeline Telemetry")
        t1, t2, t3 = st.columns(3)
        t1.metric("AST Syntax", "Valid" if ext["syntax_valid"] else "SyntaxError")
        t2.metric("Detected Pattern", pm["misconception_id"] if pm else "CLEAN_PASS")
        t3.metric("Firewall Verdict", tr["gate_status"])

        if trans["transition_type"] == "REGRESSION":
            st.warning(
                f"Adaptive DAG Regression triggered: stepped back from `{trans['previous_node_id']}` "
                f"to prerequisite `{trans['active_node_id']}` ({trans['active_node_name']}). Failure counter reset to 0."
            )
        elif trans["transition_type"] == "ADVANCEMENT":
            st.success(
                f"Mastery Unlocked: completed `{trans['previous_node_id']}` and advanced to "
                f"`{trans['active_node_id']}` ({trans['active_node_name']})."
            )

with right_col:
    tab_diag, tab_mm, tab_dag = st.tabs(
        ["🧭 Socratic Console", "🧠 Mental Model Lab", "🗺️ Curriculum DAG & Logs"]
    )

    with tab_diag:
        if not cs1_logs:
            st.info(
                "Submit your Python snippet in the Code Workbench on the left. "
                "MisTrack will diagnose structural misconceptions via `ast.parse()`, "
                "guide you with zero-code-leak Socratic questions, and adapt your curriculum path."
            )
        else:
            for idx, entry in enumerate(cs1_logs[:12]):
                is_clean = entry.get("detected_misconception_id") is None
                card_cls = "clean" if is_clean else "misconception"
                badge_cls = "mt-badge-emerald" if is_clean else "mt-badge-amber"
                badge_txt = html.escape(
                    "CLEAN AST PASS"
                    if is_clean
                    else f"{entry['detected_misconception_id']} · {entry.get('misconception_title') or 'Misconception'}"
                )
                turn_num = len(cs1_logs) - idx
                st.markdown(
                    f"""
                    <div class="mt-diag-card {card_cls}">
                        <div class="mt-diag-meta">
                            <span class="mt-badge {badge_cls}">{badge_txt}</span>
                            <span class="mt-badge mt-badge-indigo">Turn #{turn_num} · {html.escape(str(entry['gate_status']))}</span>
                        </div>
                        <div class="mt-diag-prose">{html.escape(str(entry['message_text']))}</div>
                        <div class="mt-diag-footer">
                            <span>Phase 1 Visual Trigger Queued: <code>{html.escape(str(entry['visual_trigger']))}</code></span>
                            <span>Engine: {html.escape(str(entry['llm_source']))}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with tab_mm:
        latest_misconception = next(
            (log for log in cs1_logs if log.get("detected_misconception_id")),
            None,
        )
        if not latest_misconception:
            st.info(
                "No misconception diagnosed yet in this session. Once `ASTExtractor` detects a "
                "structural misconception, you can contrast the faulty vs. correct mental model here."
            )
        else:
            st.markdown(
                f"""
                <div class="mt-mm-box faulty">
                    <div class="mt-mission-title" style="color:#F59E0B;">Diagnosed Misconception · {latest_misconception['detected_misconception_id']}</div>
                    <div class="mt-mission-heading">{latest_misconception.get('misconception_title', '')}</div>
                    <div class="mt-mission-body">{latest_misconception.get('misconception_description', '')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            reveal = st.toggle(
                "Reveal Correct Mental Model (after attempting Socratic reflection)",
                value=st.session_state.get("reveal_mental_model", False),
            )
            st.session_state["reveal_mental_model"] = reveal

            if reveal:
                st.markdown(
                    f"""
                    <div class="mt-mm-box correct">
                        <div class="mt-mission-title" style="color:#10B981;">Correct Python Mental Model</div>
                        <div class="mt-mission-body">{latest_misconception.get('correct_mental_model', '')}</div>
                        <div style="margin-top:10px; font-size:0.78rem; color:#94A3B8;">
                            <strong>Research Grounding:</strong> {latest_misconception.get('source_reference', 'CS1 Taxonomy')}<br/>
                            <strong>Phase 1 Notional Machine Hook:</strong> <code>{latest_misconception.get('visual_trigger', 'none')}</code> (interactive visual deferred to Phase 1)
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with tab_dag:
        st.markdown("#### Adaptive Prerequisite Curriculum Graph")
        for node in curriculum_progress:
            status = node["status"]
            badge_map = {
                "mastered": ("mt-badge-emerald", "MASTERED"),
                "active": ("mt-badge-cyan", "ACTIVE"),
                "regressed": ("mt-badge-amber", "REGRESSED"),
                "locked": ("mt-badge-indigo", "UPCOMING"),
            }
            b_cls, b_txt = badge_map.get(status, ("mt-badge-indigo", status.upper()))
            prereq_txt = f"Prereq: {node['prerequisite_node_id']}" if node["prerequisite_node_id"] else "Root Concept"
            st.markdown(
                f"""
                <div class="mt-dag-node {status}">
                    <div>
                        <div style="font-weight:700; font-size:0.9rem; color:#F8FAFC;">
                            {node['difficulty_order']:02d}. {node['concept_name']}
                        </div>
                        <div style="font-size:0.75rem; color:#94A3B8;">
                            {node['node_id']} · {prereq_txt} · Attempts: {node['attempts']} · Extinguished: {node['misconceptions_extinguished']}
                        </div>
                    </div>
                    <span class="mt-badge {b_cls}">{b_txt}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("#### Adaptive Telemetry Events")
        if not adaptive_events:
            st.caption("No regression, advancement, or code-leak-block events recorded yet.")
        else:
            for ev in adaptive_events[:10]:
                st.markdown(f"- **`{ev['event_type']}`** ({ev['timestamp']}): {ev['details']}")
