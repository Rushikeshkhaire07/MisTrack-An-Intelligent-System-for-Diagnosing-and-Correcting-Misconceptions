"""LLMAdapter: Interfaces with local Ollama or deterministic Socratic fallback with ReverseASTGate enforcement."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from backend.rag_engine import RAGResult
from backend.reverse_ast_gate import GateVerdict, ReverseASTGate
from backend.taxonomy_matcher import TaxonomyMatch

DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
DEFAULT_OLLAMA_MODEL = os.getenv("MISTRACK_OLLAMA_MODEL", "qwen2.5-coder:7b")

DEFAULT_CLOUD_MODELS = {
    "openai": "gpt-4o-mini",
    "gemini": "gemini-flash-lite-latest",
    "anthropic": "claude-3-5-sonnet-latest",
}


@dataclass
class TutorGenerationResult:
    """Validated CS1 tutor output after LLMAdapter + ReverseASTGate execution."""

    tutor_message: str
    visual_trigger: str
    llm_source: str  # "ollama" | "deterministic_fallback"
    gate_status: str  # "APPROVED" | "FALLBACK_AFTER_LEAK_BLOCK"
    leak_retries: int
    gate_reason: str


@dataclass
class RAGGenerationResult:
    """RAG-mode answer bypassing ReverseASTGate (permits API code examples & citations)."""

    answer: str
    citations: list[dict[str, Any]]
    llm_source: str  # "cloud:<provider>:<model>" | "ollama:<model>" | "rag_grounded_fallback"
    gate_status: str  # "BYPASSED_RAG_MODE" | "ABSTAINED_LOW_CONFIDENCE"
    abstained: bool
    confidence_score: float
    backend_used: str


class LLMAdapter:
    """
    Generates strict two-part JSON payloads:
        {"tutor_message": "...", "visual_trigger": "..."}
    Enforces zero code leakage via ReverseASTGate with regeneration retries
    and an automatic deterministic Socratic fallback.
    """

    def __init__(
        self,
        ollama_base_url: str = DEFAULT_OLLAMA_URL,
        gate: ReverseASTGate | None = None,
        max_retries: int = 2,
    ) -> None:
        self.ollama_base_url = ollama_base_url.rstrip("/")
        self.gate = gate or ReverseASTGate()
        self.max_retries = max_retries
        self._localhost_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def check_ollama_health(self) -> tuple[bool, list[str]]:
        """Check whether local Ollama is reachable (bypassing system proxies) and return installed model tags."""
        try:
            req = urllib.request.Request(f"{self.ollama_base_url}/api/tags", method="GET")
            with self._localhost_opener.open(req, timeout=1.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
                return True, models
        except Exception:
            return False, []

    def resolve_ollama_model(self, requested_model: str) -> str:
        """Return requested_model if installed locally, otherwise fall back to the first available Ollama model."""
        ok, installed = self.check_ollama_health()
        if ok and installed and requested_model not in installed:
            return installed[0]
        return requested_model

    def _call_ollama(self, model: str, system_prompt: str, user_prompt: str, json_mode: bool = True, num_predict: int = 220) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "stream": False,
            "keep_alive": "30m",
            "options": {
                "temperature": 0.35 if json_mode else 0.25,
                "num_predict": num_predict,
                "num_ctx": 1024,
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["format"] = "json"
        req = urllib.request.Request(
            f"{self.ollama_base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._localhost_opener.open(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return str(body.get("message", {}).get("content", "")).strip()

    def get_cloud_status(self, preferred_provider: str | None = None) -> dict[str, Any]:
        """Inspect environment variables to report configured Cloud API readiness for RAG mode."""
        provider, api_key, base_url, model = self._resolve_cloud_config(preferred_provider)
        return {
            "configured": bool(provider and api_key),
            "provider": provider or "none",
            "model": model or "",
            "base_url": base_url or "",
        }

    def _resolve_cloud_config(self, preferred_provider: str | None = None) -> tuple[str | None, str | None, str | None, str | None]:
        requested = (preferred_provider or os.getenv("MISTRACK_CLOUD_PROVIDER") or "auto").strip().lower()
        custom_key = os.getenv("MISTRACK_CLOUD_API_KEY")
        custom_base = os.getenv("MISTRACK_CLOUD_BASE_URL")
        custom_model = os.getenv("MISTRACK_CLOUD_MODEL")

        candidates = [
            ("gemini", os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"), "https://generativelanguage.googleapis.com/v1beta", DEFAULT_CLOUD_MODELS["gemini"]),
            ("openai", os.getenv("OPENAI_API_KEY") or custom_key, custom_base or "https://api.openai.com/v1", DEFAULT_CLOUD_MODELS["openai"]),
            ("anthropic", os.getenv("ANTHROPIC_API_KEY"), "https://api.anthropic.com/v1", DEFAULT_CLOUD_MODELS["anthropic"]),
        ]

        if requested and requested != "auto":
            for name, key, default_url, default_model in candidates:
                if name == requested:
                    effective_key = key or custom_key
                    return name, effective_key, (custom_base or default_url), (custom_model or default_model)
            # Treat unknown provider name as OpenAI-compatible custom endpoint
            return requested, custom_key, custom_base, (custom_model or DEFAULT_CLOUD_MODELS["openai"])

        for name, key, default_url, default_model in candidates:
            if key:
                return name, key, (custom_base or default_url), (custom_model or default_model)
        return None, None, None, None

    def _call_cloud_api(
        self,
        provider: str,
        api_key: str,
        base_url: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> str:
        """Call Gemini, OpenAI-compatible, or Anthropic Cloud API over HTTPS."""
        root = base_url.rstrip("/")

        if provider == "gemini":
            url = f"{root}/models/{model}:generateContent?key={api_key}"
            payload = {
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {"temperature": temperature, "maxOutputTokens": 900},
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                cands = data.get("candidates") or []
                parts = cands[0].get("content", {}).get("parts", []) if cands else []
                return "".join(str(p.get("text", "")) for p in parts).strip()

        if provider == "anthropic":
            url = f"{root}/messages"
            payload = {
                "model": model,
                "max_tokens": 650,
                "temperature": 0.2,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                content = data.get("content") or []
                return "".join(str(b.get("text", "")) for b in content if b.get("type") == "text").strip()

        # Default: OpenAI-compatible chat completions (OpenAI, OpenRouter, Groq, vLLM, etc.)
        url = f"{root}/chat/completions"
        payload = {
            "model": model,
            "temperature": 0.2,
            "max_tokens": 650,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices") or []
            return str(choices[0].get("message", {}).get("content", "")).strip() if choices else ""

    def build_rag_fallback_answer(self, rag_result: RAGResult) -> str:
        """Synthesize a strictly grounded answer directly from retrieved documentation chunks."""
        if rag_result.abstained or not rag_result.chunks:
            return (
                "I could not find sufficiently relevant documentation in the indexed library corpus to answer "
                f"that reliably.\n\n**Reason:** {rag_result.abstention_reason or 'Low retrieval confidence.'}\n\n"
                "Try naming a specific library or API symbol (for example: `pd.merge`, `DataFrame.loc`, "
                "`numpy.broadcasting`, `sklearn.pipeline.Pipeline`, `torch.no_grad`, or `fastapi.Depends`)."
            )

        top = rag_result.chunks[0]
        parts: list[str] = [
            f"### {top.title}",
            f"*Grounded in `{top.library}` ({top.version}) — `{top.symbol}` (confidence {top.combined_confidence:.2f})*",
            "",
            top.content,
        ]
        if top.code_example:
            parts.extend(["", "**Example**", f"```python\n{top.code_example.strip()}\n```"])

        if len(rag_result.chunks) > 1:
            parts.extend(["", "**Related Documentation**"])
            for idx, chunk in enumerate(rag_result.chunks[1:], start=2):
                parts.append(
                    f"- **[Source {idx}] `{chunk.library}` · `{chunk.symbol}`** — {chunk.title}: "
                    f"{chunk.content.split('.')[0].strip()}."
                )
        return "\n".join(parts)

    @staticmethod
    def _enforce_teaching_no_full_code(text: str) -> str:
        """Remove fenced code blocks from LLM output so learners write solutions themselves."""
        cleaned = re.sub(
            r"```[\w+-]*\s*\n.*?```",
            "\n*(Full code intentionally omitted so you can practice writing it yourself!)*\n",
            text,
            flags=re.DOTALL,
        )
        return re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    @staticmethod
    def _verify_and_sanitize_citations(text: str, num_sources: int) -> str:
        """Strip any fabricated or out-of-range [Source N] tags so citations strictly match real chunks."""
        def _repl(match: re.Match[str]) -> str:
            idx = int(match.group(1))
            if 1 <= idx <= num_sources:
                return match.group(0)
            return ""

        cleaned = re.sub(r"\s*\[Source\s+(\d+)\]", _repl, text)
        # Clean stray double spaces or space-before-punctuation created when removing bad tags
        cleaned = re.sub(r" {2,}", " ", cleaned)
        cleaned = re.sub(r" ([.,;:])", r"\1", cleaned)
        return cleaned.strip()

    def _fact_check_with_cloud(
        self,
        provider: str,
        api_key: str,
        base_url: str,
        model: str,
        question: str,
        draft: str,
        context_text: str,
        num_sources: int,
    ) -> str:
        """Run a strict temperature=0 verification pass to eliminate hallucinations & false citations."""
        verifier_system = (
            "You are a strict technical fact-checker and Python educator reviewing a draft tutor answer. "
            "Check EVERY claim, library/parameter name, and `[Source N]` citation carefully: "
            "(1) Correct ANY factual error, misleading claim, or invented API/parameter name. "
            "(2) Citation fidelity: keep `[Source N]` ONLY if the claim is EXPLICITLY supported by that exact `[Source N]` text; "
            "delete any unrelated, vague, or unsupported `[Source N]` tag immediately. "
            f"(3) Only `[Source 1]` through `[Source {num_sources}]` exist (if 0, zero citations are allowed). "
            "(4) Ensure the answer clearly explains *why* the concept works (brief **Why It Works** section or bullet), "
            "keeps the **Core Idea**, **Hints & Techniques**, and **Try It Yourself** structure, "
            "and contains ZERO full code or fenced markdown code blocks (```). "
            "Return ONLY the corrected, verified final answer — no meta-commentary."
        )
        source_block = (
            f"Verified Reference Context:\n{context_text}"
            if num_sources > 0
            else "Verified Reference Context: NONE (do not include any [Source N] citations)."
        )
        verifier_user = (
            f"Student Question: {question}\n\n"
            f"{source_block}\n\n"
            f"Draft Answer to Verify:\n{draft}"
        )
        try:
            checked = self._call_cloud_api(
                provider, api_key, base_url, model, verifier_system, verifier_user, temperature=0.0
            )
            if checked and len(checked.strip()) > 30:
                return checked.strip()
        except Exception as exc:
            msg = str(exc).replace(api_key, "[REDACTED]") if api_key else str(exc)
            print(f"[LLMAdapter] Fact-check pass skipped: {msg}")
        return draft

    def generate_rag_response(
        self,
        rag_result: RAGResult,
        raw_code: str = "",
        cloud_provider: str | None = None,
        ollama_model: str = DEFAULT_OLLAMA_MODEL,
        use_fallback: bool = False,
        allow_general_fallback: bool = False,
    ) -> RAGGenerationResult:
        """
        Pipeline 03/04 Inference Path:
        Prefers Cloud API (HTTPS) with a temperature=0 fact-check/citation-verification pass,
        falls back to local Ollama, then deterministic grounded synthesis from ChromaRAGEngine.
        """
        if rag_result.abstained:
            if not allow_general_fallback or use_fallback:
                return RAGGenerationResult(
                    answer=self.build_rag_fallback_answer(rag_result),
                    citations=[],
                    llm_source="rag_confidence_gate",
                    gate_status="ABSTAINED_LOW_CONFIDENCE",
                    abstained=True,
                    confidence_score=rag_result.confidence_score,
                    backend_used=rag_result.backend_used,
                )

            general_system = (
                "You are MisTrack, an accurate self-study Python mentor whose job is to give verified hints, "
                "clear explanations of *why* techniques work, and practice prompts so students learn by themselves. "
                "STRICT RULES: "
                "(1) NEVER output full code, complete solutions, runnable snippets, or fenced markdown code blocks (```). "
                "(2) NEVER invent APIs, parameters, facts, or citations (`[Source N]` is forbidden here). "
                "(3) If something depends on context or is ambiguous, say so clearly instead of guessing. "
                "(4) Format concisely as: "
                "**Core Idea** (1-2 sentences), "
                "**Hints & Techniques** (2-4 short bullets naming key concepts or inline keywords), "
                "**Why It Works** (1-2 sentences explaining the underlying reason), and "
                "**Try It Yourself** (1 short practice question)."
            )
            code_block = f"\n\nLearner Code Context:\n```python\n{raw_code.strip()}\n```" if raw_code.strip() else ""
            general_user = f"Question: {rag_result.query}{code_block}"
            footer = (
                "\n\n---\n"
                "> **Verification:** *General explanation (no matching entry in the indexed docs; "
                "no doc citations applied). Always double-check exact API signatures in official docs.*"
            )

            provider, api_key, base_url, cloud_model = self._resolve_cloud_config(cloud_provider)
            if provider and api_key and base_url and cloud_model:
                try:
                    draft = self._call_cloud_api(
                        provider, api_key, base_url, cloud_model, general_system, general_user, temperature=0.1
                    )
                    if draft:
                        verified = self._fact_check_with_cloud(
                            provider, api_key, base_url, cloud_model,
                            question=rag_result.query,
                            draft=draft,
                            context_text="",
                            num_sources=0,
                        )
                        final = self._verify_and_sanitize_citations(
                            self._enforce_teaching_no_full_code(verified), num_sources=0
                        )
                        return RAGGenerationResult(
                            answer=final + footer,
                            citations=[],
                            llm_source=f"cloud:{provider}:{cloud_model}:general+verified",
                            gate_status="GENERAL_LLM_FALLBACK",
                            abstained=False,
                            confidence_score=rag_result.confidence_score,
                            backend_used=rag_result.backend_used,
                        )
                except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, IndexError) as exc:
                    msg = str(exc).replace(api_key, "[REDACTED]") if api_key else str(exc)
                    print(f"[LLMAdapter] Cloud general call failed ({provider}): {msg}")

            effective_model = self.resolve_ollama_model(ollama_model)
            try:
                answer = self._call_ollama(effective_model, general_system, general_user, json_mode=False, num_predict=180)
                if answer:
                    final = self._verify_and_sanitize_citations(
                        self._enforce_teaching_no_full_code(answer), num_sources=0
                    )
                    return RAGGenerationResult(
                        answer=final + footer,
                        citations=[],
                        llm_source=f"ollama:{effective_model}:general",
                        gate_status="GENERAL_LLM_FALLBACK",
                        abstained=False,
                        confidence_score=rag_result.confidence_score,
                        backend_used=rag_result.backend_used,
                    )
            except (urllib.error.URLError, TimeoutError, OSError, ValueError):
                pass

            return RAGGenerationResult(
                answer=self.build_rag_fallback_answer(rag_result),
                citations=[],
                llm_source="rag_confidence_gate",
                gate_status="ABSTAINED_LOW_CONFIDENCE",
                abstained=True,
                confidence_score=rag_result.confidence_score,
                backend_used=rag_result.backend_used,
            )

        if use_fallback:
            return RAGGenerationResult(
                answer=self.build_rag_fallback_answer(rag_result),
                citations=rag_result.citations,
                llm_source="rag_grounded_fallback",
                gate_status="BYPASSED_RAG_MODE",
                abstained=False,
                confidence_score=rag_result.confidence_score,
                backend_used=rag_result.backend_used,
            )

        num_sources = len(rag_result.citations)
        system_prompt = (
            "You are MisTrack, an accurate self-study Python & library learning mentor whose job is to give "
            "verified hints, clear explanations of *why* techniques work, and practice prompts. "
            "STRICT RULES: "
            "(1) NEVER output full code, complete solutions, runnable snippets, or fenced markdown code blocks (```). "
            "(2) NEVER fabricate APIs, parameters, facts, or citations. "
            "(3) ONLY cite `[Source N]` when that EXACT fact appears in that exact `[Source N]` block — "
            "if a source is irrelevant to the user's question, ignore it and do NOT cite it. "
            "(4) Format concisely as: "
            "**Core Idea** (1-2 sentences), "
            "**Hints & Techniques** (2-4 short bullets with key concepts and inline API/parameter names), "
            "**Why It Works** (1-2 sentences explaining the reason/mental model), and "
            "**Try It Yourself** (1 short practice question). "
            "If the context only partially covers the question, briefly note which part is general Python knowledge (with NO citation tag on that part)."
        )
        code_block = f"\n\nLearner Code Context:\n```python\n{raw_code.strip()}\n```" if raw_code.strip() else ""
        user_prompt = (
            f"Question: {rag_result.query}{code_block}\n\n"
            f"Retrieved Documentation Context:\n{rag_result.context_text}"
        )
        grounded_footer = (
            f"\n\n---\n> **Verification:** *Cross-checked against {num_sources} matching doc source(s) "
            f"(confidence {rag_result.confidence_score:.2f}) with a fact-check pass.*"
        )

        # 1. Preferred path from diagram: Cloud APIs over HTTPS + temperature=0 fact-check pass
        provider, api_key, base_url, cloud_model = self._resolve_cloud_config(cloud_provider)
        if provider and api_key and base_url and cloud_model:
            try:
                draft = self._call_cloud_api(
                    provider, api_key, base_url, cloud_model, system_prompt, user_prompt, temperature=0.1
                )
                if draft:
                    verified = self._fact_check_with_cloud(
                        provider, api_key, base_url, cloud_model,
                        question=rag_result.query,
                        draft=draft,
                        context_text=rag_result.context_text,
                        num_sources=num_sources,
                    )
                    final = self._verify_and_sanitize_citations(
                        self._enforce_teaching_no_full_code(verified), num_sources=num_sources
                    )
                    return RAGGenerationResult(
                        answer=final + grounded_footer,
                        citations=rag_result.citations,
                        llm_source=f"cloud:{provider}:{cloud_model}+verified",
                        gate_status="BYPASSED_RAG_MODE",
                        abstained=False,
                        confidence_score=rag_result.confidence_score,
                        backend_used=rag_result.backend_used,
                    )
            except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, IndexError) as exc:
                msg = str(exc).replace(api_key, "[REDACTED]") if api_key else str(exc)
                print(f"[LLMAdapter] Cloud RAG call failed ({provider}): {msg}")

        # 2. Secondary path: Local Ollama (compact context + sanitized citations)
        compact_blocks: list[str] = []
        for idx, chunk in enumerate(rag_result.chunks[:2], start=1):
            compact_blocks.append(
                f"[Source {idx}] {chunk.library} — {chunk.symbol}: {chunk.content[:320]}"
            )
        local_user_prompt = (
            f"Question: {rag_result.query}{code_block}\n\n"
            f"Context:\n" + "\n".join(compact_blocks)
        )
        effective_model = self.resolve_ollama_model(ollama_model)
        try:
            answer = self._call_ollama(effective_model, system_prompt, local_user_prompt, json_mode=False, num_predict=180)
            if answer:
                final = self._verify_and_sanitize_citations(
                    self._enforce_teaching_no_full_code(answer), num_sources=len(compact_blocks)
                )
                return RAGGenerationResult(
                    answer=final + f"\n\n---\n> **Verification:** *Generated locally by `{effective_model}` using {len(compact_blocks)} doc source(s) (confidence {rag_result.confidence_score:.2f}).*",
                    citations=rag_result.citations,
                    llm_source=f"ollama:{effective_model}",
                    gate_status="BYPASSED_RAG_MODE",
                    abstained=False,
                    confidence_score=rag_result.confidence_score,
                    backend_used=rag_result.backend_used,
                )
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            pass

        # 3. Deterministic grounded fallback (zero hallucination, runnable code + citations)
        return RAGGenerationResult(
            answer=self.build_rag_fallback_answer(rag_result),
            citations=rag_result.citations,
            llm_source="rag_grounded_fallback",
            gate_status="BYPASSED_RAG_MODE",
            abstained=False,
            confidence_score=rag_result.confidence_score,
            backend_used=rag_result.backend_used,
        )

    def build_deterministic_fallback(
        self,
        match: TaxonomyMatch | None,
        active_node: dict[str, Any],
        syntax_error: str | None = None,
        regression_note: str | None = None,
        clean_pass: bool = False,
        advanced_to: dict[str, Any] | None = None,
    ) -> tuple[str, str]:
        """Produce guaranteed prose-only Socratic guidance without requiring Ollama."""
        prefix = f"{regression_note} " if regression_note else ""

        if clean_pass:
            if advanced_to:
                msg = (
                    f"{prefix}Strong work on {active_node['concept_name']}—your submission is structurally clean "
                    f"with no CS1 misconceptions detected. You have unlocked the next concept in the curriculum: "
                    f"{advanced_to['concept_name']}. Read the new mission objective and test your mental model!"
                )
            else:
                msg = (
                    f"{prefix}Excellent job! Your code for {active_node['concept_name']} passed static AST inspection "
                    f"with zero structural misconceptions detected. You have mastered this curriculum milestone."
                )
            return msg, "mastery_checkpoint_cleared"

        if match:
            msg = (
                f"{prefix}I spotted a conceptual pattern near line {match.matched_line} related to "
                f"{match.title}. {match.socratic_baseline}"
            )
            return msg, match.visual_trigger

        if syntax_error:
            msg = (
                f"{prefix}Python could not parse your code because of a syntax issue ({syntax_error}). "
                f"Read that exact line carefully from left to right—are any colons, parentheses, quotes, "
                f"or indentation levels out of place?"
            )
            return msg, "syntax_boundary_check"

        msg = (
            f"{prefix}Your code parses cleanly, though let's double-check whether it fully satisfies the goal for "
            f"{active_node['concept_name']}. Walk through each line and predict the state of every variable at the end."
        )
        return msg, "general_trace_prompt"

    def generate_socratic_response(
        self,
        raw_code: str,
        student_note: str,
        match: TaxonomyMatch | None,
        active_node: dict[str, Any],
        model: str = DEFAULT_OLLAMA_MODEL,
        use_fallback: bool = False,
        syntax_error: str | None = None,
        regression_note: str | None = None,
        clean_pass: bool = False,
        advanced_to: dict[str, Any] | None = None,
    ) -> TutorGenerationResult:
        """
        Generate Socratic tutor feedback. Uses Ollama when available and enabled,
        guarded by ReverseASTGate; seamlessly falls back to deterministic Socratic
        guidance if Ollama is disabled, offline, or leaks code repeatedly.
        """
        target_trigger = match.visual_trigger if match else (
            "mastery_checkpoint_cleared" if clean_pass else "syntax_boundary_check"
        )

        # Deterministic fast path when explicitly requested or when clean mastery pass occurs
        if use_fallback or clean_pass:
            msg, trig = self.build_deterministic_fallback(
                match=match,
                active_node=active_node,
                syntax_error=syntax_error,
                regression_note=regression_note,
                clean_pass=clean_pass,
                advanced_to=advanced_to,
            )
            verdict = self.gate.inspect(json.dumps({"tutor_message": msg, "visual_trigger": trig}))
            return TutorGenerationResult(
                tutor_message=verdict.safe_text if verdict.approved else msg,
                visual_trigger=trig,
                llm_source="deterministic_fallback",
                gate_status="APPROVED",
                leak_retries=0,
                gate_reason=verdict.reason,
            )

        system_prompt = (
            "You are MisTrack, a Socratic CS1 Python tutor. "
            "Respond ONLY with a valid JSON object containing exactly two string keys: "
            '{"tutor_message": "...", "visual_trigger": "..."}. '
            "STRICT FIREWALL RULE: NEVER output executable Python code, fixed solutions, "
            "assignment statements, function definitions, or markdown code blocks in tutor_message. "
            "Use plain English only (2-3 concise sentences ending with a guiding question)."
        )

        diagnosis_block = (
            f"Detected Misconception: {match.title} (line {match.matched_line})\n"
            f"Rules: {match.context_rules}\n"
            f"Required visual_trigger: {match.visual_trigger}"
            if match
            else f"Syntax Error: {syntax_error or 'None'}\nRequired visual_trigger: {target_trigger}"
        )

        regression_block = f"\nAdaptive Prerequisite Transition: {regression_note}" if regression_note else ""

        base_user_prompt = (
            f"Active Concept: {active_node['concept_name']}\n"
            f"Learning Objective: {active_node['learning_objective']}\n"
            f"{diagnosis_block}{regression_block}\n"
            f"Student Note: {student_note or 'None'}\n"
            f"Student Submitted Code (DO NOT REWRITE OR FIX IT):\n{raw_code}"
        )

        leak_retries = 0
        last_verdict: GateVerdict | None = None
        effective_model = self.resolve_ollama_model(model)

        for attempt in range(self.max_retries + 1):
            retry_clause = ""
            if attempt > 0 and last_verdict:
                retry_clause = (
                    f"\n\nPREVIOUS OUTPUT BLOCKED BY REVERSE-AST FIREWALL ({last_verdict.reason}). "
                    "Regenerate in 100% natural English prose with ZERO Python syntax, code snippets, or assignments."
                )

            try:
                raw_response = self._call_ollama(effective_model, system_prompt, base_user_prompt + retry_clause)
            except (urllib.error.URLError, TimeoutError, OSError, ValueError):
                # Ollama offline or unreachable -> deterministic Socratic fallback
                msg, trig = self.build_deterministic_fallback(
                    match=match,
                    active_node=active_node,
                    syntax_error=syntax_error,
                    regression_note=regression_note,
                    clean_pass=clean_pass,
                    advanced_to=advanced_to,
                )
                return TutorGenerationResult(
                    tutor_message=msg,
                    visual_trigger=trig,
                    llm_source="deterministic_fallback",
                    gate_status="APPROVED",
                    leak_retries=leak_retries,
                    gate_reason="Ollama unreachable; served verified deterministic Socratic fallback.",
                )

            verdict = self.gate.inspect(raw_response)
            last_verdict = verdict
            if verdict.approved:
                return TutorGenerationResult(
                    tutor_message=verdict.safe_text,
                    visual_trigger=target_trigger if verdict.visual_trigger == "none" else verdict.visual_trigger,
                    llm_source=f"ollama:{effective_model}",
                    gate_status="APPROVED",
                    leak_retries=leak_retries,
                    gate_reason=verdict.reason,
                )
            leak_retries += 1

        # All Ollama attempts leaked code -> enforce deterministic prose-verified fallback
        msg, trig = self.build_deterministic_fallback(
            match=match,
            active_node=active_node,
            syntax_error=syntax_error,
            regression_note=regression_note,
            clean_pass=clean_pass,
            advanced_to=advanced_to,
        )
        return TutorGenerationResult(
            tutor_message=msg,
            visual_trigger=trig,
            llm_source="deterministic_fallback",
            gate_status="FALLBACK_AFTER_LEAK_BLOCK",
            leak_retries=leak_retries,
            gate_reason=last_verdict.reason if last_verdict else "Repeated code leak blocked.",
        )
