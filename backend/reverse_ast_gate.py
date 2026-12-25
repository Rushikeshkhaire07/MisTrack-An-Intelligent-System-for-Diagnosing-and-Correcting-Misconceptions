"""ReverseASTGate (CS1): Algorithm II — Payload Separation & Mathematical Reverse-AST Firewall."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from typing import Any


@dataclass
class GateVerdict:
    """Result of validating an LLM JSON payload through ReverseASTGate."""

    approved: bool
    safe_text: str
    visual_trigger: str
    reason: str
    leaked_fragment: str | None = None


class ReverseASTGate:
    """
    Algorithm II:
    1. Separates `tutor_message` from `visual_trigger` in the JSON payload.
    2. Passes ONLY `tutor_message` through `ast.parse()` (plus line/fence inspection).
    3. Branch A: If executable Python parses cleanly, blocks output and requests regeneration.
    4. Branch B: If SyntaxError confirms natural English prose, approves and forwards payload.
    """

    CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
    INLINE_CODE_RE = re.compile(r"`([^`]+)`")
    EXECUTABLE_LINE_RE = re.compile(
        r"^\s*(def |class |for |while |if |elif |else:|return |import |from |try:|except\b|[a-zA-Z_]\w*\s*=\s*.+)"
    )

    def parse_payload(self, raw_llm_response: str) -> tuple[str, str]:
        """Extract tutor_message and visual_trigger from raw JSON response."""
        cleaned = raw_llm_response.strip()
        # Strip outer markdown json fences if the LLM wrapped the JSON object
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r"\s*```$", "", cleaned)

        data: dict[str, Any] = json.loads(cleaned)
        tutor_message = str(data.get("tutor_message", "")).strip()
        visual_trigger = str(data.get("visual_trigger", "none")).strip() or "none"
        return tutor_message, visual_trigger

    def _is_executable_python(self, snippet: str) -> bool:
        """Return True if snippet parses as non-trivial executable Python via ast.parse()."""
        candidate = snippet.strip()
        if not candidate:
            return False
        try:
            tree = ast.parse(candidate)
        except SyntaxError:
            return False

        if not tree.body:
            return False

        # A single bare identifier or constant (like "None" or "x") is not a full code leak;
        # anything with statements, assignments, calls, control flow, or operators IS a code leak.
        for node in tree.body:
            if isinstance(
                node,
                (
                    ast.Assign,
                    ast.AugAssign,
                    ast.AnnAssign,
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.ClassDef,
                    ast.For,
                    ast.While,
                    ast.If,
                    ast.Return,
                    ast.Import,
                    ast.ImportFrom,
                    ast.With,
                    ast.Try,
                    ast.Delete,
                ),
            ):
                return True
            if isinstance(node, ast.Expr):
                if isinstance(node.value, (ast.Call, ast.BinOp, ast.BoolOp, ast.Compare, ast.Subscript, ast.ListComp, ast.Lambda)):
                    return True
        return False

    def inspect(self, raw_llm_response: str) -> GateVerdict:
        """Run Algorithm II on a raw LLM JSON string."""
        try:
            tutor_message, visual_trigger = self.parse_payload(raw_llm_response)
        except Exception as exc:
            return GateVerdict(
                approved=False,
                safe_text="",
                visual_trigger="none",
                reason=f"Invalid JSON payload structure: {exc}",
            )

        if not tutor_message:
            return GateVerdict(
                approved=False,
                safe_text="",
                visual_trigger=visual_trigger,
                reason="Empty tutor_message in LLM payload.",
            )

        # Check 1: Direct Reverse-AST check on the entire tutor_message
        if self._is_executable_python(tutor_message):
            return GateVerdict(
                approved=False,
                safe_text="",
                visual_trigger=visual_trigger,
                reason="Reverse-AST firewall blocked executable Python in tutor_message.",
                leaked_fragment=tutor_message[:120],
            )

        # Check 2: Fenced code blocks embedded inside prose
        for match in self.CODE_FENCE_RE.finditer(tutor_message):
            block = match.group(1).strip()
            if block and (self._is_executable_python(block) or "\n" in block):
                return GateVerdict(
                    approved=False,
                    safe_text="",
                    visual_trigger=visual_trigger,
                    reason="Reverse-AST firewall blocked fenced Python code block.",
                    leaked_fragment=block[:120],
                )

        # Check 3: Line-by-line executable statement leak inside multi-line prose
        for line in tutor_message.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if self.EXECUTABLE_LINE_RE.match(stripped) and self._is_executable_python(stripped):
                return GateVerdict(
                    approved=False,
                    safe_text="",
                    visual_trigger=visual_trigger,
                    reason="Reverse-AST firewall blocked executable Python line inside prose.",
                    leaked_fragment=stripped[:120],
                )

        # Check 4: Inline backtick multi-token executable statements (e.g. `a, b = b, a` or `x = int(x)`)
        for match in self.INLINE_CODE_RE.finditer(tutor_message):
            inline = match.group(1).strip()
            if ("=" in inline and "==" not in inline and "!=" not in inline and "<=" not in inline and ">=" not in inline) or (
                "(" in inline and ")" in inline and len(inline) > 12
            ):
                if self._is_executable_python(inline):
                    return GateVerdict(
                        approved=False,
                        safe_text="",
                        visual_trigger=visual_trigger,
                        reason="Reverse-AST firewall blocked inline executable code solution.",
                        leaked_fragment=inline[:120],
                    )

        # Branch B: Verified prose — approve and forward
        return GateVerdict(
            approved=True,
            safe_text=tutor_message,
            visual_trigger=visual_trigger,
            reason="Verified natural-language Socratic prose (0 code leaks).",
        )
