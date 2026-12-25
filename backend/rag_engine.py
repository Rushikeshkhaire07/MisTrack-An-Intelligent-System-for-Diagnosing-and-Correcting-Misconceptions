"""ChromaRAGEngine: Advanced Domain-Specific RAG Pipeline (Hybrid Vector + BM25 + RRF + MMR + Confidence Gate)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from backend.database import db_session

try:
    import chromadb  # type: ignore
except ImportError:  # pragma: no cover - optional runtime backend
    chromadb = None

DEFAULT_CHROMA_DIR = Path(__file__).resolve().parent.parent / "data" / "chroma_db"
COLLECTION_NAME = "mistrack_library_docs"

TOKEN_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_.]*|[0-9]+")
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "in", "on", "at", "to", "for",
    "of", "and", "or", "with", "how", "do", "i", "my", "me", "we", "you", "it",
    "this", "that", "what", "when", "where", "why", "can", "should", "use", "using",
    "from", "by", "as", "be", "into", "get", "vs", "between", "difference", "python",
    "write", "program", "give", "full", "code", "explain", "tell", "about", "help",
    "please", "make", "create", "need", "want", "show", "example", "examples",
    "simple", "basic", "learn", "study", "best", "way", "good",
}

GENERIC_SINGLE_TOKENS = {
    "data", "value", "values", "type", "types", "error", "errors", "file", "files",
    "name", "names", "time", "work", "used", "like", "list", "item", "items",
    "text", "word", "words", "number", "numbers", "result", "results", "output",
    "input", "method", "function", "class", "object", "variable", "model",
}

QUERY_EXPANSIONS: dict[str, str] = {
    "join": "merge concat sql left right outer inner keys",
    "leak": "data leakage pipeline fit_transform scaler cross validation",
    "leakage": "data leakage pipeline fit_transform scaler cross validation",
    "cv": "cross_val_score cross validation gridsearchcv pipeline",
    "oom": "memory vram detach zero_grad no_grad leak",
    "vram": "cuda gpu memory detach item no_grad device",
    "nan": "missing isna fillna dropna null",
    "broadcast": "broadcasting shape dimension keepdims newaxis",
    "copy": "view copy shares_memory settingwithcopywarning slice",
    "slice": "loc iloc view copy indexing",
    "async": "asyncio gather taskgroup threadpool blocking def",
    "matmul": "matrix multiplication einsum dot @",
    "warning": "settingwithcopywarning copy on write loc",
    "cuda": "device mismatch cpu gpu to(device)",
    "grad": "zero_grad no_grad inference_mode autograd detach",
    "count": "counter defaultdict frequency grouping",
    "path": "pathlib mkdir windows os.path",
}


def get_chroma_dir() -> Path:
    env_dir = os.getenv("MISTRACK_CHROMA_DIR")
    path = Path(env_dir) if env_dir else DEFAULT_CHROMA_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def _tokenize(text: str) -> list[str]:
    """Tokenize text while preserving dotted API symbols and their atomic parts."""
    tokens: list[str] = []
    for raw in TOKEN_RE.findall(text.lower()):
        if raw in STOPWORDS:
            continue
        tokens.append(raw)
        if "." in raw:
            parts = [p for p in raw.split(".") if p and p not in STOPWORDS]
            tokens.extend(parts)
        if "_" in raw:
            parts = [p for p in raw.split("_") if p and len(p) > 1 and p not in STOPWORDS]
            tokens.extend(parts)
    return tokens


def _char_ngrams(text: str, n: int = 3) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text.lower()).strip()
    if len(cleaned) < n:
        return [cleaned] if cleaned else []
    return [cleaned[i : i + n] for i in range(len(cleaned) - n + 1)]


def _hash_embed(text: str, dim: int = 256) -> list[float]:
    """Deterministic L2-normalized signed feature-hashing vector (word + char n-grams)."""
    vec = [0.0] * dim
    tokens = _tokenize(text)
    grams = _char_ngrams(text, 3)

    for tok in tokens:
        h = int(hashlib.blake2b(f"w:{tok}".encode("utf-8"), digest_size=8).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if ((h >> 8) & 1) else -1.0
        vec[idx] += sign * 2.0

    for g in grams:
        h = int(hashlib.blake2b(f"c:{g}".encode("utf-8"), digest_size=8).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if ((h >> 8) & 1) else -1.0
        vec[idx] += sign * 0.35

    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0.0:
        vec = [v / norm for v in vec]
    return vec


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


@dataclass
class RetrievedChunk:
    """Single document chunk returned by hybrid retrieval + RRF + MMR."""

    doc_id: str
    library: str
    version: str
    symbol: str
    section: str
    title: str
    content: str
    code_example: str
    source_url: str
    dense_score: float
    bm25_score: float
    rrf_score: float
    combined_confidence: float

    def to_citation(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "library": self.library,
            "version": self.version,
            "symbol": self.symbol,
            "section": self.section,
            "title": self.title,
            "source_url": self.source_url,
            "dense_score": round(self.dense_score, 4),
            "bm25_score": round(self.bm25_score, 4),
            "rrf_score": round(self.rrf_score, 4),
            "confidence": round(self.combined_confidence, 4),
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RAGResult:
    """Complete output of ChromaRAGEngine.retrieve()."""

    query: str
    expanded_query: str
    backend_used: str  # "chromadb" | "local_hybrid"
    library_filter: str | None
    chunks: list[RetrievedChunk] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)
    context_text: str = ""
    confidence_score: float = 0.0
    abstained: bool = False
    abstention_reason: str | None = None
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "expanded_query": self.expanded_query,
            "backend_used": self.backend_used,
            "library_filter": self.library_filter,
            "chunks": [c.to_dict() for c in self.chunks],
            "citations": self.citations,
            "context_text": self.context_text,
            "confidence_score": round(self.confidence_score, 4),
            "abstained": self.abstained,
            "abstention_reason": self.abstention_reason,
            "latency_ms": round(self.latency_ms, 2),
        }


class ChromaRAGEngine:
    """
    Pipeline 03 — Advanced Domain-Specific RAG Engine.
    - Uses persistent ChromaDB when installed; otherwise uses a built-in pure-Python
      persisted dense vector store (`local_hybrid`) in `data/chroma_db/local_index.json`.
    - Combines query expansion, dense cosine similarity, BM25 lexical scoring,
      Reciprocal Rank Fusion (RRF), MMR diversity reranking, and a confidence abstention gate.
    """

    def __init__(
        self,
        persist_dir: Path | str | None = None,
        db_path: Path | str | None = None,
        collection_name: str = COLLECTION_NAME,
        rrf_k: int = 60,
        min_confidence: float = 0.16,
        mmr_lambda: float = 0.72,
        prefer_chromadb: bool = True,
    ) -> None:
        self._explicit_persist_dir = Path(persist_dir) if persist_dir else None
        self.db_path = db_path
        self.collection_name = collection_name
        self.rrf_k = rrf_k
        self.min_confidence = min_confidence
        self.mmr_lambda = mmr_lambda
        self.prefer_chromadb = prefer_chromadb
        self._chroma_client: Any = None
        self._chroma_collection: Any = None
        self._last_persist_dir: Path | None = None

    @property
    def persist_dir(self) -> Path:
        return self._explicit_persist_dir or get_chroma_dir()

    @property
    def local_index_path(self) -> Path:
        return self.persist_dir / "local_index.json"

    @property
    def backend_name(self) -> str:
        if self.prefer_chromadb and chromadb is not None:
            return "chromadb"
        return "local_hybrid"

    def _get_chroma_collection(self) -> Any:
        target_dir = self.persist_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        if self._chroma_collection is None or self._last_persist_dir != target_dir:
            self._chroma_client = chromadb.PersistentClient(path=str(target_dir))
            self._chroma_collection = self._chroma_client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            self._last_persist_dir = target_dir
        return self._chroma_collection

    def _doc_to_embedding_text(self, doc: dict[str, Any]) -> str:
        return (
            f"{doc.get('library', '')} {doc.get('symbol', '')} {doc.get('title', '')} "
            f"{doc.get('section', '')} {doc.get('tags', '')}\n{doc.get('content', '')}\n"
            f"{doc.get('code_example', '')}"
        )

    def _load_local_index(self) -> list[dict[str, Any]]:
        if not self.local_index_path.exists():
            return []
        try:
            data = json.loads(self.local_index_path.read_text(encoding="utf-8"))
            return data.get("documents", []) if isinstance(data, dict) else []
        except (OSError, json.JSONDecodeError):
            return []

    def _save_local_index(self, docs: list[dict[str, Any]]) -> None:
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "backend": "local_hybrid",
            "collection": self.collection_name,
            "count": len(docs),
            "documents": docs,
        }
        self.local_index_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def index_documents(self, docs: list[dict[str, Any]], reset: bool = False) -> int:
        """Upsert structured document chunks into ChromaDB (if available) or local_hybrid JSON index."""
        if reset:
            self.reset_index()

        if not docs:
            return self.count_documents()

        prepared: list[dict[str, Any]] = []
        for doc in docs:
            embed_text = self._doc_to_embedding_text(doc)
            prepared.append(
                {
                    "doc_id": str(doc["doc_id"]),
                    "library": str(doc.get("library", "general")),
                    "version": str(doc.get("version", "latest")),
                    "symbol": str(doc.get("symbol", "")),
                    "section": str(doc.get("section", "")),
                    "title": str(doc.get("title", "")),
                    "content": str(doc.get("content", "")),
                    "code_example": str(doc.get("code_example", "")),
                    "source_url": str(doc.get("source_url", "")),
                    "tags": str(doc.get("tags", "")),
                    "embed_text": embed_text,
                    "vector": _hash_embed(embed_text),
                }
            )

        if self.backend_name == "chromadb":
            collection = self._get_chroma_collection()
            collection.upsert(
                ids=[d["doc_id"] for d in prepared],
                documents=[d["embed_text"] for d in prepared],
                embeddings=[d["vector"] for d in prepared],
                metadatas=[
                    {
                        "library": d["library"],
                        "version": d["version"],
                        "symbol": d["symbol"],
                        "section": d["section"],
                        "title": d["title"],
                        "content": d["content"],
                        "code_example": d["code_example"],
                        "source_url": d["source_url"],
                        "tags": d["tags"],
                    }
                    for d in prepared
                ],
            )
            return int(collection.count())

        # Local hybrid dense-vector store fallback
        existing_by_id = {d["doc_id"]: d for d in self._load_local_index()}
        for item in prepared:
            existing_by_id[item["doc_id"]] = item
        merged = list(existing_by_id.values())
        self._save_local_index(merged)
        return len(merged)

    def reset_index(self) -> None:
        if self.backend_name == "chromadb":
            target_dir = self.persist_dir
            target_dir.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(target_dir))
            try:
                client.delete_collection(self.collection_name)
            except Exception:
                pass
            self._chroma_client = client
            self._chroma_collection = client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            self._last_persist_dir = target_dir
        elif self.local_index_path.exists():
            self.local_index_path.unlink()

    def _load_all_docs(self, library_filter: str | None = None) -> list[dict[str, Any]]:
        if self.backend_name == "chromadb":
            collection = self._get_chroma_collection()
            where = {"library": library_filter} if library_filter else None
            raw = collection.get(where=where, include=["metadatas", "embeddings"])
            raw_ids = raw.get("ids")
            raw_metas = raw.get("metadatas")
            raw_embeds = raw.get("embeddings")
            ids = list(raw_ids) if raw_ids is not None else []
            metas = list(raw_metas) if raw_metas is not None else []
            embeds = list(raw_embeds) if raw_embeds is not None else []
            docs: list[dict[str, Any]] = []
            for idx, doc_id in enumerate(ids):
                meta = metas[idx] if idx < len(metas) else {}
                vec = [float(x) for x in embeds[idx]] if idx < len(embeds) and embeds[idx] is not None else []
                record = {
                    "doc_id": doc_id,
                    **meta,
                    "embed_text": self._doc_to_embedding_text(meta),
                    "vector": vec,
                }
                docs.append(record)
            return docs

        docs = self._load_local_index()
        if library_filter:
            lib_lower = library_filter.lower()
            docs = [d for d in docs if str(d.get("library", "")).lower() == lib_lower]
        return docs

    def count_documents(self) -> int:
        if self.backend_name == "chromadb":
            try:
                return int(self._get_chroma_collection().count())
            except Exception:
                return 0
        return len(self._load_local_index())

    def get_stats(self) -> dict[str, Any]:
        docs = self._load_all_docs()
        by_lib: dict[str, int] = {}
        for d in docs:
            lib = str(d.get("library", "unknown"))
            by_lib[lib] = by_lib.get(lib, 0) + 1
        return {
            "backend": self.backend_name,
            "chromadb_installed": chromadb is not None,
            "persist_dir": str(self.persist_dir),
            "collection_name": self.collection_name,
            "total_chunks": len(docs),
            "libraries": dict(sorted(by_lib.items())),
            "min_confidence": self.min_confidence,
        }

    def expand_query(self, query: str) -> str:
        """Append domain-specific synonyms for short or abbreviated developer queries."""
        base_tokens = _tokenize(query)
        additions: list[str] = []
        seen = set(base_tokens)
        for tok in base_tokens:
            extra = QUERY_EXPANSIONS.get(tok)
            if extra:
                for term in extra.split():
                    if term not in seen:
                        additions.append(term)
                        seen.add(term)
        if not additions:
            return query.strip()
        return f"{query.strip()} {' '.join(additions[:8])}"

    def _bm25_scores(self, query_tokens: list[str], docs: list[dict[str, Any]], k1: float = 1.5, b: float = 0.75) -> dict[str, float]:
        if not docs or not query_tokens:
            return {d["doc_id"]: 0.0 for d in docs}

        doc_tokens: dict[str, list[str]] = {}
        df: Counter[str] = Counter()
        for d in docs:
            toks = _tokenize(d.get("embed_text") or self._doc_to_embedding_text(d))
            doc_tokens[d["doc_id"]] = toks
            for term in set(toks):
                df[term] += 1

        n_docs = len(docs)
        avgdl = sum(len(t) for t in doc_tokens.values()) / max(n_docs, 1)
        scores: dict[str, float] = {}

        for d in docs:
            did = d["doc_id"]
            toks = doc_tokens[did]
            dl = len(toks)
            tf = Counter(toks)
            score = 0.0
            symbol_text = f"{d.get('symbol', '')} {d.get('title', '')}".lower()
            for q_tok in set(query_tokens):
                freq = tf.get(q_tok, 0)
                if freq == 0:
                    continue
                idf = math.log((n_docs - df[q_tok] + 0.5) / (df[q_tok] + 0.5) + 1.0)
                denom = freq + k1 * (1.0 - b + b * dl / max(avgdl, 1.0))
                term_score = idf * ((freq * (k1 + 1.0)) / max(denom, 1e-6))
                if len(q_tok) >= 3 and q_tok in symbol_text:
                    term_score *= 1.35  # boost exact API symbol/title hits
                score += term_score
            scores[did] = score
        return scores

    def _apply_mmr(
        self,
        candidates: list[tuple[dict[str, Any], float, float, float]],
        top_k: int,
    ) -> list[tuple[dict[str, Any], float, float, float]]:
        """Maximal Marginal Relevance reranking to reduce duplicate/overlapping chunks."""
        if len(candidates) <= top_k:
            return candidates

        selected: list[tuple[dict[str, Any], float, float, float]] = []
        pool = list(candidates)
        while pool and len(selected) < top_k:
            best_idx = 0
            best_mmr = -1e9
            for idx, (doc, _dense, _bm25, rrf) in enumerate(pool):
                if not selected:
                    mmr_score = rrf
                else:
                    max_sim = max(
                        _cosine_similarity(doc.get("vector", []), s[0].get("vector", []))
                        for s in selected
                    )
                    mmr_score = self.mmr_lambda * rrf - (1.0 - self.mmr_lambda) * max_sim
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_idx = idx
            selected.append(pool.pop(best_idx))
        return selected

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        library_filter: str | None = None,
    ) -> RAGResult:
        """Run hybrid retrieval (dense cosine + BM25), RRF fusion, MMR reranking, and confidence gating."""
        started = time.perf_counter()
        cleaned_query = (query or "").strip()
        normalized_filter = (library_filter or "").strip() or None
        if normalized_filter and normalized_filter.lower() == "all":
            normalized_filter = None

        if not cleaned_query:
            return RAGResult(
                query="",
                expanded_query="",
                backend_used=self.backend_name,
                library_filter=normalized_filter,
                abstained=True,
                abstention_reason="Empty query submitted.",
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )

        docs = self._load_all_docs(library_filter=normalized_filter)
        if not docs:
            return RAGResult(
                query=cleaned_query,
                expanded_query=cleaned_query,
                backend_used=self.backend_name,
                library_filter=normalized_filter,
                abstained=True,
                abstention_reason=(
                    f"No indexed documents found"
                    + (f" for library '{normalized_filter}'." if normalized_filter else ".")
                ),
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )

        expanded = self.expand_query(cleaned_query)
        q_tokens = _tokenize(expanded)
        raw_q_tokens = _tokenize(cleaned_query)
        q_vec = _hash_embed(expanded)

        # 1. Dense vector cosine similarity (ChromaDB or local hashed vectors)
        dense_scores: dict[str, float] = {}
        if self.backend_name == "chromadb":
            collection = self._get_chroma_collection()
            where = {"library": normalized_filter} if normalized_filter else None
            n_results = min(max(top_k * 3, 10), len(docs))
            res = collection.query(
                query_embeddings=[q_vec],
                n_results=n_results,
                where=where,
                include=["distances"],
            )
            ids = (res.get("ids") or [[]])[0]
            dists = (res.get("distances") or [[]])[0]
            for doc_id, dist in zip(ids, dists):
                dense_scores[doc_id] = max(0.0, 1.0 - float(dist))
            for d in docs:
                dense_scores.setdefault(d["doc_id"], max(0.0, _cosine_similarity(q_vec, d.get("vector", []))))
        else:
            for d in docs:
                dense_scores[d["doc_id"]] = max(0.0, _cosine_similarity(q_vec, d.get("vector", [])))

        # 2. BM25 lexical scoring (strong for exact API symbol names)
        bm25_scores = self._bm25_scores(q_tokens, docs)

        # 3. Reciprocal Rank Fusion (RRF)
        dense_ranked = sorted(docs, key=lambda d: dense_scores.get(d["doc_id"], 0.0), reverse=True)
        bm25_ranked = sorted(docs, key=lambda d: bm25_scores.get(d["doc_id"], 0.0), reverse=True)
        dense_rank = {d["doc_id"]: rank + 1 for rank, d in enumerate(dense_ranked)}
        bm25_rank = {d["doc_id"]: rank + 1 for rank, d in enumerate(bm25_ranked)}

        max_bm25 = max(bm25_scores.values(), default=0.0)
        candidates: list[tuple[dict[str, Any], float, float, float]] = []
        for d in docs:
            did = d["doc_id"]
            rrf = (1.0 / (self.rrf_k + dense_rank[did])) + (1.0 / (self.rrf_k + bm25_rank[did]))
            candidates.append((d, dense_scores.get(did, 0.0), bm25_scores.get(did, 0.0), rrf))

        candidates.sort(key=lambda item: item[3], reverse=True)
        # Keep a healthy candidate pool for MMR diversity reranking
        shortlist = candidates[: max(top_k * 3, 6)]
        selected = self._apply_mmr(shortlist, top_k=max(1, top_k))

        chunks: list[RetrievedChunk] = []
        raw_q_set = set(raw_q_tokens)
        for d, dense, bm25, rrf in selected:
            doc_toks = set(_tokenize(d.get("embed_text") or self._doc_to_embedding_text(d)))
            matched_raw = [t for t in raw_q_set if t in doc_toks]
            raw_coverage = (
                len(matched_raw) / max(len(raw_q_set), 1)
                if raw_q_set
                else 0.0
            )
            norm_bm25 = (bm25 / max_bm25) if max_bm25 > 0.0 else 0.0
            # Guard against false positives caused by a single ultra-generic word (e.g., "data")
            only_generic_match = (
                len(matched_raw) > 0
                and all(t in GENERIC_SINGLE_TOKENS for t in matched_raw)
                and len(matched_raw) < 2
            )
            # Grounded confidence blends raw lexical coverage, vector cosine, and relative BM25
            conf = min(1.0, 0.45 * dense + 0.35 * raw_coverage + 0.20 * (norm_bm25 if bm25 > 0.5 else 0.0))
            if only_generic_match:
                conf = min(conf, 0.14)
            chunks.append(
                RetrievedChunk(
                    doc_id=d["doc_id"],
                    library=d.get("library", "general"),
                    version=d.get("version", "latest"),
                    symbol=d.get("symbol", ""),
                    section=d.get("section", ""),
                    title=d.get("title", ""),
                    content=d.get("content", ""),
                    code_example=d.get("code_example", ""),
                    source_url=d.get("source_url", ""),
                    dense_score=dense,
                    bm25_score=bm25,
                    rrf_score=rrf,
                    combined_confidence=conf,
                )
            )

        # Keep only genuinely relevant chunks for LLM context & citations (no noisy 0.01 fillers)
        relevant_floor = max(self.min_confidence, 0.22)
        relevant_chunks = [
            c for c in chunks
            if c.combined_confidence >= relevant_floor and c.bm25_score > 0.0
        ]
        # Allow a single strong semantic hit when BM25 is empty (e.g., paraphrased query)
        if not relevant_chunks and chunks:
            best = max(chunks, key=lambda c: c.combined_confidence)
            if best.combined_confidence >= 0.28:
                relevant_chunks = [best]

        top_conf = max((c.combined_confidence for c in relevant_chunks), default=(max((c.combined_confidence for c in chunks), default=0.0)))
        abstained = len(relevant_chunks) == 0
        reason = (
            f"No documentation chunk met the relevance threshold ({relevant_floor:.2f}); "
            f"highest score was {top_conf:.2f}."
            if abstained
            else None
        )

        context_blocks: list[str] = []
        if not abstained:
            for idx, c in enumerate(relevant_chunks, start=1):
                block = (
                    f"[Source {idx}] {c.library} ({c.version}) — {c.symbol} | {c.title}\n"
                    f"URL: {c.source_url}\n"
                    f"{c.content}"
                )
                if c.code_example:
                    block += f"\nExample:\n```python\n{c.code_example.strip()}\n```"
                context_blocks.append(block)

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return RAGResult(
            query=cleaned_query,
            expanded_query=expanded,
            backend_used=self.backend_name,
            library_filter=normalized_filter,
            chunks=relevant_chunks if not abstained else chunks,
            citations=[c.to_citation() for c in relevant_chunks] if not abstained else [],
            context_text="\n\n---\n\n".join(context_blocks),
            confidence_score=top_conf,
            abstained=abstained,
            abstention_reason=reason,
            latency_ms=elapsed_ms,
        )

    def sync_from_sqlite(self, reset: bool = False) -> int:
        """Rebuild or upsert the vector index from RAG_DOCUMENTS rows stored in SQLite."""
        with db_session(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT doc_id, library, version, symbol, section, title,
                       content, code_example, source_url, tags
                FROM RAG_DOCUMENTS
                ORDER BY library ASC, doc_id ASC
                """
            ).fetchall()
        docs = [dict(r) for r in rows]
        return self.index_documents(docs, reset=reset)
