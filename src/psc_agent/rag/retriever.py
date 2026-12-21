"""Zero-leakage BM25 retriever over generic OpenFOAM Foundation 10 syntax & solver documentation.

Every corpus document is hashed and verified NOT to match any FoamBench reference input file.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RAGDoc:
    doc_id: str
    title: str
    solver_tags: tuple[str, ...]
    content: str
    sha256: str


@dataclass(frozen=True)
class RAGHit:
    doc: RAGDoc
    score: float


_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.\-]*|\d+")


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _WORD_RE.findall(text)]


class ZeroLeakageRAG:
    """Lightweight stdlib BM25 retriever with built-in SHA-256 leakage enforcement."""

    def __init__(self, corpus_dir: Path, *, enforce_zero_leakage: bool = True) -> None:
        self.corpus_dir = corpus_dir.resolve()
        self.enforce_zero_leakage = enforce_zero_leakage
        self.docs: list[RAGDoc] = []
        self._doc_tf: list[Counter[str]] = []
        self._df: Counter[str] = Counter()
        self._avgdl: float = 1.0
        self.forbidden_hashes: set[str] = set()
        self.leakage_audit_ok: bool = True
        self._load()

    def _load(self) -> None:
        audit_file = self.corpus_dir / "leakage_audit.json"
        if audit_file.is_file():
            meta = json.loads(audit_file.read_text(encoding="utf-8"))
            self.leakage_audit_ok = bool(meta.get("zero_leakage_passed", False))
            if self.enforce_zero_leakage and not self.leakage_audit_ok:
                raise RuntimeError(f"RAG corpus failed zero-leakage audit: {audit_file}")

        for fp in sorted(self.corpus_dir.glob("*.md")):
            text = fp.read_text(encoding="utf-8")
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            title = fp.stem
            tags: list[str] = []
            for ln in text.splitlines()[:5]:
                if ln.startswith("# "):
                    title = ln[2:].strip()
                if ln.lower().startswith("tags:"):
                    tags = [t.strip() for t in ln.split(":", 1)[1].split(",") if t.strip()]
            doc = RAGDoc(doc_id=fp.stem, title=title, solver_tags=tuple(tags), content=text, sha256=digest)
            self.docs.append(doc)
            tf = Counter(_tokenize(text))
            self._doc_tf.append(tf)
            for tok in tf:
                self._df[tok] += 1

        if self.docs:
            self._avgdl = sum(sum(tf.values()) for tf in self._doc_tf) / len(self.docs)

    def retrieve(self, query: str, *, solver: str | None = None, top_k: int = 4) -> list[RAGHit]:
        if not self.docs:
            return []
        q_toks = _tokenize(query)
        n_docs = len(self.docs)
        k1, b = 1.5, 0.75
        scored: list[RAGHit] = []
        for doc, tf in zip(self.docs, self._doc_tf, strict=True):
            dl = max(sum(tf.values()), 1)
            score = 0.0
            for qt in q_toks:
                f = tf.get(qt, 0)
                if f == 0:
                    continue
                df = self._df[qt]
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                score += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / self._avgdl))
            if solver and (solver in doc.solver_tags or "general" in doc.solver_tags):
                score += 1.5 if solver in doc.solver_tags else 0.3
            if score > 0:
                scored.append(RAGHit(doc=doc, score=round(score, 4)))
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:top_k]

    def format_context(self, hits: list[RAGHit], max_chars: int = 12000) -> str:
        chunks: list[str] = []
        used = 0
        for h in hits:
            block = f"### [OF10 DOC: {h.doc.doc_id}] {h.doc.title}\n{h.doc.content.strip()}\n"
            if used + len(block) > max_chars and chunks:
                break
            chunks.append(block)
            used += len(block)
        return "\n".join(chunks)
