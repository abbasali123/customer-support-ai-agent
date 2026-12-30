"""Knowledge base: markdown -> sections -> hybrid (BM25 + vector, RRF) retrieval."""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

from langchain_core.embeddings import Embeddings
from rank_bm25 import BM25Okapi

from support_agent.schemas import Passage

_WORD = re.compile(r"[a-z0-9$]+")
_STOP = {
    "the", "a", "an", "is", "are", "to", "of", "and", "or", "in", "on", "for", "it", "my", "i",
    "me", "do", "does", "can", "how", "what", "when", "you", "your", "we", "our", "if", "be",
    "with", "that", "this", "at", "by", "from", "as", "was", "will", "not", "have", "has",
}  # fmt: skip
DIM = 256
RRF_K = 60


def terms(text: str) -> list[str]:
    out = []
    for w in _WORD.findall(text.lower()):
        if w in _STOP or len(w) < 2:
            continue
        for suffix in ("ing", "ed", "es", "s"):  # crude stemmer
            if w.endswith(suffix) and len(w) - len(suffix) >= 3:
                w = w[: -len(suffix)]
                break
        out.append(w)
    return out


class HashEmbeddings(Embeddings):
    """Deterministic hashed bag-of-words embeddings (offline demo and tests)."""

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * DIM
        for t in terms(text):
            h = int(hashlib.md5(t.encode()).hexdigest(), 16)  # noqa: S324 - not security related
            vec[h % DIM] += 1.0 if (h >> 20) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def load_sections(kb_dir: Path) -> list[Passage]:
    """One passage per `##` section; the `#` title becomes the source name."""
    passages: list[Passage] = []
    for path in sorted(kb_dir.glob("*.md")):
        source, section, buf = path.stem, "Overview", []

        def flush(source: str, section: str, buf: list[str]) -> None:
            text = " ".join(" ".join(buf).split())
            if text:
                passages.append(Passage(source=source, section=section, text=text))

        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                source = line[2:].strip()
            elif line.startswith("## "):
                flush(source, section, buf)
                section, buf = line[3:].strip(), []
            else:
                buf.append(line.strip())
        flush(source, section, buf)
    return passages


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


class KnowledgeBase:
    def __init__(self, passages: list[Passage], embeddings: Embeddings) -> None:
        if not passages:
            raise ValueError("Knowledge base is empty.")
        self._passages = passages
        self._emb = embeddings
        self._vectors = embeddings.embed_documents(
            [f"{p.source} {p.section} {p.text}" for p in passages]
        )
        self._bm25 = BM25Okapi([terms(f"{p.source} {p.section} {p.text}") for p in passages])

    @classmethod
    def from_dir(cls, kb_dir: str | Path, embeddings: Embeddings) -> KnowledgeBase:
        return cls(load_sections(Path(kb_dir)), embeddings)

    def __len__(self) -> int:
        return len(self._passages)

    def search(self, query: str, k: int = 4, min_score: float = 0.0) -> list[Passage]:
        q_terms = terms(query)
        if not q_terms:
            return []
        bm25 = self._bm25.get_scores(q_terms)
        qv = self._emb.embed_query(query)
        sims = [_cosine(qv, v) for v in self._vectors]
        fused: dict[int, float] = {}
        for ranking in (
            sorted(range(len(bm25)), key=lambda i: bm25[i], reverse=True),
            sorted(range(len(sims)), key=lambda i: sims[i], reverse=True),
        ):
            for rank, idx in enumerate(ranking):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)
        out = []
        for idx in sorted(fused, key=fused.get, reverse=True)[:k]:
            if bm25[idx] <= min_score and sims[idx] <= 0:  # nothing lexical or semantic
                continue
            out.append(self._passages[idx].model_copy(update={"score": round(fused[idx], 4)}))
        return out
