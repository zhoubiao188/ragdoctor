"""Retrieval pipeline: chunk -> index -> fuse -> diversify -> top-k.

Fusion is Reciprocal Rank Fusion because it needs no score calibration between
an unbounded BM25 score and a cosine in [-1, 1]. Everything is exposed through
``explain()`` so the diagnostics can point at *which view* lost the evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .chunking import chunk_corpus
from .glossary import DEFAULT_GLOSSARY, expand as expand_query
from .index import BM25, HashingEmbedder, VectorStore
from .text import jaccard, token_set, tokenize
from .types import Chunk, Doc, Hit, Span


@dataclass(frozen=True)
class PipelineConfig:
    chunker: str = "heading"
    chunk_size: int = 400
    overlap: int = 60
    min_chars: int = 120
    retriever: str = "hybrid"  # bm25 | dense | hybrid
    top_k: int = 5
    pool: int = 50
    rrf_k: int = 60
    heading_boost: float = 0.0
    diversity: float = 0.0
    rerank: str = "none"  # none | coverage
    rerank_weight: float = 0.5
    heading_weight: int = 1  # how many times the section heading joins the term bag
    rewrite: bool = False  # expand query with the failure-driven glossary
    expand: int = 0  # merge +/- N neighbouring chunks into the reader's window
    dim: int = 512

    def chunk_kwargs(self) -> Dict[str, int]:
        if self.chunker == "fixed":
            return {"size": self.chunk_size, "overlap": self.overlap}
        if self.chunker == "sentence":
            return {"max_chars": self.chunk_size}
        if self.chunker == "heading":
            return {"max_chars": self.chunk_size, "min_chars": self.min_chars}
        raise ValueError(f"unknown chunker: {self.chunker!r}")

    def with_(self, **kw) -> "PipelineConfig":
        return replace(self, **kw)

    @property
    def name(self) -> str:
        bits = [f"{self.chunker}{self.chunk_size}", self.retriever, f"k{self.top_k}"]
        if self.heading_boost:
            bits.append(f"hb{self.heading_boost:g}")
        if self.diversity:
            bits.append(f"div{self.diversity:g}")
        if self.rerank != "none":
            bits.append(f"rr:{self.rerank}{self.rerank_weight:g}")
        if self.heading_weight != 1:
            bits.append(f"hw{self.heading_weight}")
        if self.rewrite:
            bits.append("rw")
        if self.expand:
            bits.append(f"exp{self.expand}")
        return "/".join(bits)


class Pipeline:
    def __init__(
        self,
        docs: Sequence[Doc],
        config: PipelineConfig,
        glossary: Optional[Dict[str, str]] = None,
    ) -> None:
        self.config = config
        self.docs = list(docs)
        self.chunks: List[Chunk] = chunk_corpus(
            self.docs, strategy=config.chunker, **config.chunk_kwargs()
        )
        if not self.chunks:
            raise ValueError("no chunks produced; corpus is empty?")
        self._by_id: Dict[str, Chunk] = {c.chunk_id: c for c in self.chunks}
        hw = max(0, config.heading_weight)
        self._tokens: Dict[str, List[str]] = {}
        for c in self.chunks:
            bag = tokenize(c.text)
            if hw:
                bag = bag + tokenize(c.heading) * hw
            self._tokens[c.chunk_id] = bag
        self.bm25 = BM25()
        for c in self.chunks:
            self.bm25.add(c.chunk_id, self._tokens[c.chunk_id])
        self.bm25.build()
        self.store = VectorStore(HashingEmbedder(dim=config.dim))
        self.store.fit([c.chunk_id for c in self.chunks], [c.text for c in self.chunks])
        self._vec_cache: Dict[str, List[float]] = {
            c.chunk_id: self.store.vector(c.chunk_id) for c in self.chunks
        }
        self.glossary = DEFAULT_GLOSSARY if glossary is None else glossary
        self._doc_chunks: Dict[str, List[Chunk]] = {}
        for c in self.chunks:
            self._doc_chunks.setdefault(c.doc_id, []).append(c)
        for lst in self._doc_chunks.values():
            lst.sort(key=lambda c: c.start)

    # -- individual views -------------------------------------------------
    def lexical_ranks(self, query: str) -> List[Tuple[str, float]]:
        scores = self.bm25.score(tokenize(query))
        if self.config.heading_boost:
            q = token_set(query)
            for cid in list(scores):
                head = token_set(self._by_id[cid].heading)
                if head & q:
                    scores[cid] *= 1.0 + self.config.heading_boost
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[: self.config.pool]

    def dense_ranks(self, query: str) -> List[Tuple[str, float]]:
        return self.store.search(query, top_n=self.config.pool)

    # -- fusion -----------------------------------------------------------
    def effective_query(self, query: str) -> str:
        return expand_query(query, self.glossary) if self.config.rewrite else query

    def expanded_span(self, chunk: Chunk, n: Optional[int] = None) -> Span:
        """The window the reader actually sees: the chunk plus +/- n neighbours."""
        n = self.config.expand if n is None else n
        lst = self._doc_chunks.get(chunk.doc_id, [])
        if n <= 0 or not lst:
            return chunk.span
        idx = next((i for i, c in enumerate(lst) if c.chunk_id == chunk.chunk_id), None)
        if idx is None:
            return chunk.span
        lo = max(0, idx - n)
        hi = min(len(lst) - 1, idx + n)
        return Span(chunk.doc_id, lst[lo].start, lst[hi].end)

    def search(self, query: str) -> List[Hit]:
        query = self.effective_query(query)
        views: Dict[str, List[Tuple[str, float]]] = {}
        mode = self.config.retriever
        if mode in ("bm25", "hybrid"):
            views["bm25"] = self.lexical_ranks(query)
        if mode in ("dense", "hybrid"):
            views["dense"] = self.dense_ranks(query)
        if not views:
            raise ValueError(f"unknown retriever: {mode!r}")

        fused: Dict[str, float] = {}
        for _, ranked in views.items():
            for rank, (cid, _score) in enumerate(ranked, start=1):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.config.rrf_k + rank)
        ordered = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
        ordered = self._rerank(query, ordered)
        chosen = self._diversify(query, ordered)[: self.config.top_k]
        return [
            Hit(chunk=self._by_id[cid], rank=i, score=score, source=mode)
            for i, (cid, score) in enumerate(chosen, start=1)
        ]

    def _rerank(self, query: str, ordered: List[Tuple[str, float]]) -> List[Tuple[str, float]]:
        """Blend rank position with *query coverage* of the chunk.

        BM25 accumulates evidence: a 480-character chunk that happens to contain
        four of six query bigrams can beat a 90-character chunk that contains all
        six. That is exactly the distractor that buries the right answer, so we
        score ``|q ∩ chunk| / |q|`` and blend it with the reciprocal rank.
        """
        mode = self.config.rerank
        if mode == "none":
            return ordered
        if mode != "coverage":
            raise ValueError(f"unknown rerank mode: {mode!r}")
        w = self.config.rerank_weight
        q = token_set(query)
        n = max(1, len(q))
        pool = ordered[: self.config.pool]
        scored: List[Tuple[str, float]] = []
        for i, (cid, _score) in enumerate(pool):
            base = 1.0 / (1 + i)
            cov = len(q & set(self._tokens[cid])) / n
            scored.append((cid, (1 - w) * base + w * cov))
        scored.sort(key=lambda kv: (-kv[1], kv[0]))
        rest = [kv for kv in ordered if kv[0] not in {c for c, _ in pool}]
        return scored + rest

    def _diversify(self, query: str, ordered: List[Tuple[str, float]]) -> List[Tuple[str, float]]:
        lam = self.config.diversity
        if lam <= 0 or len(ordered) <= 1:
            return ordered
        pool = ordered[: self.config.pool]
        q = token_set(query)
        sel: List[str] = []
        remaining = [cid for cid, _ in pool]
        base = {cid: 1.0 / (1 + i) for i, (cid, _) in enumerate(pool)}
        while remaining:
            best, best_score = None, -1e9
            for cid in remaining:
                rel = base[cid] + (0.1 if q & token_set(self._by_id[cid].heading) else 0.0)
                sim = max(
                    (jaccard(self._tokens[cid], self._tokens[s]) for s in sel), default=0.0
                )
                score = (1 - lam) * rel - lam * sim
                if score > best_score:
                    best, best_score = cid, score
            sel.append(best)
            remaining.remove(best)
        return [(cid, base[cid]) for cid in sel]

    # -- explanation ------------------------------------------------------
    def explain(self, query: str, top_n: int = 5) -> List[Dict[str, object]]:
        lex = dict(self.lexical_ranks(query))
        lex_rank = {cid: i for i, (cid, _) in enumerate(self.lexical_ranks(query), start=1)}
        den_rank = {cid: i for i, (cid, _) in enumerate(self.dense_ranks(query), start=1)}
        out = []
        for hit in self.search(query)[:top_n]:
            cid = hit.chunk.chunk_id
            out.append(
                {
                    "rank": hit.rank,
                    "chunk_id": cid,
                    "heading": hit.chunk.heading,
                    "bm25": round(lex.get(cid, 0.0), 3),
                    "bm25_rank": lex_rank.get(cid),
                    "dense_rank": den_rank.get(cid),
                    "chars": hit.chunk.n_chars,
                    "text": hit.chunk.text[:120],
                }
            )
        return out
