"""Two independent retrieval views: BM25 (lexical) and hashed char-token vectors.

The vector view is deliberately *not* a neural embedder: it is a deterministic
feature-hashed TF-IDF over the same CJK bigrams. That is a feature, not a
shortcut — the point of this harness is to separate "chunking went wrong" from
"the ranking signal is weak", and you can only do that with a retriever whose
behaviour you can fully explain. Swap in a real embedder by implementing
``Embedder.encode``.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from typing import Dict, Iterable, List, Protocol, Sequence, Tuple

from .text import tokenize


class Embedder(Protocol):
    dim: int

    def fit(self, corpus_tokens: Sequence[Sequence[str]]) -> None: ...

    def encode(self, tokens: Sequence[str]) -> List[float]: ...


class BM25:
    """Okapi BM25 with the standard Lucene-style IDF, no external deps."""

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        if k1 <= 0:
            raise ValueError("k1 must be > 0")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be in [0, 1]")
        self.k1 = k1
        self.b = b
        self._tf: Dict[str, Counter] = {}
        self._len: Dict[str, int] = {}
        self._df: Counter = Counter()
        self._ids: List[str] = []
        self._avgdl = 0.0
        self._finalized = False

    def add(self, key: str, tokens: Sequence[str]) -> None:
        if self._finalized:
            raise RuntimeError("cannot add documents after build()")
        if key in self._tf:
            raise ValueError(f"duplicate key: {key}")
        tf = Counter(tokens)
        self._tf[key] = tf
        self._len[key] = len(tokens)
        for tok in tf:
            self._df[tok] += 1
        self._ids.append(key)

    def build(self) -> "BM25":
        n = len(self._ids)
        self._avgdl = (sum(self._len.values()) / n) if n else 0.0
        self._finalized = True
        return self

    @property
    def size(self) -> int:
        return len(self._ids)

    def idf(self, token: str) -> float:
        n = max(1, len(self._ids))
        df = self._df.get(token, 0)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def score(self, query_tokens: Sequence[str]) -> Dict[str, float]:
        if not self._finalized:
            raise RuntimeError("call build() first")
        result: Dict[str, float] = {}
        if not query_tokens or not self._ids:
            return result
        avgdl = self._avgdl or 1.0
        for key in self._ids:
            tf = self._tf[key]
            dl = self._len[key]
            total = 0.0
            for tok in query_tokens:
                f = tf.get(tok)
                if not f:
                    continue
                denom = f + self.k1 * (1.0 - self.b + self.b * dl / avgdl)
                total += self.idf(tok) * (f * (self.k1 + 1.0)) / denom
            if total:
                result[key] = total
        return result


class HashingEmbedder:
    """Signed feature hashing over (idf-weighted, sublinear-tf) token counts."""

    def __init__(self, dim: int = 512, seed: str = "ragdoctor") -> None:
        if dim <= 0:
            raise ValueError("dim must be > 0")
        self.dim = dim
        self.seed = seed
        self._idf: Dict[str, float] = {}
        self._default_idf = 1.0

    def _bucket(self, token: str) -> Tuple[int, float]:
        digest = hashlib.blake2b(
            f"{self.seed}:{token}".encode("utf-8"), digest_size=8
        ).digest()
        value = int.from_bytes(digest, "big")
        return value % self.dim, 1.0 if (value >> 63) & 1 else -1.0

    def fit(self, corpus_tokens: Sequence[Sequence[str]]) -> None:
        df: Counter = Counter()
        for toks in corpus_tokens:
            for tok in set(toks):
                df[tok] += 1
        n = max(1, len(corpus_tokens))
        self._idf = {
            tok: math.log((n + 1) / (c + 1)) + 1.0 for tok, c in df.items()
        }
        self._default_idf = math.log(n + 1) + 1.0

    def encode(self, tokens: Sequence[str]) -> List[float]:
        vec = [0.0] * self.dim
        if not tokens:
            return vec
        tf = Counter(tokens)
        for tok, count in tf.items():
            bucket, sign = self._bucket(tok)
            weight = (1.0 + math.log(count)) * self._idf.get(tok, self._default_idf)
            vec[bucket] += sign * weight
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def encode_text(self, text: str) -> List[float]:
        return self.encode(tokenize(text))


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError("dimension mismatch")
    return sum(x * y for x, y in zip(a, b))


class VectorStore:
    """Flat brute-force store. Fine up to ~100k chunks, which is the scale where
    the diagnostics are most useful anyway."""

    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self._ids: List[str] = []
        self._vecs: List[List[float]] = []

    def fit(self, keys: Sequence[str], texts: Sequence[str]) -> "VectorStore":
        toks = [tokenize(t) for t in texts]
        self.embedder.fit(toks)
        self._ids = list(keys)
        self._vecs = [self.embedder.encode(t) for t in toks]
        return self

    def search(self, query: str, top_n: int = 50) -> List[Tuple[str, float]]:
        qv = self.embedder.encode_text(query)
        scored = [(key, cosine(qv, vec)) for key, vec in zip(self._ids, self._vecs)]
        scored = [s for s in scored if s[1] > 0]
        scored.sort(key=lambda kv: (-kv[1], kv[0]))
        return scored[:top_n]

    def vector(self, key: str) -> List[float]:
        idx = self._ids.index(key)
        return self._vecs[idx]
