"""Failure attribution: name the *first* broken stage instead of blaming "RAG".

Two different questions, deliberately kept apart:

* **可用性** — is the evidence inside the top-k window at all? (a reader can use it)
* **可信度** — is it at rank 1? (a reader that only reads the first chunk can use it)

Mixing these into one "pass rate" hides the most common real failure: the answer
was in the window, ranked 4th, behind a plausible-looking distractor. So the
taxonomy is:

    ABSENT / SPLIT  ->  the chunker destroyed the evidence (index level)
    MISS            ->  the evidence exists in the index but never entered top-k
    HIT_LATE        ->  inside top-k, but not at rank 1
    HIT_FIRST       ->  rank 1 covers every gold span

Priority is upstream-first: a query that is both SPLIT and MISS is reported as
SPLIT, because fixing the retriever cannot help while the chunker cuts the
sentence in half.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .metrics import all_cover_rank_of, first_cover_rank_of
from .text import jaccard, token_set, tokenize
from .types import Chunk, Hit, QAItem, Span

HIT_FIRST = "HIT_FIRST"
HIT_LATE = "HIT_LATE"
MISS = "MISS"
SPLIT = "SPLIT"
ABSENT = "ABSENT"

FAILURE_ORDER = (SPLIT, ABSENT, MISS, HIT_LATE, HIT_FIRST)
FAILURE_ZH = {
    SPLIT: "证据被切断",
    ABSENT: "证据不在索引",
    MISS: "未进窗口",
    HIT_LATE: "迟到（窗口内非首位）",
    HIT_FIRST: "首位命中",
}
COVERED = (HIT_FIRST, HIT_LATE)


class CoverageMap:
    """Which chunks contain which gold spans, per document."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.by_doc: Dict[str, List[Chunk]] = {}
        for c in chunks:
            self.by_doc.setdefault(c.doc_id, []).append(c)
        for lst in self.by_doc.values():
            lst.sort(key=lambda c: (c.start, c.end))

    def covering(self, span: Span) -> List[Chunk]:
        return [c for c in self.by_doc.get(span.doc_id, []) if c.covers(span)]

    def best_overlap(self, span: Span) -> float:
        return max(
            (c.overlap_with(span) for c in self.by_doc.get(span.doc_id, [])), default=0.0
        )

    def union_covers(self, span: Span) -> bool:
        """Do adjacent chunks cover the span collectively (i.e. it was only cut)?"""
        pieces = sorted(
            (max(c.start, span.start), min(c.end, span.end))
            for c in self.by_doc.get(span.doc_id, [])
            if c.overlap_chars(span) > 0
        )
        if not pieces:
            return False
        cursor = span.start
        for s, e in pieces:
            if s > cursor:
                return False
            cursor = max(cursor, e)
            if cursor >= span.end:
                return True
        return cursor >= span.end

    def index_ceiling(self, item: QAItem) -> bool:
        """True when this chunking makes a fully-correct top-k *possible* at all."""
        return all(self.covering(s) for s in item.gold if s.length)


@dataclass
class Diagnosis:
    qid: str
    failure: str
    k_needed: Optional[int]
    rank_of_best: Optional[int]
    coverage: float
    flags: Tuple[str, ...] = ()
    detail: str = ""

    @property
    def covered(self) -> bool:
        return self.failure in COVERED

    @property
    def first(self) -> bool:
        return self.failure == HIT_FIRST


def _flags(
    item: QAItem, hits: Sequence[Hit], cov: CoverageMap, k: int, ceiling: bool
) -> Tuple[str, ...]:
    flags: List[str] = []
    gold_docs = {s.doc_id for s in item.gold}
    q_tokens = token_set(item.question)

    # lexical gap: the query shares almost nothing with the evidence sentence
    best_ev = 0.0
    for s in item.gold:
        for c in cov.by_doc.get(s.doc_id, []):
            if c.overlap_with(s) > 0:
                best_ev = max(
                    best_ev, len(q_tokens & token_set(c.text)) / max(1, len(q_tokens))
                )
    if best_ev < 0.34:
        flags.append("LEXICAL_GAP")

    # crowding: one non-gold document eats half the window
    if hits:
        counts: Dict[str, int] = {}
        for h in hits[:k]:
            counts[h.chunk.doc_id] = counts.get(h.chunk.doc_id, 0) + 1
        top_doc, top_n = max(counts.items(), key=lambda kv: kv[1])
        if top_doc not in gold_docs and top_n >= max(2, k // 2 + 1):
            flags.append("CROWDING")

    # duplicate chunks competing for the same slot
    for i in range(min(len(hits) - 1, k - 1)):
        a, b = hits[i].chunk, hits[i + 1].chunk
        if jaccard(tokenize(a.text), tokenize(b.text)) > 0.85:
            flags.append("DUP")
            break

    if len(tokenize(item.question)) < 4:
        flags.append("SHORT_QUERY")
    if not hits:
        flags.append("EMPTY")
    # near miss: the span is only partially visible (chunk boundary clipped it)
    for s in item.gold:
        if s.length and not cov.covering(s) and cov.best_overlap(s) >= 0.5:
            flags.append("CLIPPED")
            break
    if not ceiling:
        flags.append("UNRETRIEVABLE")
    return tuple(flags)


def diagnose(
    item: QAItem,
    hits: Sequence[Hit],
    cov: CoverageMap,
    k: int,
    spans: Optional[Sequence[Span]] = None,
) -> Diagnosis:
    """`spans` lets the caller score *effective* windows (e.g. neighbour-expanded)
    while the chunk-level diagnosis still runs on the raw chunks."""
    gold = [s for s in item.gold if s.length]
    eff = list(spans) if spans is not None else [h.chunk.span for h in hits]
    k_needed = all_cover_rank_of(eff, gold)
    best_rank = first_cover_rank_of(eff, gold)
    ceil_ok = cov.index_ceiling(item)
    flags = _flags(item, hits, cov, k, ceil_ok)

    missing = [s for s in gold if not cov.covering(s)]
    if missing:
        span = missing[0]
        if cov.union_covers(span):
            return Diagnosis(
                item.qid, SPLIT, k_needed, best_rank, 0.0, flags,
                f"证据被切片边界切断（{span.length} 字，最大覆盖 {cov.best_overlap(span):.0%}）",
            )
        return Diagnosis(
            item.qid, ABSENT, k_needed, best_rank, 0.0, flags,
            f"任何片段都未覆盖该证据（最大覆盖 {cov.best_overlap(span):.0%}）",
        )

    if best_rank is None or k_needed is None or k_needed > k:
        return Diagnosis(
            item.qid, MISS, k_needed, best_rank, 0.0, flags,
            "证据片段存在但未进入 top-k"
            + (f"（最早出现在第 {best_rank} 位）" if best_rank else ""),
        )

    if hits and gold and all(eff[0].contains(s) for s in gold):
        return Diagnosis(item.qid, HIT_FIRST, 1, 1, 1.0, flags, "首位片段覆盖全部证据")

    return Diagnosis(
        item.qid, HIT_LATE, k_needed, best_rank, 1.0, flags,
        f"证据在第 {best_rank} 位才出现，需要 k={k_needed} 才能看全",
    )


def ceiling(items: Sequence[QAItem], cov: CoverageMap) -> float:
    """Share of queries the current chunking makes retrievable in principle."""
    if not items:
        return 0.0
    ok = sum(1 for it in items if cov.index_ceiling(it))
    return ok / len(items)


def taxonomy(diags: Sequence[Diagnosis]) -> Dict[str, int]:
    counts = {k: 0 for k in FAILURE_ORDER}
    for d in diags:
        counts[d.failure] += 1
    return counts


def flag_counts(diags: Sequence[Diagnosis]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for d in diags:
        for f in d.flags:
            out[f] = out.get(f, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))
