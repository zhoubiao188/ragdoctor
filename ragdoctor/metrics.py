"""Metrics that answer "did we surface the evidence", not "does the answer read well".

Every metric here is defined against gold *spans*, so a retriever cannot win by
returning a chunk from the right document that happens to be the wrong paragraph.
That failure mode is extremely common and invisible to document-level recall.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

from .types import Chunk, Hit, Span

INF = float("inf")


def covered_spans(hits: Sequence[Hit], gold: Sequence[Span], k: Optional[int] = None) -> List[int]:
    """Indices of gold spans fully contained in at least one retrieved chunk."""
    pool = hits if k is None else hits[:k]
    return covered_spans_of([h.chunk.span for h in pool], gold)


def covered_spans_of(spans: Sequence[Span], gold: Sequence[Span]) -> List[int]:
    out = []
    for i, span in enumerate(gold):
        if span.length == 0:
            continue
        if any(s.contains(span) for s in spans):
            out.append(i)
    return out


def coverage_at_k(hits: Sequence[Hit], gold: Sequence[Span], k: int) -> float:
    """Fraction of gold spans fully visible to the reader within top-k."""
    return coverage_of_spans([h.chunk.span for h in hits[:k]], gold)


def coverage_of_spans(spans: Sequence[Span], gold: Sequence[Span]) -> float:
    if not gold or not spans:
        return 0.0
    return len(covered_spans_of(spans, gold)) / len(gold)


def partial_coverage_at_k(hits: Sequence[Hit], gold: Sequence[Span], k: int) -> float:
    """Soft version: mean of the best overlap ratio per span. Diagnoses near-misses."""
    if not gold or k <= 0:
        return 0.0
    total = 0.0
    for span in gold:
        best = max((h.chunk.overlap_with(span) for h in hits[:k]), default=0.0)
        total += min(1.0, best)
    return total / len(gold)


def hit_at_k(hits: Sequence[Hit], gold: Sequence[Span], k: int) -> bool:
    return bool(covered_spans(hits, gold, k))


def first_cover_rank(hits: Sequence[Hit], gold: Sequence[Span]) -> Optional[int]:
    """Smallest rank whose chunk fully covers at least one gold span."""
    return first_cover_rank_of([h.chunk.span for h in hits], gold)


def first_cover_rank_of(spans: Sequence[Span], gold: Sequence[Span]) -> Optional[int]:
    for i, sp in enumerate(spans, start=1):
        if any(sp.contains(s) for s in gold if s.length):
            return i
    return None


def all_cover_rank(hits: Sequence[Hit], gold: Sequence[Span]) -> Optional[int]:
    """Smallest k (in ranks) at which *all* gold spans are covered. None if never."""
    return all_cover_rank_of([h.chunk.span for h in hits], gold)


def all_cover_rank_of(spans: Sequence[Span], gold: Sequence[Span]) -> Optional[int]:
    need = {i for i, s in enumerate(gold) if s.length}
    if not need:
        return None
    seen = set()
    for i, sp in enumerate(spans, start=1):
        for j in need - seen:
            if sp.contains(gold[j]):
                seen.add(j)
        if seen >= need:
            return i
    return None


def mrr(hits: Sequence[Hit], gold: Sequence[Span]) -> float:
    rank = first_cover_rank(hits, gold)
    return 0.0 if rank is None else 1.0 / rank


def dcg(gains: Sequence[float]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(hits: Sequence[Hit], gold: Sequence[Span], k: int) -> float:
    """Graded nDCG: gain of a chunk = sum of overlap ratios with gold spans."""
    return ndcg_of_spans([h.chunk.span for h in hits[:k]], gold)


def ndcg_of_spans(spans: Sequence[Span], gold: Sequence[Span]) -> float:
    if not gold or not spans:
        return 0.0
    gains = []
    for sp in spans:
        g = min(1.0, sum(sp.overlaps(s) / max(1, s.length) for s in gold))
        gains.append(g)
    actual = dcg(gains)
    ideal_gains = [1.0] * len([s for s in gold if s.length])
    ideal = dcg(sorted(ideal_gains, reverse=True))
    if ideal <= 0:
        return 0.0
    return min(1.0, actual / ideal)


def context_chars(hits: Sequence[Hit], k: int) -> int:
    return sum(h.chunk.n_chars for h in hits[:k])


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 7,
) -> Tuple[float, float]:
    """Percentile bootstrap CI of the mean. Deterministic for a fixed seed."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        means.append(sum(rng.choice(values) for _ in range(n)) / n)
    means.sort()
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return (lo, hi)


def paired_delta(
    a: Sequence[float], b: Sequence[float], n_boot: int = 4000, seed: int = 11
) -> Dict[str, float]:
    """Bootstrap the mean of per-item deltas (b - a).

    Returns the point estimate, a 95% CI, and ``p_better`` — the share of
    resamples where b beats a. ``p_better`` is *not* a p-value; it is the
    probability that the improvement holds up under resampling, and it is
    reported in the article with exactly that wording.
    """
    if len(a) != len(b):
        raise ValueError("paired samples must have equal length")
    if not a:
        return {"delta": 0.0, "lo": 0.0, "hi": 0.0, "p_better": 0.0}
    deltas = [y - x for x, y in zip(a, b)]
    point = mean(deltas)
    rng = random.Random(seed)
    n = len(deltas)
    boots = []
    for _ in range(n_boot):
        s = sum(rng.choice(deltas) for _ in range(n))
        boots.append(s / n)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[min(n_boot - 1, int(0.975 * n_boot))]
    p_better = sum(1 for d in boots if d > 0) / n_boot
    return {"delta": point, "lo": lo, "hi": hi, "p_better": p_better}


def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided binomial p-value for paired pass/fail outcomes."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)
