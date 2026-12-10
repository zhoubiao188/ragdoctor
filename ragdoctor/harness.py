"""Run a golden set through a pipeline and keep enough detail to explain it later."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .diagnose import (
    COVERED,
    CoverageMap,
    Diagnosis,
    FAILURE_ORDER,
    ceiling,
    diagnose,
    flag_counts,
    taxonomy,
)
from .metrics import (
    all_cover_rank,
    bootstrap_ci,
    context_chars,
    coverage_at_k,
    coverage_of_spans,
    mean,
    mrr,
    ndcg_at_k,
    ndcg_of_spans,
    paired_delta,
    partial_coverage_at_k,
    sign_test,
)
from .retrieve import Pipeline, PipelineConfig
from .types import Doc, Hit, ItemRecord, QAItem


@dataclass
class RunResult:
    config: PipelineConfig
    records: List[ItemRecord]
    diags: List[Diagnosis]
    ceiling: float
    n_chunks: int
    chunk_chars: float

    # -- aggregates -------------------------------------------------------
    @property
    def n(self) -> int:
        return len(self.records)

    @property
    def coverage(self) -> float:
        return mean([r.coverage for r in self.records])

    @property
    def ndcg(self) -> float:
        return mean([r.ndcg for r in self.records])

    @property
    def mrr(self) -> float:
        return mean([1.0 / r.best_rank if r.best_rank else 0.0 for r in self.records])

    @property
    def all_at_k(self) -> float:
        """Share of queries whose top-k covers every gold span."""
        return mean([1.0 if r.coverage >= 1.0 - 1e-12 else 0.0 for r in self.records])

    @property
    def first_at_k(self) -> float:
        """Share of queries whose rank-1 chunk covers every gold span."""
        return mean([1.0 if r.failure == "HIT_FIRST" else 0.0 for r in self.records])

    @property
    def pass_rate(self) -> float:
        return mean([1.0 if r.passed else 0.0 for r in self.records])

    @property
    def cost(self) -> float:
        return mean([r.context_chars for r in self.records])

    @property
    def efficiency(self) -> float:
        """How much of the achievable ceiling the ranking actually converted."""
        return self.coverage / self.ceiling if self.ceiling else 0.0

    def counts(self) -> Dict[str, int]:
        return taxonomy(self.diags)

    def flags(self) -> Dict[str, int]:
        return flag_counts(self.diags)

    def vector(self, name: str) -> List[float]:
        if name == "coverage":
            return [r.coverage for r in self.records]
        if name == "ndcg":
            return [r.ndcg for r in self.records]
        if name == "pass":
            return [1.0 if r.passed else 0.0 for r in self.records]
        if name == "first":
            return [1.0 if r.failure == "HIT_FIRST" else 0.0 for r in self.records]
        if name == "cost":
            return [float(r.context_chars) for r in self.records]
        raise ValueError(f"unknown vector: {name}")

    def failures(self, kinds: Optional[Sequence[str]] = None) -> List[Diagnosis]:
        kinds = kinds or [k for k in FAILURE_ORDER if k not in COVERED]
        return [d for d in self.diags if d.failure in kinds]

    def ci(self, name: str = "coverage") -> Tuple[float, float]:
        return bootstrap_ci(self.vector(name))


def run(
    docs: Sequence[Doc],
    items: Sequence[QAItem],
    config: PipelineConfig,
) -> RunResult:
    pipeline = Pipeline(docs, config)
    cov = CoverageMap(pipeline.chunks)
    records: List[ItemRecord] = []
    diags: List[Diagnosis] = []
    for item in items:
        hits = pipeline.search(item.question)
        eff = [pipeline.expanded_span(h.chunk) for h in hits]
        d = diagnose(item, hits, cov, config.top_k, spans=eff)
        diags.append(d)
        window = eff[: config.top_k]
        records.append(
            ItemRecord(
                qid=item.qid,
                hits=tuple(hits),
                best_rank=d.rank_of_best,
                coverage=coverage_of_spans(window, item.gold),
                ndcg=ndcg_of_spans(window, item.gold),
                context_chars=sum(sp.length for sp in window),
                failure=d.failure,
                flags=d.flags,
            )
        )
    return RunResult(
        config=config,
        records=records,
        diags=diags,
        ceiling=ceiling(items, cov),
        n_chunks=len(pipeline.chunks),
        chunk_chars=mean([c.n_chars for c in pipeline.chunks]),
    )


def recall_curve(
    docs: Sequence[Doc], items: Sequence[QAItem], config: PipelineConfig, ks: Sequence[int]
) -> Dict[int, float]:
    """Coverage as a function of k. Cheap: one search per query at max(ks)."""
    top = max(ks)
    pipeline = Pipeline(docs, config.with_(top_k=top))
    out: Dict[int, float] = {}
    for k in ks:
        vals = [coverage_at_k(pipeline.search(it.question), it.gold, k) for it in items]
        out[k] = mean(vals)
    return out


@dataclass
class Comparison:
    base: RunResult
    cand: RunResult
    deltas: Dict[str, Dict[str, float]]
    wins: int
    losses: int
    ties: int
    p_sign: float

    @property
    def net(self) -> int:
        return self.wins - self.losses


def compare(base: RunResult, cand: RunResult, metric: str = "coverage") -> Comparison:
    if [r.qid for r in base.records] != [r.qid for r in cand.records]:
        raise ValueError("the two runs must cover the same queries in the same order")
    a = base.vector(metric)
    b = cand.vector(metric)
    wins = losses = ties = 0
    for x, y in zip(a, b):
        if y > x + 1e-12:
            wins += 1
        elif y < x - 1e-12:
            losses += 1
        else:
            ties += 1
    pa, pb = base.vector("pass"), cand.vector("pass")
    pw = sum(1 for x, y in zip(pa, pb) if y > x)
    pl = sum(1 for x, y in zip(pa, pb) if y < x)
    return Comparison(
        base=base,
        cand=cand,
        deltas={
            "coverage": paired_delta(a, b),
            "ndcg": paired_delta(base.vector("ndcg"), cand.vector("ndcg")),
            "pass": paired_delta(pa, pb),
            "first": paired_delta(base.vector("first"), cand.vector("first")),
        },
        wins=wins,
        losses=losses,
        ties=ties,
        p_sign=sign_test(pw, pl),
    )
