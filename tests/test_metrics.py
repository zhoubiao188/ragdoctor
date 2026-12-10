"""Metrics: span-level coverage, ranking quality, and honest uncertainty."""

import math

import pytest

from ragdoctor.metrics import (
    all_cover_rank,
    all_cover_rank_of,
    bootstrap_ci,
    coverage_at_k,
    coverage_of_spans,
    covered_spans,
    first_cover_rank,
    hit_at_k,
    mean,
    mrr,
    ndcg_at_k,
    paired_delta,
    partial_coverage_at_k,
    sign_test,
)
from ragdoctor.types import Chunk, Hit, Span

DOC_TEXT = "0123456789abcdefghij"
GOLD = Span("d", 5, 10)  # "56789"


def chunk(cid, start, end, doc="d"):
    return Chunk(cid, doc, DOC_TEXT[start:end], start, end, "h")


def hit(rank, start, end, doc="d"):
    return Hit(chunk(f"c{rank}", start, end, doc), rank, 1.0 / rank)


def test_covered_spans_full_containment():
    hits = [hit(1, 0, 10)]
    assert covered_spans(hits, [GOLD]) == [0]


def test_covered_spans_partial_is_not_counted():
    hits = [hit(1, 0, 7)]
    assert covered_spans(hits, [GOLD]) == []


def test_coverage_at_k_respects_k():
    hits = [hit(1, 0, 3), hit(2, 4, 12)]
    assert coverage_at_k(hits, [GOLD], 1) == 0.0
    assert coverage_at_k(hits, [GOLD], 2) == 1.0


def test_coverage_at_zero():
    assert coverage_at_k([hit(1, 0, 20)], [GOLD], 0) == 0.0


def test_coverage_multiple_spans_fractional():
    g2 = Span("d", 12, 15)
    hits = [hit(1, 0, 10)]
    assert coverage_at_k(hits, [GOLD, g2], 1) == 0.5


def test_coverage_of_spans_empty_inputs():
    assert coverage_of_spans([], [GOLD]) == 0.0
    assert coverage_of_spans([Span("d", 0, 20)], []) == 0.0


def test_zero_length_gold_is_ignored():
    assert coverage_of_spans([Span("d", 0, 20)], [Span("d", 3, 3)]) == 0.0


def test_hit_at_k():
    assert hit_at_k([hit(1, 0, 20)], [GOLD], 1)
    assert not hit_at_k([hit(1, 0, 2)], [GOLD], 1)


def test_first_cover_rank_is_one_based():
    hits = [hit(1, 0, 2), hit(2, 0, 12)]
    assert first_cover_rank(hits, [GOLD]) == 2


def test_first_cover_rank_none_when_absent():
    assert first_cover_rank([hit(1, 0, 2)], [GOLD]) is None


def test_all_cover_rank_needs_every_span():
    g2 = Span("d", 15, 20)
    hits = [hit(1, 0, 10), hit(2, 14, 20)]
    assert all_cover_rank(hits, [GOLD, g2]) == 2


def test_all_cover_rank_none_when_unreachable():
    g2 = Span("d", 15, 20)
    assert all_cover_rank([hit(1, 0, 10)], [GOLD, g2]) is None


def test_all_cover_rank_none_for_unreachable_doc():
    """A gold span in a document with no chunks makes full coverage impossible."""
    other = Span("x", 0, 5)
    assert all_cover_rank([hit(1, 0, 20)], [GOLD, other]) is None


def test_all_cover_rank_of_direct_spans():
    spans = [Span("d", 0, 10), Span("d", 0, 20)]
    assert all_cover_rank_of(spans, [GOLD, Span("d", 15, 20)]) == 2


def test_mrr_uses_first_cover_rank():
    hits = [hit(1, 0, 2), hit(2, 0, 12)]
    assert mrr(hits, [GOLD]) == 0.5


def test_mrr_zero_when_missing():
    assert mrr([hit(1, 0, 2)], [GOLD]) == 0.0


def test_ndcg_perfect_when_gold_first():
    assert ndcg_at_k([hit(1, 0, 20)], [GOLD], 1) == pytest.approx(1.0)


def test_ndcg_decreases_with_bad_rank():
    good = ndcg_at_k([hit(1, 0, 20)], [GOLD], 5)
    bad = ndcg_at_k([hit(1, 0, 2), hit(2, 0, 20)], [GOLD], 5)
    assert bad < good


def test_ndcg_bounded():
    for k in (1, 2, 5):
        v = ndcg_at_k([hit(1, 0, 20)], [GOLD], k)
        assert 0.0 <= v <= 1.0


def test_ndcg_zero_for_empty_gold():
    assert ndcg_at_k([hit(1, 0, 20)], [], 3) == 0.0


def test_partial_coverage_is_soft():
    hits = [hit(1, 0, 7)]  # covers 2 of 5 chars
    assert partial_coverage_at_k(hits, [GOLD], 1) == pytest.approx(0.4)


def test_partial_coverage_zero():
    assert partial_coverage_at_k([], [GOLD], 1) == 0.0


def test_mean_empty_is_zero():
    assert mean([]) == 0.0


def test_mean_basic():
    assert mean([1, 2, 3]) == 2


def test_bootstrap_ci_contains_mean():
    vals = [0.0, 1.0] * 10
    lo, hi = bootstrap_ci(vals, n_boot=500)
    assert lo <= mean(vals) <= hi


def test_bootstrap_ci_deterministic():
    vals = [0.1, 0.5, 0.9, 0.3]
    assert bootstrap_ci(vals, n_boot=300) == bootstrap_ci(vals, n_boot=300)


def test_bootstrap_ci_degenerate():
    assert bootstrap_ci([]) == (0.0, 0.0)
    assert bootstrap_ci([0.4] * 5, n_boot=50)[0] == pytest.approx(0.4)


def test_bootstrap_ci_widens_with_variance():
    tight = bootstrap_ci([0.5] * 20, n_boot=400)
    wide = bootstrap_ci([0.0, 1.0] * 10, n_boot=400)
    assert (wide[1] - wide[0]) > (tight[1] - tight[0])


def test_paired_delta_identical_is_zero():
    out = paired_delta([0.2, 0.3], [0.2, 0.3], n_boot=200)
    assert out["delta"] == 0.0
    assert out["p_better"] == 0.0


def test_paired_delta_detects_uniform_gain():
    a = [0.0] * 10
    b = [1.0] * 10
    out = paired_delta(a, b, n_boot=200)
    assert out["delta"] == 1.0
    assert out["p_better"] == 1.0


def test_paired_delta_length_mismatch():
    with pytest.raises(ValueError):
        paired_delta([0.1], [0.1, 0.2])


def test_paired_delta_empty():
    out = paired_delta([], [])
    assert out["delta"] == 0.0


def test_sign_test_all_wins():
    assert sign_test(2, 0) == pytest.approx(0.5)


def test_sign_test_balanced():
    assert sign_test(5, 5) == pytest.approx(1.0)


def test_sign_test_no_discordant_pairs():
    assert sign_test(0, 0) == 1.0


def test_sign_test_is_symmetric():
    assert sign_test(7, 1) == sign_test(1, 7)


def test_sign_test_decreases_with_imbalance():
    assert sign_test(9, 1) < sign_test(6, 2)


def test_span_contains_and_overlaps():
    assert Span("d", 0, 10).contains(Span("d", 2, 5))
    assert not Span("d", 0, 10).contains(Span("e", 2, 5))
    assert Span("d", 0, 10).overlaps(Span("d", 8, 12)) == 2


def test_span_validation():
    with pytest.raises(ValueError):
        Span("d", 5, 1)
    with pytest.raises(ValueError):
        Span("d", -1, 3)


def test_chunk_overlap_ratio():
    c = chunk("x", 0, 10)
    assert c.overlap_with(Span("d", 5, 10)) == 1.0
    assert c.overlap_with(Span("d", 5, 15)) == pytest.approx(0.5)


def test_chunk_n_chars_and_span():
    c = chunk("x", 2, 6)
    assert c.n_chars == 4
    assert c.span == Span("d", 2, 6)


def test_hit_rank_must_be_positive():
    with pytest.raises(ValueError):
        Hit(chunk("x", 0, 3), 0, 1.0)


def test_ndcg_matches_manual_dcg():
    from ragdoctor.metrics import dcg

    assert dcg([1.0, 0.5]) == pytest.approx(1.0 / math.log2(2) + 0.5 / math.log2(3))
