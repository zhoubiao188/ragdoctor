"""Failure attribution: each class must be reachable and distinguishable."""

import pytest

from ragdoctor.diagnose import (
    ABSENT,
    COVERED,
    FAILURE_ORDER,
    FAILURE_ZH,
    HIT_FIRST,
    HIT_LATE,
    MISS,
    SPLIT,
    CoverageMap,
    ceiling,
    diagnose,
    flag_counts,
    taxonomy,
)
from ragdoctor.types import Chunk, Hit, QAItem, Span

TEXT = (
    "第一句关于库存不足的处理。"
    "第二句关于支付回调的重试次数。"
    "第三句关于退款到账的时效问题，这一段写得比较长，用来模拟真实文档里的证据段落。"
)
GOLD = Span("d", TEXT.index("第二句"), TEXT.index("第二句") + 22)


def C(start, end, doc="d", cid=None):
    return Chunk(cid or f"c{start}", doc, TEXT[start:end], start, end, "h")


def H(rank, chunk_obj):
    return Hit(chunk_obj, rank, 1.0 / rank)


def item(gold=(GOLD,), qid="q"):
    return QAItem(qid=qid, question="支付回调重试几次", gold=gold)


def test_coverage_map_groups_by_doc():
    cm = CoverageMap([C(0, 10), C(20, 40, doc="e")])
    assert set(cm.by_doc) == {"d", "e"}


def test_coverage_map_covering_finds_full_containment():
    cm = CoverageMap([C(0, 40)])
    assert len(cm.covering(GOLD)) == 1


def test_coverage_map_covering_empty_when_cut():
    cm = CoverageMap([C(0, GOLD.start + 5), C(GOLD.start + 5, 60)])
    assert cm.covering(GOLD) == []


def test_coverage_map_union_covers_detects_adjacent_pieces():
    cm = CoverageMap([C(0, GOLD.start + 5), C(GOLD.start + 5, 60)])
    assert cm.union_covers(GOLD)


def test_coverage_map_union_false_on_gap():
    cm = CoverageMap([C(0, GOLD.start + 2), C(GOLD.start + 9, 60)])
    assert not cm.union_covers(GOLD)


def test_coverage_map_union_false_without_overlap():
    cm = CoverageMap([C(0, 3)])
    assert not cm.union_covers(GOLD)


def test_coverage_map_best_overlap():
    cm = CoverageMap([C(0, GOLD.start + 5)])
    assert 0 < cm.best_overlap(GOLD) < 1


def test_coverage_map_best_overlap_zero_for_empty_doc():
    cm = CoverageMap([C(0, 10, doc="z")])
    assert cm.best_overlap(GOLD) == 0.0


def test_index_ceiling_true_when_covered():
    cm = CoverageMap([C(0, 60)])
    assert cm.index_ceiling(item())


def test_index_ceiling_false_when_cut():
    cm = CoverageMap([C(0, GOLD.start + 5)])
    assert not cm.index_ceiling(item())


def test_diagnose_hit_first():
    cm = CoverageMap([C(0, 60)])
    d = diagnose(item(), [H(1, C(0, 60))], cm, 3)
    assert d.failure == HIT_FIRST
    assert d.covered and d.first
    assert d.k_needed == 1


def test_diagnose_hit_late_when_buried():
    cm = CoverageMap([C(0, 60), C(0, 5, cid="junk")])
    hits = [H(1, C(0, 5, cid="junk")), H(2, C(0, 60))]
    d = diagnose(item(), hits, cm, 3)
    assert d.failure == HIT_LATE
    assert d.rank_of_best == 2
    assert d.covered and not d.first


def test_diagnose_miss_when_outside_window():
    cm = CoverageMap([C(0, 60), C(0, 5, cid="junk")])
    hits = [H(1, C(0, 5, cid="junk"))]
    d = diagnose(item(), hits, cm, 3)
    assert d.failure == MISS
    assert not d.covered


def test_diagnose_split_when_boundary_cuts_evidence():
    cut = GOLD.start + 5
    cm = CoverageMap([C(0, cut), C(cut, 60)])
    d = diagnose(item(), [H(1, C(0, cut)), H(2, C(cut, 60))], cm, 3)
    assert d.failure == SPLIT
    assert "切断" in d.detail


def test_diagnose_absent_when_doc_missing():
    cm = CoverageMap([C(0, 10, doc="other")])
    d = diagnose(item(), [H(1, C(0, 10, doc="other"))], cm, 3)
    assert d.failure == ABSENT


def test_diagnose_empty_hits():
    cm = CoverageMap([C(0, 60)])
    d = diagnose(item(), [], cm, 3)
    assert d.failure == MISS
    assert "EMPTY" in d.flags


def test_diagnose_expanded_spans_can_pass():
    """Small-to-big: the raw chunk misses, the +/-1 window covers it."""
    cm = CoverageMap([C(0, 60)])
    narrow = C(0, GOLD.start + 2, cid="narrow")
    d_raw = diagnose(item(), [H(1, narrow)], cm, 3)
    d_win = diagnose(item(), [H(1, narrow)], cm, 3, spans=[Span("d", 0, 60)])
    assert d_raw.failure != HIT_FIRST
    assert d_win.failure == HIT_FIRST


def test_flag_lexical_gap():
    q = QAItem("q", "钱什么时候退回来呀", (Span("d", 0, 5),))
    cm = CoverageMap([C(0, 60)])
    d = diagnose(q, [H(1, C(0, 60))], cm, 3)
    assert "LEXICAL_GAP" in d.flags


def test_flag_crowding():
    cm = CoverageMap([C(0, 60)])
    junk = [H(i, C(0, 5, doc="junk", cid=f"j{i}")) for i in range(1, 4)]
    d = diagnose(item(), junk, cm, 3)
    assert "CROWDING" in d.flags


def test_flag_clipped_when_half_visible():
    cm = CoverageMap([C(0, GOLD.start + 12)])
    d = diagnose(item(), [H(1, C(0, GOLD.start + 12))], cm, 3)
    assert "CLIPPED" in d.flags


def test_flag_unretrievable():
    cut = GOLD.start + 5
    cm = CoverageMap([C(0, cut)])
    d = diagnose(item(), [H(1, C(0, cut))], cm, 3)
    assert "UNRETRIEVABLE" in d.flags


def test_flag_short_query():
    q = QAItem("q", "退款", (Span("d", 0, 5),))
    cm = CoverageMap([C(0, 60)])
    d = diagnose(q, [H(1, C(0, 60))], cm, 3)
    assert "SHORT_QUERY" in d.flags


def test_taxonomy_counts_all_classes():
    cm = CoverageMap([C(0, 60)])
    ds = [
        diagnose(item(), [H(1, C(0, 60))], cm, 3),
        diagnose(item(), [], cm, 3),
    ]
    counts = taxonomy(ds)
    assert set(counts) == set(FAILURE_ORDER)
    assert sum(counts.values()) == 2


def test_flag_counts_sorted_desc():
    cm = CoverageMap([C(0, 60)])
    q = QAItem("q", "退款", (Span("d", 0, 5),))
    ds = [diagnose(q, [H(1, C(0, 60))], cm, 3)]
    fc = flag_counts(ds)
    assert list(fc.values()) == sorted(fc.values(), reverse=True)


def test_ceiling_all_reachable():
    cm = CoverageMap([C(0, 60)])
    assert ceiling([item()], cm) == 1.0


def test_ceiling_none_reachable():
    cm = CoverageMap([C(0, 3)])
    assert ceiling([item()], cm) == 0.0


def test_ceiling_empty_items():
    assert ceiling([], CoverageMap([])) == 0.0


def test_covered_tuple_matches_documented_classes():
    assert COVERED == (HIT_FIRST, HIT_LATE)


def test_failure_zh_covers_every_class():
    assert set(FAILURE_ZH) == set(FAILURE_ORDER)


def test_gold_item_requires_span():
    with pytest.raises(ValueError):
        QAItem("q", "?", ())


def test_gold_item_rejects_too_many_docs():
    spans = tuple(Span(f"d{i}", 0, 1) for i in range(4))
    with pytest.raises(ValueError):
        QAItem("q", "?", spans)


@pytest.mark.parametrize("k", [1, 2, 3, 5])
def test_hit_late_respects_k(k):
    cm = CoverageMap([C(0, 60), C(0, 5, cid="junk")])
    hits = [H(1, C(0, 5, cid="junk")), H(2, C(0, 60))]
    d = diagnose(item(), hits, cm, k)
    assert d.failure == (HIT_LATE if k >= 2 else MISS)


@pytest.mark.parametrize("qid", ["q1", "q2", "q3"])
def test_diagnosis_carries_qid(qid):
    cm = CoverageMap([C(0, 60)])
    assert diagnose(item(qid=qid), [H(1, C(0, 60))], cm, 3).qid == qid


def test_simple_mode_constant_is_gone():
    """'PASS' used to mean two different things; make sure the ambiguity is gone."""
    import ragdoctor.diagnose as dg

    assert not hasattr(dg, "PASS")
