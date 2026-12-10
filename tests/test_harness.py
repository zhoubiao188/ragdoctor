"""Harness + fixtures + report: the parts the article quotes."""

import pytest

import ragdoctor as rd
from ragdoctor.diagnose import FAILURE_ORDER
from ragdoctor.fixtures import docs as demo_docs
from ragdoctor.fixtures import golden_set
from ragdoctor.harness import compare, recall_curve, run
from ragdoctor.report import (
    comparison_table,
    curve_table,
    explain_table,
    failure_list,
    flag_table,
    md_table,
    pct,
    summary_table,
    taxonomy_table,
)
from ragdoctor.retrieve import PipelineConfig

BASE = PipelineConfig(chunker="heading", chunk_size=240, retriever="bm25", top_k=3)


@pytest.fixture(scope="module")
def base_run():
    docs, items = golden_set()
    return run(docs, items, BASE), items


# -- fixtures integrity ---------------------------------------------------
def test_golden_set_sizes():
    docs, items = golden_set()
    assert len(docs) == 12
    assert len(items) == 29


def test_qids_unique():
    _, items = golden_set()
    assert len({i.qid for i in items}) == len(items)


def test_every_gold_span_has_text():
    _, items = golden_set()
    for it in items:
        for s in it.gold:
            assert s.length > 0


def test_every_gold_span_is_inside_its_doc():
    docs = {d.doc_id: d for d in demo_docs()}
    _, items = golden_set()
    for it in items:
        for s in it.gold:
            assert 0 <= s.start < s.end <= len(docs[s.doc_id].text)


def test_all_docs_are_reachable_by_some_query():
    _, items = golden_set()
    referenced = {s.doc_id for it in items for s in it.gold}
    assert referenced == {d.doc_id for d in demo_docs()}


def test_gold_spans_are_unique_per_query():
    _, items = golden_set()
    for it in items:
        keys = {(s.doc_id, s.start, s.end) for s in it.gold}
        assert len(keys) == len(it.gold)


def test_questions_are_unique():
    _, items = golden_set()
    assert len({i.question for i in items}) == len(items)


def test_every_item_has_answer():
    _, items = golden_set()
    assert all(i.answer for i in items)


def test_tags_present():
    _, items = golden_set()
    assert all(i.tags for i in items)


def test_long_evidence_queries_exist():
    _, items = golden_set()
    long_ones = [i for i in items if max(s.length for s in i.gold) >= 60]
    assert len(long_ones) >= 4


def test_cross_document_queries_exist():
    _, items = golden_set()
    multi = [i for i in items if len({s.doc_id for s in i.gold}) > 1]
    assert multi


# -- run results ----------------------------------------------------------
def test_run_covers_every_item(base_run):
    r, items = base_run
    assert len(r.records) == len(items)


def test_run_is_deterministic():
    docs, items = golden_set()
    a = run(docs, items, BASE)
    b = run(docs, items, BASE)
    assert a.vector("coverage") == b.vector("coverage")
    assert a.counts() == b.counts()


def test_coverage_between_zero_and_one(base_run):
    r, _ = base_run
    assert 0.0 <= r.coverage <= 1.0


def test_cost_is_positive(base_run):
    r, _ = base_run
    assert r.cost > 0


def test_ceiling_never_below_coverage(base_run):
    r, _ = base_run
    assert r.ceiling + 1e-9 >= r.coverage


def test_efficiency_formula(base_run):
    r, _ = base_run
    assert r.efficiency == pytest.approx(r.coverage / r.ceiling)


def test_taxonomy_sums_to_n(base_run):
    r, _ = base_run
    assert sum(r.counts().values()) == r.n


def test_taxonomy_keys(base_run):
    r, _ = base_run
    assert set(r.counts()) == set(FAILURE_ORDER)


def test_records_have_valid_chars(base_run):
    r, _ = base_run
    assert all(rec.context_chars > 0 for rec in r.records)


def test_ci_contains_point_estimate(base_run):
    r, _ = base_run
    lo, hi = r.ci("coverage")
    assert lo - 1e-9 <= r.coverage <= hi + 1e-9


def test_unknown_vector_raises(base_run):
    r, _ = base_run
    with pytest.raises(ValueError):
        r.vector("nope")


def test_failures_excludes_covered(base_run):
    r, _ = base_run
    assert all(d.failure in ("SPLIT", "ABSENT", "MISS") for d in r.failures())


def test_failure_filter_respected(base_run):
    r, _ = base_run
    only_miss = r.failures(["MISS"])
    assert all(d.failure == "MISS" for d in only_miss)


# -- comparison -----------------------------------------------------------
def test_compare_same_config_is_zero(base_run):
    r, _ = base_run
    c = compare(r, r)
    assert c.wins == c.losses == 0
    assert c.deltas["coverage"]["delta"] == 0.0


def test_compare_detects_gain():
    docs, items = golden_set()
    base = run(docs, items, BASE)
    cand = run(docs, items, BASE.with_(rewrite=True, expand=1))
    c = compare(base, cand)
    assert c.deltas["coverage"]["delta"] > 0
    assert c.wins >= 1


def test_compare_requires_same_queries():
    docs, items = golden_set()
    a = run(docs, items, BASE)
    b = run(docs, items[:5], BASE)
    with pytest.raises(ValueError):
        compare(a, b)


def test_compare_sign_test_in_range():
    docs, items = golden_set()
    base = run(docs, items, BASE)
    cand = run(docs, items, BASE.with_(rewrite=True))
    assert 0.0 <= compare(base, cand).p_sign <= 1.0


# -- recall curve --------------------------------------------------------
def test_curve_is_monotonic():
    docs, items = golden_set()
    curve = recall_curve(docs, items, BASE, [1, 2, 3, 5])
    ks = sorted(curve)
    for a, b in zip(ks, ks[1:]):
        assert curve[b] >= curve[a] - 1e-9


def test_curve_bounded():
    docs, items = golden_set()
    for v in recall_curve(docs, items, BASE, [1, 3]).values():
        assert 0.0 <= v <= 1.0


# -- report rendering ----------------------------------------------------
def test_md_table_shape():
    out = md_table(["a", "b"], [[1, 2], [3, 4]])
    lines = out.splitlines()
    assert lines[0].startswith("| a |")
    assert set(lines[1].replace("|", "")) <= set("-")
    assert len(lines) == 4


def test_pct_formatting():
    assert pct(0.1234) == "12.3%"
    assert pct(1.0, 0) == "100%"


def test_summary_table_lists_all_runs(base_run):
    r, _ = base_run
    out = summary_table([r])
    assert r.config.name in out
    assert "天花板" in out


def test_taxonomy_table_has_every_class(base_run):
    r, _ = base_run
    out = taxonomy_table(r)
    for k in FAILURE_ORDER:
        assert k in out


def test_flag_table_is_a_table(base_run):
    r, _ = base_run
    assert flag_table(r).startswith("|")


def test_curve_table_headers():
    out = curve_table({1: 0.5, 3: 0.9})
    assert "| 1 |" in out and "| 3 |" in out


def test_comparison_table_has_three_metrics():
    docs, items = golden_set()
    base = run(docs, items, BASE)
    cand = run(docs, items, BASE.with_(expand=1))
    out = comparison_table(compare(base, cand))
    assert "证据覆盖" in out and "首位命中" in out and "窗口内可用" in out


def test_failure_list_renders(base_run):
    r, items = base_run
    out = failure_list(r, items)
    assert out.startswith("|") or out.startswith("（")


def test_explain_table_renders():
    docs, _ = golden_set()
    p = rd.Pipeline(docs, BASE)
    out = explain_table(p.explain("退款手续费", top_n=2))
    assert out.count("\n") == 3


def test_cli_tests_command_passes():
    from ragdoctor.cli import main

    assert main(["tests"]) == 0


def test_version_exposed():
    assert rd.__version__ == "1.0.0"
