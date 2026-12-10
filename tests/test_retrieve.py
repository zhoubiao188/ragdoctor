"""Pipeline plumbing: fusion, window expansion, query rewriting, diversity."""

import pytest

from ragdoctor.fixtures import docs as demo_docs
from ragdoctor.glossary import DEFAULT_GLOSSARY, expand, strip_noise
from ragdoctor.retrieve import Pipeline, PipelineConfig
from ragdoctor.types import Doc

DOCS = demo_docs()


def pipe(**kw):
    return Pipeline(DOCS, PipelineConfig(**kw))


def test_search_returns_top_k():
    p = pipe(chunker="heading", chunk_size=240, top_k=3)
    assert len(p.search("退款到账时效")) == 3


def test_ranks_are_sequential():
    p = pipe(chunker="heading", chunk_size=240, top_k=4)
    assert [h.rank for h in p.search("退款到账时效")] == [1, 2, 3, 4]


def test_hits_are_unique_chunks():
    p = pipe(chunker="heading", chunk_size=240, top_k=5)
    ids = [h.chunk.chunk_id for h in p.search("支付回调重试")]
    assert len(ids) == len(set(ids))


def test_search_is_deterministic():
    p = pipe(chunker="heading", chunk_size=240, top_k=3)
    a = [h.chunk.chunk_id for h in p.search("库存不足")]
    b = [h.chunk.chunk_id for h in p.search("库存不足")]
    assert a == b


def test_bm25_only_hits_carry_source():
    p = pipe(retriever="bm25", chunker="heading", chunk_size=240)
    assert all(h.source == "bm25" for h in p.search("退款"))


def test_dense_only_hits_carry_source():
    p = pipe(retriever="dense", chunker="heading", chunk_size=240)
    assert all(h.source == "dense" for h in p.search("退款"))


def test_hybrid_is_union_of_views():
    p = pipe(retriever="hybrid", chunker="heading", chunk_size=240)
    lex = {cid for cid, _ in p.lexical_ranks("退款到账")}
    den = {cid for cid, _ in p.dense_ranks("退款到账")}
    for h in p.search("退款到账"):
        assert h.chunk.chunk_id in lex | den


def test_bm25_finds_exact_code():
    p = pipe(retriever="bm25", chunker="heading", chunk_size=240)
    top = p.search("40302 库存不足")[0].chunk
    assert "40302" in top.text


def test_empty_corpus_raises():
    with pytest.raises(ValueError):
        Pipeline([], PipelineConfig())


def test_unknown_retriever_raises():
    p = pipe(chunker="heading", chunk_size=240)
    p.config = p.config.with_(retriever="magic")
    with pytest.raises(ValueError):
        p.search("退款")


def test_unknown_rerank_raises():
    p = pipe(chunker="heading", chunk_size=240, rerank="magic")
    with pytest.raises(ValueError):
        p.search("退款")


def test_expand_zero_returns_chunk_span():
    p = pipe(chunker="heading", chunk_size=240)
    for c in p.chunks[:5]:
        assert p.expanded_span(c) == c.span


def test_expand_one_widens_window():
    p = pipe(chunker="heading", chunk_size=240, expand=1)
    for c in p.chunks:
        span = p.expanded_span(c)
        assert span.start <= c.start and span.end >= c.end
        assert span.start == c.start or span.start >= 0


def test_expand_clamps_at_document_bounds():
    p = pipe(chunker="heading", chunk_size=240, expand=5)
    for c in p.chunks:
        span = p.expanded_span(c)
        assert 0 <= span.start < span.end


def test_expand_never_crosses_documents():
    p = pipe(chunker="heading", chunk_size=240, expand=3)
    for c in p.chunks:
        span = p.expanded_span(c)
        assert span.doc_id == c.doc_id


def test_expand_monotonic_in_characters():
    p0 = pipe(chunker="heading", chunk_size=240, expand=0)
    p1 = pipe(chunker="heading", chunk_size=240, expand=1)
    s0 = sum(p0.expanded_span(c).length for c in p0.chunks[:10])
    s1 = sum(p1.expanded_span(c).length for c in p1.chunks[:10])
    assert s1 > s0


def test_glossary_expand_appends_terms():
    out = expand("客户的钱什么时候能退回来")
    assert "退款" in out and "到账" in out


def test_glossary_expand_noop_without_match():
    q = "支付回调签名算法"
    assert expand(q) == q


def test_glossary_expand_empty():
    assert expand("") == ""


def test_strip_noise_removes_filler():
    assert "请问" not in strip_noise("请问退款多久到账")


def test_strip_noise_falls_back_to_original():
    assert strip_noise("请问") == "请问"


def test_effective_query_respects_switch():
    off = pipe(chunker="heading", chunk_size=240)
    on = pipe(chunker="heading", chunk_size=240, rewrite=True)
    q = "客户的钱什么时候能退回来"
    assert off.effective_query(q) == q
    assert on.effective_query(q) != q


def test_rewrite_recovers_synonym_query():
    """Document-level recall is identical here — only the *span* changes.

    Without rewriting, faq-merchant already ranks first, but the chunk that wins
    is the 库存 section. That is why this harness scores spans and not documents.
    """
    from ragdoctor.fixtures import items as demo_items
    from ragdoctor.metrics import coverage_at_k

    q09 = next(it for it in demo_items() if it.qid == "Q09")
    off = pipe(chunker="heading", chunk_size=240, retriever="bm25", top_k=3)
    on = pipe(chunker="heading", chunk_size=240, retriever="bm25", top_k=3, rewrite=True)
    assert "faq-merchant" in {h.chunk.doc_id for h in off.search(q09.question)}
    assert coverage_at_k(off.search(q09.question), q09.gold, 3) == 0.0
    assert coverage_at_k(on.search(q09.question), q09.gold, 3) == 1.0


def test_heading_weight_changes_term_bag():
    thin = pipe(chunker="heading", chunk_size=240, heading_weight=0)
    fat = pipe(chunker="heading", chunk_size=240, heading_weight=2)
    cid = thin.chunks[0].chunk_id
    assert len(fat._tokens[cid]) > len(thin._tokens[cid])


def test_heading_weight_default_is_one():
    p = pipe(chunker="heading", chunk_size=240)
    assert p.config.heading_weight == 1


def test_diversity_returns_k_distinct():
    p = pipe(chunker="heading", chunk_size=240, diversity=0.5, top_k=3)
    hits = p.search("支付回调")
    assert len({h.chunk.chunk_id for h in hits}) == 3


def test_diversity_does_not_exceed_pool():
    p = pipe(chunker="heading", chunk_size=240, diversity=0.9, top_k=3)
    assert len(p.search("退款")) == 3


def test_rerank_runs_end_to_end():
    p = pipe(chunker="heading", chunk_size=240, rerank="coverage", rerank_weight=0.5, top_k=3)
    hits = p.search("退款手续费 银联")
    assert hits[0].rank == 1
    assert len(hits) == 3


def test_explain_fields():
    p = pipe(chunker="heading", chunk_size=240, top_k=3)
    rows = p.explain("退款手续费", top_n=2)
    assert len(rows) == 2
    for r in rows:
        assert set(r) >= {"rank", "chunk_id", "heading", "bm25", "bm25_rank", "dense_rank", "chars"}


def test_explain_rank_order():
    p = pipe(chunker="heading", chunk_size=240, top_k=3)
    assert [r["rank"] for r in p.explain("退款")] == [1, 2, 3]


def test_lexical_ranks_respect_pool():
    p = pipe(chunker="heading", chunk_size=240, pool=5)
    assert len(p.lexical_ranks("退款")) <= 5


def test_config_name_is_descriptive():
    assert "heading240" in pipe(chunker="heading", chunk_size=240).config.name


def test_config_name_marks_features():
    c = PipelineConfig(chunker="heading", chunk_size=240, rewrite=True, expand=1)
    assert "rw" in c.name and "exp1" in c.name


def test_config_immutability():
    c = PipelineConfig(chunker="heading", chunk_size=240)
    c2 = c.with_(top_k=10)
    assert c.top_k == 5 and c2.top_k == 10


def test_chunk_kwargs_per_chunker():
    assert "size" in PipelineConfig(chunker="fixed").chunk_kwargs()
    assert "max_chars" in PipelineConfig(chunker="sentence").chunk_kwargs()
    assert "min_chars" in PipelineConfig(chunker="heading").chunk_kwargs()


@pytest.mark.parametrize("retriever", ["bm25", "dense", "hybrid"])
def test_every_retriever_returns_hits(retriever):
    p = pipe(chunker="heading", chunk_size=240, retriever=retriever)
    assert p.search("退款到账时效")


@pytest.mark.parametrize("k", [1, 2, 3, 5])
def test_arbitrary_k(k):
    p = pipe(chunker="heading", chunk_size=240, top_k=k)
    assert len(p.search("库存")) == k


@pytest.mark.parametrize("chunker,size", [("fixed", 120), ("sentence", 120), ("heading", 240)])
def test_all_chunkers_produce_searchable_index(chunker, size):
    p = pipe(chunker=chunker, chunk_size=size)
    assert len(p.search("支付")) >= 1


def test_default_glossary_is_used_when_none():
    p = Pipeline(DOCS, PipelineConfig(rewrite=True))
    assert p.glossary is DEFAULT_GLOSSARY


def test_custom_glossary_is_respected():
    p = Pipeline(DOCS, PipelineConfig(rewrite=True), glossary={"退款": "REFUND"})
    out = p.effective_query("退款怎么弄")
    assert "REFUND" in out


def test_doc_with_single_chunk_still_works():
    d = Doc("only", "单页", "只有一句话的文档，关于退款。")
    p = Pipeline([d], PipelineConfig(chunker="heading", chunk_size=240, expand=1))
    assert p.search("退款")[0].chunk.doc_id == "only"
