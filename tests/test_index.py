"""BM25 / hashed vectors / brute-force store."""

import math

import pytest

from ragdoctor.index import BM25, HashingEmbedder, VectorStore, cosine
from ragdoctor.text import tokenize


def _bm25(corpus):
    idx = BM25()
    for key, text in corpus.items():
        idx.add(key, tokenize(text))
    return idx.build()


CORPUS = {
    "a": "退款 到账 时效 微信 支付宝",
    "b": "支付 回调 重试 死信 队列",
    "c": "库存 不足 可售 数量",
}


def test_bm25_size():
    assert _bm25(CORPUS).size == 3


def test_bm25_ranks_matching_doc_first():
    scores = _bm25(CORPUS).score(tokenize("退款 到账"))
    assert max(scores, key=scores.get) == "a"


def test_bm25_returns_empty_for_unknown_terms():
    assert _bm25(CORPUS).score(tokenize("zzz")) == {}


def test_bm25_empty_query_returns_empty():
    assert _bm25(CORPUS).score([]) == {}


def test_bm25_idf_lower_for_common_terms():
    idx = _bm25({"a": "退款", "b": "退款", "c": "对账"})
    assert idx.idf("退款") < idx.idf("对账")


def test_bm25_idf_is_positive():
    idx = _bm25(CORPUS)
    assert idx.idf("退款") > 0


def test_bm25_duplicate_key_raises():
    idx = BM25()
    idx.add("a", ["x"])
    with pytest.raises(ValueError):
        idx.add("a", ["y"])


def test_bm25_add_after_build_raises():
    idx = _bm25(CORPUS)
    with pytest.raises(RuntimeError):
        idx.add("d", ["z"])


def test_bm25_score_before_build_raises():
    idx = BM25()
    idx.add("a", ["x"])
    with pytest.raises(RuntimeError):
        idx.score(["x"])


def test_bm25_bad_k1():
    with pytest.raises(ValueError):
        BM25(k1=0)


def test_bm25_bad_b():
    with pytest.raises(ValueError):
        BM25(b=1.5)


def test_bm25_length_normalisation_favours_short_doc():
    idx = _bm25({"short": "退款 到账", "long": "退款 到账 " + "无关 内容 " * 40})
    scores = idx.score(tokenize("退款 到账"))
    assert scores["short"] > scores["long"]


def test_bm25_scores_are_finite():
    for v in _bm25(CORPUS).score(tokenize("退款 库存")).values():
        assert math.isfinite(v)


def test_embedder_dim():
    e = HashingEmbedder(dim=64)
    e.fit([["a"], ["b"]])
    assert len(e.encode(["a"])) == 64


def test_embedder_bad_dim():
    with pytest.raises(ValueError):
        HashingEmbedder(dim=0)


def test_embedder_output_is_normalised():
    e = HashingEmbedder(dim=32)
    e.fit([tokenize("退款 到账")])
    v = e.encode(tokenize("退款 到账"))
    assert math.isclose(math.sqrt(sum(x * x for x in v)), 1.0, rel_tol=1e-9)


def test_embedder_empty_tokens_zero_vector():
    e = HashingEmbedder(dim=16)
    e.fit([["a"]])
    assert all(x == 0.0 for x in e.encode([]))


def test_embedder_self_similarity_is_one():
    e = HashingEmbedder(dim=64)
    e.fit([tokenize("退款 到账 时效")])
    v = e.encode(tokenize("退款 到账 时效"))
    assert cosine(v, v) == pytest.approx(1.0)


def test_embedder_is_deterministic_across_instances():
    a, b = HashingEmbedder(dim=64), HashingEmbedder(dim=64)
    for e in (a, b):
        e.fit([tokenize("库存 不足")])
    assert a.encode(tokenize("库存")) == b.encode(tokenize("库存"))


def test_embedder_unseen_token_still_encodes():
    e = HashingEmbedder(dim=32)
    e.fit([["a"]])
    assert any(x != 0 for x in e.encode(["totally_new"]))


def test_cosine_dimension_mismatch():
    with pytest.raises(ValueError):
        cosine([1.0], [1.0, 2.0])


def test_vector_store_ranks_exact_match_first():
    store = VectorStore(HashingEmbedder(dim=128))
    store.fit(["a", "b"], ["退款 到账 时效", "支付 回调 重试"])
    hits = store.search("退款 到账 时效", top_n=2)
    assert hits[0][0] == "a"


def test_vector_store_respects_top_n():
    store = VectorStore(HashingEmbedder(dim=64))
    store.fit(["a", "b", "c"], ["退款", "支付", "库存"])
    assert len(store.search("退款", top_n=1)) == 1


def test_vector_store_drops_non_positive_scores():
    store = VectorStore(HashingEmbedder(dim=64))
    store.fit(["a"], ["退款"])
    assert store.search("完全无关的词汇组合", top_n=5) == []


def test_vector_store_vector_roundtrip():
    store = VectorStore(HashingEmbedder(dim=16))
    store.fit(["a"], ["退款"])
    assert store.vector("a") == store._vecs[0]


def test_vector_store_missing_key_raises():
    store = VectorStore(HashingEmbedder(dim=16))
    store.fit(["a"], ["退款"])
    with pytest.raises(ValueError):
        store.vector("nope")
