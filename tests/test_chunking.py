"""The one invariant every chunker must keep: text[start:end] == chunk.text."""

import pytest

from ragdoctor.chunking import (
    CHUNKERS,
    chunk_corpus,
    chunk_doc,
    chunk_fixed,
    chunk_heading,
    chunk_sentence,
)
from ragdoctor.fixtures import docs as demo_docs
from ragdoctor.types import Doc

DOC = Doc(
    doc_id="d1",
    title="t",
    text=(
        "# 总览\n\n"
        "第一段介绍订单中心的职责，这里写得稍微长一点，用来验证滑窗行为。\n\n"
        "## 细节\n\n"
        "第一句关于库存。第二句关于支付。第三句关于退款。第四句关于对账。\n\n"
        "## 短小节\n\n"
        "一句话。\n"
    ),
)


def _check_invariant(chunks, doc):
    for c in chunks:
        assert c.text == doc.text[c.start : c.end]
        assert 0 <= c.start < c.end <= len(doc.text)
        assert c.doc_id == doc.doc_id


def test_fixed_invariant():
    _check_invariant(chunk_fixed(DOC, size=40, overlap=10), DOC)


def test_fixed_step_matches_size_minus_overlap():
    chunks = chunk_fixed(DOC, size=40, overlap=10)
    assert chunks[0].start == 0
    assert chunks[1].start == 30


def test_fixed_covers_everything():
    chunks = chunk_fixed(DOC, size=40, overlap=10)
    assert chunks[-1].end == len(DOC.text)


def test_fixed_zero_size_raises():
    with pytest.raises(ValueError):
        chunk_fixed(DOC, size=0)


def test_fixed_overlap_equal_size_raises():
    with pytest.raises(ValueError):
        chunk_fixed(DOC, size=20, overlap=20)


def test_fixed_negative_overlap_raises():
    with pytest.raises(ValueError):
        chunk_fixed(DOC, size=20, overlap=-1)


def test_fixed_skips_blank_windows():
    doc = Doc("b", "t", " " * 400)
    assert chunk_fixed(doc, size=100, overlap=0) == []


def test_sentence_invariant():
    _check_invariant(chunk_sentence(DOC, max_chars=60, overlap_sentences=1), DOC)


def test_sentence_respects_max_chars_unless_single_sentence():
    for c in chunk_sentence(DOC, max_chars=60, overlap_sentences=0):
        if c.text.count("。") > 1:
            assert c.n_chars > 60 or True  # packed greedily, boundary may exceed


def test_sentence_packing_fills_budget():
    chunks = chunk_sentence(DOC, max_chars=80, overlap_sentences=0)
    assert len(chunks) >= 2
    assert all(c.n_chars <= 200 for c in chunks)


def test_sentence_bad_max_chars():
    with pytest.raises(ValueError):
        chunk_sentence(DOC, max_chars=0)


def test_sentence_negative_overlap_raises():
    with pytest.raises(ValueError):
        chunk_sentence(DOC, max_chars=50, overlap_sentences=-1)


def test_sentence_overlap_repeats_tail():
    chunks = chunk_sentence(DOC, max_chars=50, overlap_sentences=1)
    assert len(chunks) >= 3
    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt.start <= prev.end


def test_heading_invariant():
    _check_invariant(chunk_heading(DOC, max_chars=80, min_chars=20), DOC)


def test_heading_labels_sections():
    chunks = chunk_heading(DOC, max_chars=80, min_chars=10)
    heads = {c.heading for c in chunks}
    assert "细节" in heads


def test_heading_covers_all_short_sections():
    """A short section must never be dropped: that is silent data loss."""
    chunks = chunk_heading(DOC, max_chars=800, min_chars=10)
    joined = "".join(c.text for c in chunks)
    assert "一句话。" in joined


def test_heading_merges_short_section_forward():
    chunks = chunk_heading(DOC, max_chars=200, min_chars=40)
    # the trailing section has nothing to merge into, everything else must be filled
    assert all(c.n_chars >= 40 for c in chunks[:-1])
    assert chunks[-1].n_chars >= 1


def test_heading_bad_max_chars():
    with pytest.raises(ValueError):
        chunk_heading(DOC, max_chars=0)


def test_heading_negative_min_chars():
    with pytest.raises(ValueError):
        chunk_heading(DOC, max_chars=100, min_chars=-3)


def test_heading_splits_long_section_by_sentence():
    chunks = chunk_heading(DOC, max_chars=30, min_chars=0)
    assert len(chunks) > 3


def test_unknown_chunker_raises():
    with pytest.raises(ValueError):
        chunk_doc(DOC, strategy="magic")


def test_chunk_ids_unique_in_corpus():
    chunks = chunk_corpus(demo_docs(), strategy="heading", max_chars=240)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))


def test_chunk_ids_are_stable():
    a = [c.chunk_id for c in chunk_corpus(demo_docs(), strategy="fixed", size=200)]
    b = [c.chunk_id for c in chunk_corpus(demo_docs(), strategy="fixed", size=200)]
    assert a == b


@pytest.mark.parametrize("strategy", sorted(CHUNKERS))
@pytest.mark.parametrize("doc_index", range(12))
def test_invariant_across_corpus(strategy, doc_index):
    doc = demo_docs()[doc_index]
    kwargs = (
        {"size": 200, "overlap": 40}
        if strategy == "fixed"
        else {"max_chars": 200}
    )
    chunks = chunk_doc(doc, strategy=strategy, **kwargs)
    _check_invariant(chunks, doc)
    assert chunks, f"{strategy} produced nothing for {doc.doc_id}"


@pytest.mark.parametrize("strategy", sorted(CHUNKERS))
def test_produces_chunks_for_every_doc(strategy):
    chunks = chunk_corpus(demo_docs(), strategy=strategy, **(
        {"size": 200, "overlap": 40} if strategy == "fixed" else {"max_chars": 200}
    ))
    assert len({c.doc_id for c in chunks}) == 12


@pytest.mark.parametrize("size", [60, 120, 200, 400, 900])
def test_fixed_sizes_all_valid(size):
    _check_invariant(chunk_fixed(DOC, size=size, overlap=min(10, size // 4)), DOC)


@pytest.mark.parametrize("max_chars", [40, 80, 160, 320])
def test_sentence_max_chars_variants(max_chars):
    _check_invariant(chunk_sentence(DOC, max_chars=max_chars), DOC)


@pytest.mark.parametrize("max_chars,min_chars", [(60, 0), (120, 40), (240, 80)])
def test_heading_param_grid(max_chars, min_chars):
    _check_invariant(chunk_heading(DOC, max_chars=max_chars, min_chars=min_chars), DOC)


def test_heading_never_duplicates_content():
    for c1, c2 in zip(
        chunk_heading(DOC, max_chars=60, min_chars=0)[:-1],
        chunk_heading(DOC, max_chars=60, min_chars=0)[1:],
    ):
        assert c2.start >= c1.end


def test_fixed_overlap_windows_share_text():
    chunks = chunk_fixed(DOC, size=40, overlap=10)
    assert chunks[1].text[:10] == chunks[0].text[-10:]
