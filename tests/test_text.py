"""Chinese-aware tokenisation and sentence offsets — the quiet cause of bad recall."""

import pytest

from ragdoctor.text import (
    heading_of,
    is_cjk,
    jaccard,
    normalize,
    sentences,
    snippet,
    token_set,
    tokenize,
)


def test_is_cjk_true_for_han():
    assert is_cjk("订")
    assert is_cjk("語")


def test_is_cjk_false_for_latin():
    assert not is_cjk("a")
    assert not is_cjk("")
    assert not is_cjk("1")


def test_normalize_folds_width_and_case():
    assert normalize("ＡＰＩ") == "api"
    assert normalize("  Hello   World ") == "hello world"


def test_normalize_raises_on_non_str():
    with pytest.raises(TypeError):
        normalize(None)


def test_tokenize_cjk_bigrams():
    assert tokenize("订单超时") == ["订单", "单超", "超时"]


def test_tokenize_single_cjk_char():
    assert tokenize("單") == ["單"]


def test_tokenize_latin_words():
    assert tokenize("api v1 orders") == ["api", "v1", "orders"]


def test_tokenize_keeps_dotted_identifiers():
    assert "callback_url" in tokenize("请求 callback_url 是否可达")


def test_tokenize_mixed_run_yields_both_views():
    toks = tokenize("调用 POST /api/orders 创建订单")
    assert "post" in toks
    assert "orders" in toks
    assert "创建" in toks


def test_tokenize_empty():
    assert tokenize("") == []
    assert tokenize("   ") == []


def test_token_set_is_deduped():
    s = token_set("订单订单")
    assert len(s) == len(set(s))
    assert "订单" in s


def test_jaccard_identical_is_one():
    assert jaccard(["a", "b"], ["a", "b"]) == 1.0


def test_jaccard_disjoint_is_zero():
    assert jaccard(["a"], ["b"]) == 0.0


def test_jaccard_both_empty_is_zero():
    assert jaccard([], []) == 0.0


def test_jaccard_partial():
    assert jaccard(["a", "b"], ["b", "c"]) == pytest.approx(1 / 3)


def test_sentences_offsets_are_contiguous():
    text = "第一句。第二句！第三句？"
    sp = sentences(text)
    assert len(sp) == 3
    assert sp[0][0] == 0
    for (s1, e1), (s2, _e2) in zip(sp, sp[1:]):
        assert e1 == s2 or text[e1:s2].strip() == ""
    assert sp[-1][1] == len(text)


def test_sentences_absorb_closing_quote():
    text = "他说“可以。”然后走了。"
    sp = sentences(text)
    assert text[sp[0][0] : sp[0][1]].endswith("。”")


def test_sentences_keep_newline_as_boundary():
    assert len(sentences("甲\n乙\n")) == 2


def test_sentences_empty_text():
    assert sentences("") == []


def test_sentences_whitespace_only_is_dropped():
    assert sentences("   ") == []


def test_sentences_offsets_slice_exactly():
    text = "退款 1 到 3 个工作日。银行卡 3 到 7 天。"
    for s, e in sentences(text):
        assert text[s:e].strip()


def test_heading_of_returns_last_heading():
    assert heading_of("# 标题\n正文\n## 小节\n更多") == "小节"


def test_heading_of_defaults_empty():
    assert heading_of("没有标题") == ""


def test_snippet_truncates_with_ellipsis():
    out = snippet("啊" * 200, limit=10)
    assert len(out) == 10 and out.endswith("…")


def test_snippet_flattens_newlines():
    assert "\n" not in snippet("a\nb\nc", limit=50)


def test_tokenize_is_deterministic():
    text = "支付回调失败要人工重放"
    assert tokenize(text) == tokenize(text)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("订单", ["订单"]),
        ("库存不足", ["库存", "存不", "不足"]),
        ("a订单b", ["a", "b", "订单"]),  # latin pass first, then CJK pass
    ],
)
def test_tokenize_parametrized(text, expected):
    assert tokenize(text) == expected
