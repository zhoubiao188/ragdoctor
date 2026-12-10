"""Query rewriting driven by *observed failures*, not by a vendor's synonym API.

The rules here were copied out of the failing queries in the golden set, one line
per real complaint. That is the whole method: run the harness, read the
``LEXICAL_GAP`` rows, write down the words the users actually type, map them to
the words the documents actually use. It costs ten minutes and no model call.

Keep it a data file, not code: it will be edited by whoever is on support duty.
"""

from __future__ import annotations

import re
from typing import Dict, Mapping, Tuple

DEFAULT_GLOSSARY: Dict[str, str] = {
    # 用户口语 -> 文档术语
    "退回来": "退款 到账",
    "退钱": "退款 到账",
    "多久能退": "退款 到账 时效",
    "扣了两次": "重复扣款",
    "重复扣": "重复扣款",
    "没货": "库存不足 可售库存",
    "没有货": "库存不足",
    "付了钱": "已支付 支付成功",
    "还在等支付": "待支付 未支付",
    "没到账": "到账 时效",
    "手续费": "手续费 扣费",
    "对不上": "对账 差异",
    "扫全表": "全表扫描 慢查询",
    "扩容": "扩容 消费者",
}

# phrases that are pure noise in a retrieval query
STOP_PHRASES: Tuple[str, ...] = ("请问", "我想知道", "怎么办", "是怎么回事", "是什么")


def expand(query: str, glossary: Mapping[str, str] = DEFAULT_GLOSSARY) -> str:
    """Append document-side vocabulary after the user's own words.

    We append instead of replace on purpose: the original wording still carries
    signal for the lexical view, and dropping it would trade one recall hole for
    another.
    """
    if not query.strip():
        return query
    extra = []
    for phrase, terms in glossary.items():
        if phrase in query:
            extra.extend(terms.split())
    if not extra:
        return query
    seen = set(query.split())
    add = [t for t in extra if t not in seen]
    return query + (" " + " ".join(add) if add else "")


def strip_noise(query: str) -> str:
    out = query
    for p in STOP_PHRASES:
        out = out.replace(p, " ")
    return re.sub(r"\s+", " ", out).strip() or query
