"""Markdown renderers. Everything the article quotes comes from here, so the
numbers in the post and the numbers in the terminal are the same numbers."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

from .diagnose import FAILURE_ORDER, FAILURE_ZH
from .harness import Comparison, RunResult
from .types import QAItem


def md_table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"


def summary_table(runs: Sequence[RunResult]) -> str:
    rows = []
    for r in runs:
        lo, hi = r.ci("coverage")
        rows.append(
            [
                r.config.name,
                r.n_chunks,
                f"{r.chunk_chars:.0f}",
                pct(r.coverage) + f" [{lo * 100:.0f}-{hi * 100:.0f}]",
                pct(r.all_at_k),
                pct(r.first_at_k),
                f"{r.mrr:.2f}",
                pct(r.ceiling),
                pct(r.efficiency),
                f"{r.cost:.0f}",
            ]
        )
    return md_table(
        [
            "配置",
            "片段数",
            "平均字数",
            "证据覆盖@k",
            "全证据@k",
            "首位命中",
            "MRR",
            "天花板",
            "链路效率",
            "上下文汉字",
        ],
        rows,
    )


def taxonomy_table(run: RunResult) -> str:
    counts = run.counts()
    total = sum(counts.values()) or 1
    rows = [
        [FAILURE_ZH[k], k, counts[k], pct(counts[k] / total)] for k in FAILURE_ORDER
    ]
    return md_table(["失败类型", "代号", "条数", "占比"], rows)


def flag_table(run: RunResult) -> str:
    flags = run.flags()
    label = {
        "LEXICAL_GAP": "查询与证据几乎无词面重叠",
        "CROWDING": "单一干扰文档占满窗口",
        "DUP": "相邻片段高度重复",
        "SHORT_QUERY": "查询过短",
        "EMPTY": "零召回",
    }
    rows = [[label.get(k, k), k, v] for k, v in flags.items()]
    return md_table(["特征", "代号", "命中条数"], rows) if rows else "（无）"


def curve_table(curve: Dict[int, float]) -> str:
    ks = sorted(curve)
    row = [f"{k}" for k in ks]
    val = [pct(curve[k]) for k in ks]
    return md_table(["k"] + row, [["证据覆盖"] + val])


def comparison_table(cmp: Comparison) -> str:
    d = cmp.deltas
    rows = []
    for name, label in (
        ("coverage", "证据覆盖"),
        ("first", "首位命中"),
        ("pass", "窗口内可用"),
    ):
        item = d[name]
        sign = "+" if item["delta"] >= 0 else ""
        rows.append(
            [
                label,
                f"{sign}{item['delta'] * 100:.1f} pt",
                f"[{item['lo'] * 100:+.1f}, {item['hi'] * 100:+.1f}]",
                pct(item["p_better"]),
            ]
        )
    rows.append(["逐条胜负", f"{cmp.wins} 胜 / {cmp.losses} 负 / {cmp.ties} 平", "—", f"p={cmp.p_sign:.3f}"])
    return md_table(["指标", "差值 (候选-基线)", "95% 自助区间", "重采样胜率"], rows)


def failure_list(run: RunResult, items: Sequence[QAItem], limit: int = 20) -> str:
    by_id = {it.qid: it for it in items}
    rows = []
    for d in run.diags:
        if d.failure in ("HIT_FIRST", "HIT_LATE", "PASS"):
            continue
        it = by_id[d.qid]
        rows.append(
            [
                d.qid,
                d.failure,
                it.question,
                d.rank_of_best if d.rank_of_best else "-",
                d.k_needed if d.k_needed else "-",
                ",".join(d.flags) or "-",
                d.detail,
            ]
        )
        if len(rows) >= limit:
            break
    if not rows:
        return "（没有失败）"
    return md_table(["qid", "类型", "问题", "最佳位次", "需要 k", "特征", "说明"], rows)


def explain_table(rows: Sequence[Dict[str, object]]) -> str:
    body = []
    for r in rows:
        text = str(r["text"]).replace("|", "/").replace("\n", " ")
        body.append(
            [
                r["rank"],
                r["chunk_id"],
                r["heading"],
                r["bm25"],
                r["bm25_rank"] if r["bm25_rank"] else "-",
                r["dense_rank"] if r["dense_rank"] else "-",
                text[:46],
            ]
        )
    return md_table(
        ["#", "片段", "小节", "BM25", "BM25 位次", "向量位次", "开头"],
        body,
    )
