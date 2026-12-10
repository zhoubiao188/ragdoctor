"""End-to-end experiment. Prints a markdown report and writes REPORT.md.

    python demo.py            # 全量
    python demo.py --fast     # 跳过自助检验（秒级）

Every number quoted in the published article comes out of this script.
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import List

import ragdoctor as rd


def banner(title: str) -> None:
    print()
    print(f"## {title}")
    print()


def main(fast: bool = False) -> int:
    t0 = time.perf_counter()
    docs, items = rd.golden_set()

    banner("语料与黄金集")
    total_chars = sum(len(d.text) for d in docs)
    spans = [s for it in items for s in it.gold]
    print(f"- 文档 {len(docs)} 篇，共 {total_chars:,} 字")
    print(f"- 标注查询 {len(items)} 条，证据段 {len(spans)} 个，平均 {sum(s.length for s in spans)/len(spans):.0f} 字/段")
    print(f"- 查询平均 {sum(len(rd.tokenize(it.question)) for it in items)/len(items):.1f} 个检索单元（中文字 bigram）")

    banner("一、切片 × 检索 九宫格（top_k=3）")
    runs: List[rd.RunResult] = []
    grid = [
        ("fixed", 200, "bm25"),
        ("fixed", 200, "dense"),
        ("sentence", 140, "bm25"),
        ("sentence", 140, "hybrid"),
        ("heading", 240, "bm25"),
        ("heading", 240, "dense"),
        ("heading", 240, "hybrid"),
    ]
    for chunker, size, retriever in grid:
        cfg = rd.PipelineConfig(
            chunker=chunker, chunk_size=size, overlap=40, retriever=retriever, top_k=3
        )
        runs.append(rd.run(docs, items, cfg))
    print(rd.summary_table(runs))

    base_cfg = rd.PipelineConfig(chunker="heading", chunk_size=240, retriever="bm25", top_k=3)
    base = rd.run(docs, items, base_cfg)

    banner("二、失败归因（基线：heading240 / bm25 / k=3）")
    print(rd.taxonomy_table(base))
    print()
    print("特征分布：")
    print(rd.flag_table(base))
    print()
    print("非首位命中的明细（前 10 条）：")
    print(rd.failure_list(base, items, limit=10))

    banner("三、把 k 调大能救回什么")
    curve_rows = []
    for k in (1, 2, 3, 5, 8, 12):
        r = rd.run(docs, items, base_cfg.with_(top_k=k))
        curve_rows.append(
            [k, rd.report.pct(r.coverage), rd.report.pct(r.all_at_k), rd.report.pct(r.first_at_k), f"{r.cost:.0f}"]
        )
    print(rd.md_table(["k", "证据覆盖", "全证据", "首位命中", "上下文汉字"], curve_rows))

    banner("四、三味药：改写词典 / 邻居扩展 / 两者叠加")
    cures = [
        ("基线", {}),
        ("+ 改写词典", {"rewrite": True}),
        ("+ 邻居扩展(±1)", {"expand": 1}),
        ("+ 改写 + 扩展", {"rewrite": True, "expand": 1}),
        ("+ 改写 + 扩展(±2)", {"rewrite": True, "expand": 2}),
    ]
    cure_runs = []
    for label, kw in cures:
        r = rd.run(docs, items, base_cfg.with_(**kw))
        cure_runs.append((label, r))
    print(
        rd.md_table(
            ["方案", "证据覆盖", "全证据", "首位命中", "MRR", "上下文汉字", "相对成本"],
            [
                [label, rd.report.pct(r.coverage), rd.report.pct(r.all_at_k), rd.report.pct(r.first_at_k),
                 f"{r.mrr:.2f}", f"{r.cost:.0f}", f"{r.cost / cure_runs[0][1].cost:.2f}x"]
                for label, r in cure_runs
            ],
        )
    )
    if not fast:
        print()
        for label, r in cure_runs[1:]:
            cmp_ = rd.compare(cure_runs[0][1], r)
            print(f"**{label} vs 基线**")
            print(rd.comparison_table(cmp_))
            print()

    banner("五、切片把天花板砍掉了多少")
    ceil_rows = []
    for chunker, size in (("fixed", 120), ("fixed", 200), ("fixed", 300), ("sentence", 140), ("heading", 120), ("heading", 240), ("heading", 480)):
        r = rd.run(docs, items, base_cfg.with_(chunker=chunker, chunk_size=size, overlap=40))
        ceil_rows.append(
            [f"{chunker}{size}", r.n_chunks, f"{r.chunk_chars:.0f}", rd.report.pct(r.ceiling),
             rd.report.pct(r.efficiency), rd.report.pct(r.all_at_k), r.counts()["SPLIT"], r.counts()["ABSENT"]]
        )
    print(rd.md_table(["切片", "片段数", "平均字数", "天花板", "链路效率", "全证据@3", "被切断", "不在索引"], ceil_rows))

    print()
    print("重叠度扫描（fixed200）：重叠必须不小于你承诺不切断的最长证据")
    ov_rows = []
    for ov in (40, 60, 79, 80, 120):
        r = rd.run(docs, items, base_cfg.with_(chunker="fixed", chunk_size=200, overlap=ov))
        ov_rows.append([ov, r.n_chunks, rd.report.pct(r.ceiling), r.counts()["SPLIT"],
                        rd.report.pct(r.all_at_k), f"{r.cost:.0f}"])
    print(rd.md_table(["重叠字数", "片段数", "天花板", "被切断条数", "全证据@3", "上下文汉字"], ov_rows))

    banner("六、0.03 分之差：一次『加强标题信号』的改动如何翻掉一条查询")
    q02 = next(it for it in items if it.qid == "Q02")
    print(f"问题：{q02.question}")
    g = q02.gold[0]
    print(f"证据：{g.label}…（{g.length} 字，位于 {g.doc_id}[{g.start}:{g.end}]）")
    for hw in (1, 2):
        cfg = base_cfg.with_(heading_weight=hw)
        pipe = rd.Pipeline(docs, cfg)
        print()
        print(f"标题词重复 {hw} 次（heading_weight={hw}）：")
        print(rd.explain_table(pipe.explain(q02.question, top_n=2)))
    r1 = rd.run(docs, items, base_cfg.with_(heading_weight=1))
    r2 = rd.run(docs, items, base_cfg.with_(heading_weight=2))
    print()
    print(f"整体影响：首位命中 {rd.report.pct(r1.first_at_k)} -> {rd.report.pct(r2.first_at_k)}，"
          f"证据覆盖 {rd.report.pct(r1.coverage)} -> {rd.report.pct(r2.coverage)}")

    elapsed = time.perf_counter() - t0
    banner("耗时")
    print(f"- 全部实验 {elapsed:.2f}s（{len(runs) + len(cure_runs) + 6} 次完整跑，每次 {len(items)} 条查询）")
    print(f"- ragdoctor {rd.__version__}，零第三方依赖，Python {sys.version.split()[0]}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="skip bootstrap tests")
    args = ap.parse_args()
    raise SystemExit(main(fast=args.fast))
