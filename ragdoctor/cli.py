"""Command line entry point.

    python -m ragdoctor run      --chunker heading --size 240 --retriever bm25 --k 3
    python -m ragdoctor grid     --k 3
    python -m ragdoctor why      --qid Q09
    python -m ragdoctor tests    # sanity check the golden set
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List

from . import report
from .diagnose import FAILURE_ORDER, FAILURE_ZH
from .fixtures import golden_set
from .harness import compare, recall_curve, run
from .retrieve import Pipeline, PipelineConfig


def _cfg(args) -> PipelineConfig:
    return PipelineConfig(
        chunker=args.chunker,
        chunk_size=args.size,
        overlap=args.overlap,
        retriever=args.retriever,
        top_k=args.k,
        rewrite=args.rewrite,
        expand=args.expand,
        heading_weight=args.heading_weight,
    )


def cmd_run(args) -> int:
    docs, items = golden_set()
    r = run(docs, items, _cfg(args))
    print(report.summary_table([r]))
    print()
    print(report.taxonomy_table(r))
    print()
    print(report.failure_list(r, items, limit=args.limit))
    return 0


def cmd_grid(args) -> int:
    docs, items = golden_set()
    runs = []
    for chunker, size in (("fixed", 200), ("sentence", 140), ("heading", 240)):
        for retriever in ("bm25", "dense", "hybrid"):
            runs.append(
                run(
                    docs,
                    items,
                    PipelineConfig(
                        chunker=chunker, chunk_size=size, overlap=40, retriever=retriever, top_k=args.k
                    ),
                )
            )
    print(report.summary_table(runs))
    return 0


def cmd_why(args) -> int:
    docs, items = golden_set()
    item = next((it for it in items if it.qid == args.qid), None)
    if item is None:
        print(f"no such qid: {args.qid}", file=sys.stderr)
        return 2
    cfg = _cfg(args)
    pipe = Pipeline(docs, cfg)
    hits = pipe.search(item.question)
    print(f"问题：{item.question}")
    print(f"改写：{pipe.effective_query(item.question)}")
    for s in item.gold:
        print(f"证据：{s.doc_id}[{s.start}:{s.end}] {s.label}")
    print()
    print(report.explain_table(pipe.explain(item.question, top_n=cfg.top_k)))
    print()
    for h in hits:
        ok = all(h.chunk.covers(s) for s in item.gold)
        win = pipe.expanded_span(h.chunk)
        cov = ", ".join(f"{s.length and win.overlaps(s)}" for s in item.gold)
        print(f"  #{h.rank} {h.chunk.chunk_id:22s} covers_all={ok} 窗口覆盖字符=[{cov}]")
    return 0


def cmd_tests(args) -> int:
    docs, items = golden_set()
    problems = []
    ids = [it.qid for it in items]
    if len(set(ids)) != len(ids):
        problems.append("duplicate qids")
    doc_ids = {d.doc_id for d in docs}
    for it in items:
        for s in it.gold:
            if s.doc_id not in doc_ids:
                problems.append(f"{it.qid}: unknown doc {s.doc_id}")
            if s.length == 0:
                problems.append(f"{it.qid}: empty span")
    if problems:
        print("\n".join(problems))
        return 1
    print(f"golden set ok: {len(docs)} docs, {len(items)} queries")
    return 0


def cmd_curve(args) -> int:
    docs, items = golden_set()
    curve = recall_curve(docs, items, _cfg(args), [1, 2, 3, 5, 8])
    print(report.curve_table(curve))
    return 0


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ragdoctor", description="RAG 检索链路分环诊断")
    ap.add_argument("--chunker", default="heading", choices=["fixed", "sentence", "heading"])
    ap.add_argument("--size", type=int, default=240)
    ap.add_argument("--overlap", type=int, default=40)
    ap.add_argument("--retriever", default="bm25", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--rewrite", action="store_true")
    ap.add_argument("--expand", type=int, default=0)
    ap.add_argument("--heading-weight", type=int, default=1)
    ap.add_argument("--limit", type=int, default=20)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run")
    sub.add_parser("grid")
    sub.add_parser("curve")
    sub.add_parser("tests")
    p_why = sub.add_parser("why")
    p_why.add_argument("--qid", required=True)
    args = ap.parse_args(argv)

    handlers = {
        "run": cmd_run,
        "grid": cmd_grid,
        "curve": cmd_curve,
        "why": cmd_why,
        "tests": cmd_tests,
    }
    return handlers[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
