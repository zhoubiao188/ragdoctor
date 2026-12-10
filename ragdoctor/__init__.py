"""ragdoctor — 给 RAG 检索链路做分环诊断的评测台（零第三方依赖）。"""

from .types import Chunk, Doc, Hit, ItemRecord, QAItem, Span, doc_index, span_of
from .text import jaccard, normalize, sentences, token_set, tokenize
from .chunking import (
    CHUNKERS,
    chunk_corpus,
    chunk_doc,
    chunk_fixed,
    chunk_heading,
    chunk_sentence,
)
from .index import BM25, HashingEmbedder, VectorStore, cosine
from .retrieve import Pipeline, PipelineConfig
from .metrics import (
    all_cover_rank,
    bootstrap_ci,
    context_chars,
    coverage_at_k,
    first_cover_rank,
    hit_at_k,
    mrr,
    ndcg_at_k,
    paired_delta,
    partial_coverage_at_k,
    sign_test,
)
from .diagnose import (
    ABSENT,
    COVERED,
    FAILURE_ORDER,
    FAILURE_ZH,
    HIT_FIRST,
    HIT_LATE,
    MISS,
    SPLIT,
    CoverageMap,
    Diagnosis,
    ceiling,
    diagnose,
)
from .harness import Comparison, RunResult, compare, recall_curve, run
from .report import (
    comparison_table,
    curve_table,
    explain_table,
    failure_list,
    flag_table,
    md_table,
    summary_table,
    taxonomy_table,
)
from .fixtures import docs as demo_docs
from .fixtures import golden_set

__version__ = "1.0.0"

__all__ = [
    "ABSENT", "COVERED", "HIT_FIRST", "HIT_LATE", "MISS", "SPLIT",
    "BM25", "CHUNKERS", "Chunk", "Comparison", "CoverageMap", "Diagnosis", "Doc",
    "HashingEmbedder", "Hit", "ItemRecord", "Pipeline", "PipelineConfig", "QAItem",
    "RunResult", "Span", "VectorStore",
    "all_cover_rank", "bootstrap_ci", "ceiling", "chunk_corpus", "chunk_doc",
    "chunk_fixed", "chunk_heading", "chunk_sentence", "compare", "comparison_table",
    "context_chars", "cosine", "coverage_at_k", "curve_table", "demo_docs",
    "diagnose", "doc_index", "explain_table", "failure_list", "first_cover_rank",
    "flag_table", "golden_set", "hit_at_k", "jaccard", "md_table", "mrr", "ndcg_at_k",
    "normalize", "paired_delta", "partial_coverage_at_k", "recall_curve", "run",
    "sentences", "sign_test", "span_of", "summary_table", "taxonomy_table",
    "token_set", "tokenize",
    "__version__",
]
