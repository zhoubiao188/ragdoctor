"""Core data types for ragdoctor.

Everything is immutable and hashable so that runs can be cached, deduplicated
and diffed between two pipeline configurations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Doc:
    """A source document before chunking."""

    doc_id: str
    title: str
    text: str
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.doc_id:
            raise ValueError("doc_id must be non-empty")
        if not isinstance(self.text, str):
            raise TypeError("Doc.text must be str")


@dataclass(frozen=True)
class Span:
    """A character range inside a document: the evidence we expect to retrieve."""

    doc_id: str
    start: int
    end: int
    label: str = ""

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < 0:
            raise ValueError("span offsets must be >= 0")
        if self.end < self.start:
            raise ValueError("span.end must be >= span.start")

    @property
    def length(self) -> int:
        return self.end - self.start

    def contains(self, other: "Span") -> bool:
        return (
            self.doc_id == other.doc_id
            and self.start <= other.start
            and other.end <= self.end
        )

    def overlaps(self, other: "Span") -> int:
        """Number of overlapping characters (0 when disjoint or different docs)."""
        if self.doc_id != other.doc_id:
            return 0
        return max(0, min(self.end, other.end) - max(self.start, other.start))


@dataclass(frozen=True)
class Chunk:
    """A retrievable unit produced by a chunker."""

    chunk_id: str
    doc_id: str
    text: str
    start: int
    end: int
    heading: str = ""

    @property
    def span(self) -> Span:
        return Span(self.doc_id, self.start, self.end)

    @property
    def n_chars(self) -> int:
        return len(self.text)

    def covers(self, span: Span) -> bool:
        return span.doc_id == self.doc_id and self.start <= span.start and span.end <= self.end

    def overlap_with(self, span: Span) -> float:
        """Fraction of `span` covered by this chunk (0.0 - 1.0)."""
        if span.length == 0:
            return 0.0
        return self.overlap_chars(span) / span.length

    def overlap_chars(self, span: Span) -> int:
        if span.doc_id != self.doc_id:
            return 0
        return max(0, min(self.end, span.end) - max(self.start, span.start))


@dataclass(frozen=True)
class QAItem:
    """One evaluation query with the evidence a correct system must surface."""

    qid: str
    question: str
    gold: Tuple[Span, ...]
    answer: str = ""
    tags: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.qid:
            raise ValueError("qid must be non-empty")
        if not self.gold:
            raise ValueError(f"QAItem {self.qid} needs at least one gold span")
        doc_ids = {s.doc_id for s in self.gold}
        if len(doc_ids) > 3:
            raise ValueError(f"QAItem {self.qid} spans too many documents ({len(doc_ids)})")


@dataclass(frozen=True)
class Hit:
    """A retrieved chunk with its scores, kept for post-hoc explanation."""

    chunk: Chunk
    rank: int
    score: float
    source: str = "fused"

    def __post_init__(self) -> None:
        if self.rank < 1:
            raise ValueError("rank is 1-based")


@dataclass(frozen=True)
class ItemRecord:
    """Per-query outcome of one pipeline run."""

    qid: str
    hits: Tuple[Hit, ...]
    best_rank: Optional[int]
    coverage: float
    ndcg: float
    context_chars: int
    failure: str = ""
    flags: Tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        """True when the reader can see every gold span inside the window."""
        return self.failure in ("", "HIT_FIRST", "HIT_LATE")


def doc_index(docs: Iterable[Doc]) -> Dict[str, Doc]:
    out: Dict[str, Doc] = {}
    for d in docs:
        if d.doc_id in out:
            raise ValueError(f"duplicate doc_id: {d.doc_id}")
        out[d.doc_id] = d
    return out


def span_of(doc: Doc, needle: str, label: str = "") -> Span:
    """Locate a distinctive sentence inside a document.

    Using a needle instead of hand-counted offsets keeps the golden set readable
    and survives edits to unrelated parts of the document.
    """
    idx = doc.text.find(needle)
    if idx < 0:
        raise ValueError(f"evidence not found in {doc.doc_id}: {needle[:40]!r}")
    return Span(doc.doc_id, idx, idx + len(needle), label or needle[:24])
