"""Three chunkers, all offset-preserving.

Invariant enforced everywhere: ``chunk.text == doc.text[chunk.start:chunk.end]``.
That single rule is what lets the diagnostics say "the evidence was split across
a boundary" instead of guessing. Chunkers that rewrite text (adding headers,
summaries) break this invariant and therefore cannot be diagnosed, so we keep
header handling in the retriever instead.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Sequence

from .text import sentences
from .types import Chunk, Doc

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
DEFAULT_HEADING_FALLBACK = "正文"


def _mk(doc: Doc, idx: int, start: int, end: int, heading: str) -> Chunk:
    return Chunk(
        chunk_id=f"{doc.doc_id}#{idx:03d}",
        doc_id=doc.doc_id,
        text=doc.text[start:end],
        start=start,
        end=end,
        heading=heading,
    )


def chunk_fixed(doc: Doc, size: int = 300, overlap: int = 60) -> List[Chunk]:
    """Naive sliding window. The baseline everyone ships and nobody measures."""
    if size <= 0:
        raise ValueError("size must be > 0")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must satisfy 0 <= overlap < size")
    out: List[Chunk] = []
    n = len(doc.text)
    step = size - overlap
    start = 0
    idx = 0
    while start < n:
        end = min(start + size, n)
        if doc.text[start:end].strip():
            out.append(_mk(doc, idx, start, end, _heading_before(doc.text, start)))
            idx += 1
        if end >= n:
            break
        start += step
    return out


def _heading_before(text: str, pos: int) -> str:
    current = DEFAULT_HEADING_FALLBACK
    for line in text[:pos].splitlines():
        m = _HEADING.match(line.strip())
        if m:
            current = m.group(2).strip()
    return current


def chunk_sentence(doc: Doc, max_chars: int = 200, overlap_sentences: int = 1) -> List[Chunk]:
    """Pack whole sentences up to ``max_chars``; overlap by trailing sentences."""
    if max_chars <= 0:
        raise ValueError("max_chars must be > 0")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences must be >= 0")
    sents = sentences(doc.text)
    if not sents:
        return []
    out: List[Chunk] = []
    i = 0
    idx = 0
    while i < len(sents):
        start = sents[i][0]
        end = sents[i][1]
        j = i
        while j + 1 < len(sents) and sents[j + 1][1] - start <= max_chars:
            j += 1
            end = sents[j][1]
        out.append(_mk(doc, idx, start, end, _heading_before(doc.text, start)))
        idx += 1
        if j + 1 >= len(sents):
            break
        i = max(i + 1, j + 1 - overlap_sentences)
    return out


def _sections(text: str) -> List[tuple]:
    """Split markdown into (heading, start, end) sections, heading line included."""
    lines = text.splitlines(keepends=True)
    sections: List[tuple] = []
    cur_head = DEFAULT_HEADING_FALLBACK
    cur_start = 0
    offset = 0
    for line in lines:
        m = _HEADING.match(line.strip())
        if m and offset > cur_start:
            sections.append((cur_head, cur_start, offset))
            cur_head = m.group(2).strip()
            cur_start = offset
        elif m and offset == cur_start:
            cur_head = m.group(2).strip()
        offset += len(line)
    if offset > cur_start:
        sections.append((cur_head, cur_start, offset))
    return sections


def chunk_heading(doc: Doc, max_chars: int = 400, min_chars: int = 120) -> List[Chunk]:
    """Respect document structure, then pack sections by sentence.

    Short sections (a one-line FAQ answer, an error-code row) are merged *forward*
    into the next section so they carry enough context to be retrievable. They are
    never dropped: dropping is how a knowledge base silently loses its best answers,
    and it is invisible in every document-level metric.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be > 0")
    if min_chars < 0:
        raise ValueError("min_chars must be >= 0")
    units: List[tuple] = []  # (heading, start, end)
    for head, s, e in _sections(doc.text):
        body = doc.text[s:e]
        if not body.strip():
            continue
        if len(body) <= max_chars:
            units.append((head, s, e))
            continue
        local = sentences(body)
        buf_start = None
        buf_end = None
        for ls, le in local:
            if buf_start is None:
                buf_start, buf_end = ls, le
                continue
            if le - buf_start <= max_chars:
                buf_end = le
            else:
                units.append((head, s + buf_start, s + buf_end))
                buf_start, buf_end = ls, le
        if buf_start is not None:
            units.append((head, s + buf_start, s + buf_end))

    merged: List[tuple] = []
    for head, s, e in units:
        if merged:
            phead, ps, pe = merged[-1]
            if (pe - ps) < min_chars and (e - ps) <= max_chars:
                merged[-1] = (phead, ps, e)
                continue
        merged.append((head, s, e))

    return [_mk(doc, i, s, e, h) for i, (h, s, e) in enumerate(merged)]


CHUNKERS: Dict[str, object] = {
    "fixed": chunk_fixed,
    "sentence": chunk_sentence,
    "heading": chunk_heading,
}


def chunk_doc(doc: Doc, strategy: str = "heading", **kwargs) -> List[Chunk]:
    try:
        fn = CHUNKERS[strategy]
    except KeyError:
        raise ValueError(f"unknown chunker: {strategy!r} (have {sorted(CHUNKERS)})")
    chunks = fn(doc, **kwargs)
    for c in chunks:
        if c.text != doc.text[c.start : c.end]:
            raise AssertionError(f"chunker {strategy} broke the offset invariant")
    return chunks


def chunk_corpus(docs: Iterable[Doc], strategy: str = "heading", **kwargs) -> List[Chunk]:
    out: List[Chunk] = []
    for doc in docs:
        out.extend(chunk_doc(doc, strategy=strategy, **kwargs))
    ids = [c.chunk_id for c in out]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate chunk ids produced")
    return out
