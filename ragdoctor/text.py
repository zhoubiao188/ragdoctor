"""Text utilities: normalisation, CJK-aware tokenisation, sentence splitting.

Lexical retrieval in a Chinese corpus is where most "RAG 不准" complaints start:
whitespace tokenisation collapses a whole sentence into one token, so BM25 falls
over. We emit Latin words verbatim plus character bigrams for CJK runs, which is
the cheapest thing that actually works without a segmentation dependency.
"""

from __future__ import annotations

import re
import unicodedata
from typing import List, Sequence, Tuple

_LATIN = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
_CJK_RUN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff]+")
_SENT_END = "。！？；!?;\n"
_TRIM = re.compile(r"[\s\u3000]+")


def is_cjk(ch: str) -> bool:
    if not ch:
        return False
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x3040 <= code <= 0x30FF
    )


def normalize(text: str) -> str:
    """NFKC + lowercase + collapse whitespace. Offsets are NOT preserved."""
    if not isinstance(text, str):
        raise TypeError("normalize expects str")
    folded = unicodedata.normalize("NFKC", text).lower()
    return _TRIM.sub(" ", folded).strip()


def tokenize(text: str) -> List[str]:
    """Latin words as-is, CJK runs as overlapping character bigrams."""
    norm = normalize(text)
    tokens: List[str] = []
    for m in _LATIN.finditer(norm):
        tokens.append(m.group(0))
    for m in _CJK_RUN.finditer(norm):
        run = m.group(0)
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


def token_set(text: str) -> frozenset:
    return frozenset(tokenize(text))


def jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def sentences(text: str) -> List[Tuple[int, int]]:
    """Split into (start, end) offsets, keeping the terminator.

    Offsets index the *original* string, so chunk spans stay valid for
    evidence matching.
    """
    spans: List[Tuple[int, int]] = []
    start = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in _SENT_END:
            end = i + 1
            # absorb closing quotes/brackets right after the terminator
            while end < n and text[end] in "”’）)】」』\"'":
                end += 1
            piece = text[start:end]
            if piece.strip():
                spans.append((start, end))
            start = end
        i += 1
    if start < n:
        piece = text[start:n]
        if piece.strip():
            spans.append((start, n))
    return spans


def heading_of(text: str) -> str:
    """Last markdown heading seen before `text` (best-effort, for chunk labels)."""
    found = ""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            found = stripped.lstrip("#").strip()
    return found


def snippet(text: str, limit: int = 60) -> str:
    flat = _TRIM.sub(" ", text).strip()
    if len(flat) <= limit:
        return flat
    return flat[: limit - 1] + "…"
