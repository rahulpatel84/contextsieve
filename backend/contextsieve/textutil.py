"""Text helpers: lexical tokenisation for BM25, slugs, line and page lookups."""

from __future__ import annotations

import bisect
import re

STOPWORDS = frozenset(
    """a an and are as at be but by for from has have he her his how i if in into is it its of on or our she so
    that the their them then there these they this to was we were what when where which who why will with you your
    can do does did than too very just also only any all each other such may might must should would could shall
    been being about here my me us am""".split()
)

_WORD = re.compile(r"[A-Za-z0-9]+")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def stem(word: str) -> str:
    """A deliberately light suffix stripper (stable, fast, predictable)."""
    w = word
    if len(w) <= 3 or w.isdigit():
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("sses"):
        return w[:-2]
    if w.endswith("ing") and len(w) >= 6:
        base = w[:-3]
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in "lsz":
            base = base[:-1]
        return base
    if w.endswith("ed") and len(w) >= 5:
        base = w[:-2]
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in "lsz":
            base = base[:-1]
        return base
    if w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def tokenize(text: str) -> list[str]:
    """Lower-cased, stop-word-filtered, lightly stemmed terms. CamelCase parts are added too."""
    out: list[str] = []
    for raw in _WORD.findall(text or ""):
        low = raw.lower()
        parts = [low]
        if any(c.isupper() for c in raw[1:]) and not raw.isupper():
            sub = [p.lower() for p in _CAMEL.split(raw) if p]
            if len(sub) > 1:
                parts.extend(sub)
        for p in parts:
            if p in STOPWORDS:
                continue
            if len(p) < 2 and not p.isdigit():
                continue
            out.append(stem(p))
    return out


def words(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text or "")]


def slugify(text: str, max_len: int = 48) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return (s[:max_len].rstrip("-")) or "section"


class LineIndex:
    """Maps character offsets to 1-based line numbers."""

    def __init__(self, text: str) -> None:
        self.starts = [0] + [m.end() for m in re.finditer("\n", text)]

    def line_of(self, offset: int) -> int:
        return bisect.bisect_right(self.starts, max(0, offset))

    def span_lines(self, start: int, end: int) -> tuple[int, int]:
        return self.line_of(start), self.line_of(max(start, end - 1))


class PageMap:
    """Maps character offsets to page numbers from (offset, page) breakpoints."""

    def __init__(self, breakpoints: list[tuple[int, int]] | None) -> None:
        bps = sorted(breakpoints or [])
        self.offsets = [o for o, _ in bps]
        self.pages = [p for _, p in bps]

    def page_of(self, offset: int) -> int | None:
        if not self.offsets:
            return None
        i = bisect.bisect_right(self.offsets, max(0, offset)) - 1
        return self.pages[max(0, i)]
