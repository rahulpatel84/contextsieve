"""In-memory retrieval indexes: BM25 (Okapi) and dense matrix, combined with Reciprocal Rank Fusion."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np


class BM25:
    def __init__(self, docs_terms: list[list[str]], k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.n = len(docs_terms)
        self.lens = [len(t) for t in docs_terms]
        self.avgdl = (sum(self.lens) / self.n) if self.n else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, terms in enumerate(docs_terms):
            for t, c in Counter(terms).items():
                self.postings[t].append((i, c))
        self.idf = {t: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def scores(self, query_terms: list[str]) -> dict[int, float]:
        out: dict[int, float] = {}
        if not self.n or not self.avgdl:
            return out
        k1, b, avgdl = self.k1, self.b, self.avgdl
        for t, qtf in Counter(query_terms).items():
            plist = self.postings.get(t)
            if not plist:
                continue
            idf = self.idf[t]
            for i, c in plist:
                denom = c + k1 * (1 - b + b * self.lens[i] / avgdl)
                out[i] = out.get(i, 0.0) + qtf * idf * c * (k1 + 1) / denom
        return out


@dataclass
class UnitSet:
    """All retrievable units of one granularity (passage or node) for a set of documents."""

    granularity: str
    keys: list[tuple[str, str]] = field(default_factory=list)  # (doc_id, unit_id)
    node_ids: list[str] = field(default_factory=list)
    scopes: list[str] = field(default_factory=list)
    tokens: list[int] = field(default_factory=list)
    terms: list[list[str]] = field(default_factory=list)
    heading_terms: list[set[str]] = field(default_factory=list)
    char_starts: list[int] = field(default_factory=list)
    matrix: np.ndarray | None = None
    bm25: BM25 | None = None

    def build(self) -> "UnitSet":
        self.bm25 = BM25(self.terms)
        return self


def rrf_fuse(bm25_scores: dict[int, float], dense_scores: np.ndarray | None, *, bm25_weight: float, dense_weight: float,
             k: int, heading_boost: float, q_terms: set[str], heading_terms: list[set[str]], keys: list[tuple[str, str]],
             dense_depth: int = 200) -> tuple[list[int], dict[int, dict]]:
    """Return unit indexes ordered by fused score, plus per-unit score details."""
    detail: dict[int, dict] = {}
    bm_order = sorted(bm25_scores, key=lambda i: (-bm25_scores[i], keys[i]))
    for r, i in enumerate(bm_order, start=1):
        detail.setdefault(i, {})
        detail[i]["bm25"] = round(bm25_scores[i], 4)
        detail[i]["bm25_rank"] = r
    if dense_scores is not None and dense_weight > 0 and len(dense_scores):
        depth = min(len(dense_scores), dense_depth)
        top = np.argpartition(-dense_scores, depth - 1)[:depth] if depth < len(dense_scores) else np.arange(len(dense_scores))
        top = sorted((int(i) for i in top), key=lambda i: (-float(dense_scores[i]), keys[i]))
        for r, i in enumerate(top, start=1):
            detail.setdefault(i, {})
            detail[i]["dense"] = round(float(dense_scores[i]), 4)
            detail[i]["dense_rank"] = r
    fused: dict[int, float] = {}
    for i, d in detail.items():
        s = 0.0
        if "bm25_rank" in d and bm25_weight > 0:
            s += bm25_weight / (k + d["bm25_rank"])
        if "dense_rank" in d:
            s += dense_weight / (k + d["dense_rank"])
        if heading_boost and q_terms:
            overlap = len(q_terms & heading_terms[i]) / len(q_terms)
            if overlap:
                s += heading_boost * overlap / (k + 1)
                d["heading_overlap"] = round(overlap, 3)
        if s > 0:
            fused[i] = s
            d["fused"] = round(s, 6)
    order = sorted(fused, key=lambda i: (-fused[i], keys[i]))
    return order, detail
