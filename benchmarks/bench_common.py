"""Shared helpers for the ContextSieve benchmark harness (corpus loading, span matching)."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
sys.path.insert(0, str(ROOT / "backend"))
os.environ.setdefault("CONTEXTSIEVE_NO_APP", "1")

CORPUS = BENCH / "corpus"
WORK = BENCH / "work"
DATASET = BENCH / "datasets" / "multiformat_qa.json"


def manifest() -> list[dict[str, Any]]:
    return json.loads((CORPUS / "manifest.json").read_text())["documents"]


def make_engine(db_path: Path | str, **overrides: Any):
    from contextsieve.config import Settings
    from contextsieve.engine import Engine

    s = Settings(db_path=str(db_path))
    for k, v in overrides.items():
        setattr(s, k, v)
    return Engine(s)


def ingest_corpus(engine) -> dict[str, str]:
    """Ingest every corpus file once (doc ids are content hashes, so this is idempotent).
    Returns corpus key -> ContextSieve doc_id."""
    existing = {d["filename"]: d["doc_id"] for d in engine.list_documents()}
    out = {}
    for m in manifest():
        if m["file"] in existing:
            out[m["doc_id"]] = existing[m["file"]]
        else:
            out[m["doc_id"]] = engine.ingest(m["file"], (CORPUS / m["file"]).read_bytes())["doc_id"]
    return out


_WS = re.compile(r"\s+")


def norm(s: str) -> str:
    return _WS.sub(" ", s).strip().lower()


def norm_with_map(s: str) -> tuple[str, list[int]]:
    """Whitespace-collapsed, lower-cased text plus a map from each output char to its source offset."""
    out: list[str] = []
    idx: list[int] = []
    prev_space = True
    for i, ch in enumerate(s):
        if ch.isspace():
            if not prev_space:
                out.append(" ")
                idx.append(i)
            prev_space = True
        else:
            out.append(ch.lower())
            idx.append(i)
            prev_space = False
    return "".join(out), idx


def contains(haystack: str, span: str) -> bool:
    return norm(span) in norm(haystack)
