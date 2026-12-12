"""Internal data structures produced by ingestion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Node:
    node_id: str
    ordinal: int
    heading: str
    level: int
    path: list[str]
    node_type: str
    text: str
    char_start: int
    char_end: int
    line_start: int
    line_end: int
    page_start: int | None = None
    page_end: int | None = None
    parent_id: str | None = None
    scope: str = "all"
    keywords: list[str] = field(default_factory=list)
    confidence: float = 1.0
    dense: str = ""
    assertions: list[dict[str, Any]] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)
    tokens: int = 0


@dataclass
class Passage:
    passage_id: str
    node_id: str
    ordinal: int
    text: str
    char_start: int
    char_end: int
    line_start: int
    line_end: int
    page_start: int | None = None
    page_end: int | None = None
    block_type: str = "text"
    tokens: int = 0


@dataclass
class Edge:
    src: str
    dst: str
    kind: str
    evidence: str = ""
    explicit: bool = False


@dataclass
class ParsedDocument:
    title: str
    source_format: str
    text: str
    meta: dict[str, Any]
    nodes: list[Node]
    passages: list[Passage]
    edges: list[Edge]
    warnings: list[dict[str, Any]]
    page_count: int | None = None
