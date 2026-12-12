"""Ingestion dispatcher: bytes + filename -> ParsedDocument."""

from __future__ import annotations

import re
from pathlib import PurePath

from ..models import ParsedDocument
from ..security import sanitize_meta, scan_content
from .formats import docx_to_markdown, html_to_markdown, pdf_to_markdown
from .og import is_og, parse_og
from .sectionize import auto_keywords, extract_edges, sectionize

SUPPORTED = {".pdf": "pdf", ".docx": "docx", ".md": "markdown", ".markdown": "markdown", ".mdx": "markdown",
             ".txt": "markdown", ".html": "html", ".htm": "html", ".og": "og"}


class UnsupportedFormat(ValueError):
    pass


def detect_format(filename: str, data: bytes) -> str:
    ext = PurePath(filename).suffix.lower()
    if data[:5] == b"%PDF-":
        return "pdf"
    if data[:2] == b"PK" and ext in {".docx", ""}:
        return "docx"
    if ext in SUPPORTED:
        return SUPPORTED[ext]
    head = data[:2048].decode("utf-8", errors="ignore").lower()
    if "<html" in head or "<!doctype html" in head:
        return "html"
    if re.search(r"^::node\[", data.decode("utf-8", errors="ignore"), re.M):
        return "og"
    raise UnsupportedFormat(f"Unsupported file type: {filename!r}. Supported: PDF, DOCX, Markdown, HTML, .og")


def _first_h1(text: str) -> str | None:
    m = re.search(r"^#\s+(.+)$", text, re.M)
    return m.group(1).strip() if m else None


def parse_document(filename: str, data: bytes, *, target_tokens: int = 120, max_tokens: int = 240) -> ParsedDocument:
    fmt = detect_format(filename, data)
    stem = PurePath(filename).stem or "document"
    warnings: list[dict] = []
    page_map = None
    page_count = None
    meta: dict = {}
    if fmt == "og":
        text = data.decode("utf-8", errors="replace").replace("\r\n", "\n")
        if is_og(text):
            return parse_og(text, filename, target_tokens=target_tokens, max_tokens=max_tokens)
        fmt_label = "og"
    elif fmt == "pdf":
        text, page_map, meta, page_count = pdf_to_markdown(data)
        fmt_label = "pdf"
    elif fmt == "docx":
        text, page_map, meta, page_count = docx_to_markdown(data)
        if page_count == 1 and len(page_map) == 1:
            page_map = None  # no explicit page information in the file
            page_count = None
        fmt_label = "docx"
    elif fmt == "html":
        text, meta, warnings = html_to_markdown(data)
        fmt_label = "html"
    else:
        text = data.decode("utf-8", errors="replace").replace("\r\n", "\n")
        fmt_label = "markdown"
    raw_keywords = meta.pop("keywords", None)
    meta, mw = sanitize_meta({k: v for k, v in meta.items() if v}, source=f"{fmt_label}.meta")
    if raw_keywords:
        meta["keywords"] = raw_keywords
    warnings += mw
    title = meta.get("title") if meta.get("title") and not str(meta.get("title")).startswith("[removed") else None
    title = title or _first_h1(text) or stem
    nodes, passages = sectionize(text, page_map=page_map, default_title=title if not _first_h1(text) else "Introduction",
                                 target_tokens=target_tokens, max_tokens=max_tokens)
    if "keywords" in meta and isinstance(meta["keywords"], str):
        from ..security import sanitize_keywords
        kws, kw_w = sanitize_keywords([k for k in re.split(r"[,;]", meta["keywords"]) if k.strip()], source=f"{fmt_label}.meta.keywords")
        meta["keywords"] = kws
        warnings += kw_w
    auto_keywords(nodes)
    edges = extract_edges(nodes)
    for n in nodes:
        warnings += scan_content(n.text, node_id=n.node_id)
    return ParsedDocument(title=title, source_format=fmt_label, text=text, meta=meta, nodes=nodes, passages=passages,
                          edges=edges, warnings=warnings, page_count=page_count)
