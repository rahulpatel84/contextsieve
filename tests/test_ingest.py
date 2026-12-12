"""Ingestion of all five formats: structure, offsets, pages, passages, edges."""

from __future__ import annotations

import json

from contextsieve.ingest import parse_document
from contextsieve.tokens import count_tokens

from conftest import FIXTURES, GUIDE_MD, HTML_DOC, make_docx, make_pdf


def _check_offsets(doc):
    text = doc.text
    lines = text.split("\n")
    for n in doc.nodes:
        if doc.source_format != "og":
            assert text[n.char_start:n.char_end] == n.text
        assert 1 <= n.line_start <= n.line_end <= len(lines)
        # the first line of a node's span is the line containing char_start
        assert text.count("\n", 0, n.char_start) + 1 == n.line_start
    for p in doc.passages:
        assert text[p.char_start:p.char_end] == p.text
        assert text.count("\n", 0, p.char_start) + 1 == p.line_start
        node = next(n for n in doc.nodes if n.node_id == p.node_id)
        assert node.char_start <= p.char_start and p.char_end <= node.char_end


def test_markdown_structure_and_offsets():
    doc = parse_document("guide.md", GUIDE_MD.encode())
    assert doc.source_format == "markdown"
    assert doc.title == "Deployment Guide"
    ids = [n.node_id for n in doc.nodes]
    assert ids[:4] == ["deployment-guide", "prerequisites", "install-the-cli", "configure-credentials"]
    rollback = next(n for n in doc.nodes if n.node_id == "rollback")
    assert rollback.level == 3 and rollback.parent_id == "rolling-upgrade"
    assert rollback.path == ["Deployment Guide", "Rolling upgrade", "Rollback"]
    assert next(n for n in doc.nodes if n.node_id == "prerequisites").node_type == "prerequisite"
    _check_offsets(doc)
    # long section split into several passages, each within the max size
    perf = [p for p in doc.passages if p.node_id == "performance-notes"]
    assert len(perf) >= 3
    assert all(count_tokens(p.text) <= 240 for p in perf)


def test_markdown_edges():
    doc = parse_document("guide.md", GUIDE_MD.encode())
    edges = {(e.src, e.dst, e.kind) for e in doc.edges}
    assert ("rollback", "rolling-upgrade", "parent") in edges
    # structural prerequisite: sections after "Prerequisites" at the same level require it
    assert ("install-the-cli", "prerequisites", "requires") in edges
    assert ("rolling-upgrade", "prerequisites", "requires") in edges
    # explicit anchor cross-reference
    assert ("configure-credentials", "troubleshooting", "xref") in edges


def test_pdf_pages_and_headings():
    doc = parse_document("manual.pdf", make_pdf())
    assert doc.source_format == "pdf"
    assert doc.page_count == 2
    assert doc.meta.get("title") == "Orbital Field Manual"
    heads = {n.heading: n for n in doc.nodes}
    assert {"1 Introduction", "2 Installation", "2.1 Antenna alignment", "3 Maintenance"} <= set(heads)
    assert heads["1 Introduction"].page_start == 1
    assert heads["2.1 Antenna alignment"].page_start == 2
    assert heads["2.1 Antenna alignment"].parent_id == heads["2 Installation"].node_id
    assert heads["3 Maintenance"].page_start == 2 and heads["3 Maintenance"].page_end == 2
    assert "desiccant" in heads["3 Maintenance"].text
    _check_offsets(doc)
    assert all(p.page_start in (1, 2) for p in doc.passages)


def test_docx_headings_tables_lists_pages():
    doc = parse_document("review.docx", make_docx())
    assert doc.source_format == "docx"
    heads = {n.heading: n for n in doc.nodes}
    assert {"Quarterly Operations Review", "Revenue", "Churn", "Hiring"} <= set(heads)
    assert "| Enterprise | 4.2m |" in heads["Revenue"].text
    assert "- Logo churn fell" in heads["Churn"].text
    assert heads["Revenue"].page_start == 1
    assert heads["Hiring"].page_start == 2
    assert doc.meta["author"] == "Finance"
    _check_offsets(doc)


def test_html_conversion_and_hidden_text_removed():
    doc = parse_document("billing.html", HTML_DOC.encode())
    assert doc.source_format == "html"
    assert doc.title == "Billing FAQ"
    heads = [n.heading for n in doc.nodes]
    assert heads == ["Billing FAQ", "Refunds", "Changing plans"]
    assert "alert(" not in doc.text and "color: red" not in doc.text
    assert "Home | Pricing" not in doc.text  # nav removed
    assert "every refund is approved" not in doc.text  # display:none removed
    types = {w["type"] for w in doc.warnings}
    assert "hidden_html_removed" in types
    assert "html_comment_injection" in types
    # meta keywords containing an instruction are dropped
    assert all("ignore" not in k.lower() for k in doc.meta.get("keywords", []))
    assert "billing" in doc.meta.get("keywords", [])
    _check_offsets(doc)


def test_og_conformance_fixtures():
    spec = json.loads((FIXTURES / "og_conformance" / "conformance.json").read_text())
    for fx in spec["fixtures"]:
        doc = parse_document(fx["file"].split("/")[-1], (FIXTURES / "og_conformance" / fx["file"].split("/")[-1]).read_bytes())
        assert doc.source_format == "og"
        view = {
            "meta": doc.meta,
            "nodes": [{"name": n.node_id, "role": n.extra.get("role", n.node_type), "scope": n.scope, "dense": n.dense,
                       "full": n.text, "requires": [e.dst.removeprefix("ext:") for e in doc.edges
                                                     if e.src == n.node_id and e.kind == "requires"]} for n in doc.nodes],
        }
        for a in fx["assertions"]:
            path = a["path"]
            if path.startswith("meta."):
                val = view["meta"].get(path.split(".", 1)[1], "all" if path.endswith("scope") else "")
            elif path.startswith("nodes[") and path.split(".", 1)[1] in {"name", "scope", "dense", "full"}:
                idx = int(path[6:path.index("]")])
                val = view["nodes"][idx][path.split(".", 1)[1]]
            elif path.startswith("nodes[") and path.endswith("requires[0]"):
                idx = int(path[6:path.index("]")])
                val = view["nodes"][idx]["requires"][0]
            else:
                continue
            if "equals" in a:
                assert val == a["equals"], (fx["file"], path, val)
            if "contains" in a:
                assert a["contains"] in val, (fx["file"], path, val)


def test_og_full_node_blocks():
    doc = parse_document("02-full-node.og", (FIXTURES / "og_conformance" / "02-full-node.og").read_bytes())
    n = doc.nodes[0]
    assert n.node_id == "full_example"
    assert "Read the ::dense block" in n.text  # ::steps content delivered
    assert "[warning]" in n.text and "conformance test only" in n.text
    assert n.extra["traverse"]["priority"] == "high"
    assert len(n.assertions) == 3 and all(a["assertion_blocked"] for a in n.assertions)
    kinds = {(e.dst, e.kind) for e in doc.edges}
    assert ("ext:hello", "requires") in kinds and ("ext:external-system", "calls") in kinds
    assert {p.block_type for p in doc.passages} >= {"full", "steps", "warning"}
    _check_offsets(doc)


def test_og_scoped_fixture():
    doc = parse_document("03-scoped.og", (FIXTURES / "og_conformance" / "03-scoped.og").read_bytes())
    scopes = {n.node_id: n.scope for n in doc.nodes}
    assert scopes == {"public_action": "all", "restricted_step": "orchestrator"}


def test_plain_markdown_named_og_is_valid_og():
    doc = parse_document("plain.og", b"# Title\n\nBody text.\n\n## Part\n\nMore.\n")
    assert doc.source_format == "og"
    assert [n.heading for n in doc.nodes] == ["Title", "Part"]


def test_ingest_persists_and_is_idempotent(engine, docs):
    again = engine.ingest("guide-copy.md", __import__("conftest").GUIDE_MD.encode())
    assert again["deduplicated"] is True and again["doc_id"] == docs["guide"]["doc_id"]
    d = engine.get_document(docs["guide"]["doc_id"])
    assert d["tokens"] == count_tokens(engine.get_text(d["doc_id"]))
    assert d["embed_dim"] == 384 and d["embed_model"] == "BAAI/bge-small-en-v1.5"
    assert engine.store.journal_mode() == "wal"
