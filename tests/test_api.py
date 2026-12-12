"""REST API endpoints and static UI serving."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from contextsieve.api import create_app

from conftest import FIXTURES, GUIDE_MD, HTML_DOC, make_docx, make_pdf


@pytest.fixture(scope="module")
def client(engine):
    return TestClient(create_app(engine))


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["journal_mode"] == "wal" and body["embeddings"] is True


@pytest.mark.parametrize("name,data,fmt", [
    ("guide.md", GUIDE_MD.encode(), "markdown"),
    ("manual.pdf", None, "pdf"),
    ("review.docx", None, "docx"),
    ("billing.html", HTML_DOC.encode(), "html"),
    ("02-full-node.og", (FIXTURES / "og_conformance" / "02-full-node.og").read_bytes(), "og"),
])
def test_upload_all_formats(client, name, data, fmt):
    if data is None:
        data = make_pdf() if fmt == "pdf" else make_docx()
    r = client.post("/api/documents", files={"file": (name, data)})
    assert r.status_code == 201, r.text
    d = r.json()
    assert d["source_format"] == fmt and d["node_count"] >= 1 and d["passage_count"] >= 1 and d["tokens"] > 0
    listed = {x["doc_id"] for x in client.get("/api/documents").json()["documents"]}
    assert d["doc_id"] in listed


def test_document_inspection_endpoints(client):
    d = client.post("/api/documents", files={"file": ("guide.md", GUIDE_MD.encode())}).json()
    did = d["doc_id"]
    assert client.get(f"/api/documents/{did}").json()["title"] == "Deployment Guide"
    nodes = client.get(f"/api/documents/{did}/nodes").json()["nodes"]
    assert nodes[0]["citation"]["doc_id"] == did and "embedding" not in nodes[0] and "terms" not in nodes[0]
    ps = client.get(f"/api/documents/{did}/passages", params={"node_id": "rollback"}).json()["passages"]
    assert ps and all(p["node_id"] == "rollback" for p in ps)
    edges = client.get(f"/api/documents/{did}/edges").json()["edges"]
    assert any(e["kind"] == "requires" for e in edges)
    assert client.get(f"/api/documents/{did}/warnings").status_code == 200
    og = client.get(f"/api/documents/{did}/export.og")
    assert og.status_code == 200 and og.text.startswith("::meta") and "attachment" in og.headers["content-disposition"]
    node = client.get(f"/api/documents/{did}/nodes/rollback").json()
    assert "orbital rollback" in node["packed_context"]
    assert client.get(f"/api/documents/{did}/text").text.startswith("# Deployment Guide")


def test_search_resolve_sessions(client):
    did = client.post("/api/documents", files={"file": ("guide.md", GUIDE_MD.encode())}).json()["doc_id"]
    s = client.post("/api/search", json={"query": "rollback failed upgrade", "doc_ids": [did], "mode": "section"}).json()
    assert s["results"][0]["node_id"] == "rollback"
    body = {"query": "rolling upgrade zero downtime", "doc_ids": [did], "session_id": "api-s", "fallback": False}
    r1 = client.post("/api/resolve", json=body).json()
    r2 = client.post("/api/resolve", json=body).json()
    assert r1["metrics"]["tokens_delivered"] > 0 and r2["metrics"]["tokens_delivered"] == 0
    assert r2["metrics"]["dedup_tokens_saved"] > 0
    sess = client.get("/api/sessions/api-s").json()
    assert sess["turns"] == 2 and sess["item_count"] == len(r1["items"])
    assert any(x["session_id"] == "api-s" for x in client.get("/api/sessions").json()["sessions"])
    assert client.delete("/api/sessions/api-s").status_code == 200
    assert client.get("/api/sessions/api-s").status_code == 404
    rs = client.post("/api/read_section", json={"doc_id": did, "node_id": "error-codes"}).json()
    assert "ERR_4821" in rs["packed_context"]


def test_metrics_endpoint(client):
    m = client.get("/api/metrics").json()
    ep = m["endpoints"]["resolve"]
    assert ep["count"] > 0 and ep["latency_p50_ms"] is not None and ep["latency_p95_ms"] >= ep["latency_p50_ms"]
    assert m["storage"]["journal_mode"] == "wal"
    assert m["recent"] and "latency_ms" in m["recent"][0]


def test_benchmarks_endpoint(client, settings):
    assert client.get("/api/benchmarks").json()["status"] == "pending"
    p = Path(settings.benchmarks_dir) / "phase2.json"
    p.write_text(json.dumps({"rows": [{"method": "full_file", "accuracy": 0.5}]}))
    try:
        b = client.get("/api/benchmarks").json()
        assert b["status"] == "ready" and b["results"][0]["data"]["rows"][0]["method"] == "full_file"
    finally:
        p.unlink()


def test_errors(client):
    assert client.get("/api/documents/doc_missing").status_code == 404
    assert client.post("/api/resolve", json={"query": "x", "doc_ids": ["doc_missing"]}).status_code == 404
    assert client.post("/api/documents", files={"file": ("x.exe", b"MZ\x00\x01binary")}).status_code == 415
    assert client.post("/api/documents", files={"file": ("e.md", b"")}).status_code == 400
    assert client.post("/api/search", json={"query": ""}).status_code == 422
    assert client.post("/api/resolve", json={"query": "x", "mode": "bogus"}).status_code == 422


def test_delete_document(client):
    did = client.post("/api/documents", files={"file": ("del.md", b"# Delete me\n\nTemporary.\n")}).json()["doc_id"]
    assert client.delete(f"/api/documents/{did}").status_code == 200
    assert client.get(f"/api/documents/{did}").status_code == 404
    assert client.delete(f"/api/documents/{did}").status_code == 404


def test_static_ui_served(client, settings):
    index = Path(settings.static_dir) / "index.html"
    if not index.exists():
        pytest.skip("web UI not built")
    r = client.get("/")
    assert r.status_code == 200 and "<div id=\"root\">" in r.text
    assert client.get("/inspector").status_code == 200  # SPA fallback
    asset = next((Path(settings.static_dir) / "assets").glob("*.js")).name
    assert client.get(f"/assets/{asset}").status_code == 200
    assert client.get("/api/nope").status_code == 404
