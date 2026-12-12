"""Hybrid retrieval, passage delivery, prerequisites, session dedup, fallback, canonical packing."""

from __future__ import annotations

import re

import pytest

from contextsieve.tokens import count_tokens


def test_bm25_exact_identifier(engine, docs):
    r = engine.search("ERR_4821", doc_ids=[docs["guide"]["doc_id"]], mode="section", dense_weight=0)
    assert r["results"][0]["node_id"] == "error-codes"
    assert r["results"][0]["scores"]["bm25_rank"] == 1


def test_dense_semantic_match_without_lexical_overlap(engine, docs):
    q = "a colleague cannot remember their login password"
    guide = [docs["guide"]["doc_id"]]
    dense = engine.search(q, doc_ids=guide, mode="section", bm25_weight=0, heading_boost=0)
    assert dense["metrics"]["dense_used"] is True
    assert dense["results"][0]["node_id"] == "password-reset"
    hybrid = engine.search(q, doc_ids=guide, mode="section")
    assert "password-reset" in [x["node_id"] for x in hybrid["results"][:2]]
    s = hybrid["results"][0]["scores"]
    assert "fused" in s and "dense_rank" in s


def test_hybrid_rrf_combines_both_signals(engine, docs):
    r = engine.search("how do I roll back a failed upgrade", doc_ids=[docs["guide"]["doc_id"]], mode="section")
    top = r["results"][0]
    assert top["node_id"] == "rollback"
    assert top["scores"].get("bm25_rank") is not None and top["scores"].get("dense_rank") is not None
    expected = 1 / (60 + top["scores"]["bm25_rank"]) + 1 / (60 + top["scores"]["dense_rank"])
    assert top["scores"]["fused"] >= round(expected, 6) - 1e-6


def test_search_latency_is_fast(engine, docs):
    engine.search("warm up", doc_ids=[docs["guide"]["doc_id"]])
    lat = [engine.search("configure the deployer token", doc_ids=[docs["guide"]["doc_id"]])["metrics"]["latency_ms"]
           for _ in range(10)]
    assert sorted(lat)[len(lat) // 2] < 250  # sub-second, local CPU, no LLM call


def test_passage_vs_section_delivery(engine, docs):
    g = [docs["guide"]["doc_id"]]
    q = "cl100k_base token counts offsets ingestion worker"
    sec = engine.resolve(q, doc_ids=g, mode="section", top_k=1, include_prereqs=False, fallback=False)
    pas = engine.resolve(q, doc_ids=g, mode="passage", top_k=1, include_prereqs=False, fallback=False)
    assert sec["items"][0]["kind"] == "node" and pas["items"][0]["kind"] == "passage"
    assert pas["items"][0]["node_id"] == sec["items"][0]["node_id"] == "performance-notes"
    assert pas["metrics"]["tokens_delivered"] < sec["metrics"]["tokens_delivered"]
    c = pas["citations"][0]
    text = engine.get_text(g[0])
    assert text[c["char_start"]:c["char_end"]] == pas["items"][0]["text"]
    assert text.count("\n", 0, c["char_start"]) + 1 == c["line_start"]


def test_prerequisites_are_included(engine, docs):
    r = engine.resolve("install the orbital CLI binary on PATH", doc_ids=[docs["guide"]["doc_id"]], mode="section",
                       top_k=1, fallback=False)
    roles = {(it["node_id"], it["role"]) for it in r["items"]}
    assert ("install-the-cli", "match") in roles
    assert ("prerequisites", "prerequisite") in roles
    no = engine.resolve("install the orbital CLI binary on PATH", doc_ids=[docs["guide"]["doc_id"]], mode="section",
                        top_k=1, fallback=False, include_prereqs=False)
    assert {it["node_id"] for it in no["items"]} == {"install-the-cli"}


def test_session_dedup_multi_turn(engine, docs):
    g = [docs["guide"]["doc_id"]]
    sid = "dedup-session"
    t1 = engine.resolve("rolling upgrade zero downtime", doc_ids=g, session_id=sid, fallback=False)
    assert t1["turn"] == 1 and t1["metrics"]["dedup_tokens_saved"] == 0 and t1["items"]
    first_ids = {it["unit_id"] for it in t1["items"]}
    t2 = engine.resolve("rolling upgrade zero downtime", doc_ids=g, session_id=sid, fallback=False)
    assert t2["turn"] == 2
    assert t2["items"] == [] and t2["packed_context"] == "" and t2["metrics"]["tokens_delivered"] == 0
    assert set(t2["metrics"]["already_delivered_ids"]) == first_ids
    assert t2["metrics"]["dedup_tokens_saved"] == sum(it["tokens"] for it in t1["items"])
    t3 = engine.resolve("rollback to previous release", doc_ids=g, session_id=sid, fallback=False)
    assert not ({it["unit_id"] for it in t3["items"]} & first_ids)
    # dedup off re-sends the same content
    t4 = engine.resolve("rolling upgrade zero downtime", doc_ids=g, session_id=sid, fallback=False, dedup=False)
    assert {it["unit_id"] for it in t4["items"]} == first_ids
    s = engine.get_session(sid)
    assert s["turns"] == 4 and s["dedup_tokens_saved"] >= t2["metrics"]["dedup_tokens_saved"]
    assert engine.delete_session(sid) and pytest.raises(KeyError, engine.get_session, sid)


def test_section_then_passage_dedup_granularity(engine, docs):
    g = [docs["guide"]["doc_id"]]
    sid = "gran-session"
    engine.resolve("performance notes ingestion", doc_ids=g, session_id=sid, mode="section", top_k=1, fallback=False,
                   include_prereqs=False)
    r = engine.resolve("cl100k_base offsets", doc_ids=g, session_id=sid, mode="passage", top_k=2, fallback=False,
                       include_prereqs=False)
    assert all(it["node_id"] != "performance-notes" for it in r["items"])
    assert any(x.startswith("performance-notes#") for x in r["metrics"]["already_delivered_ids"])


def test_short_document_fallback(engine, docs):
    r = engine.resolve("where is the coffee machine", doc_ids=[docs["short"]["doc_id"]])
    assert r["metrics"]["fallback_reason"] == "short_document"
    assert [it["kind"] for it in r["items"]] == ["document"]
    assert engine.get_text(docs["short"]["doc_id"]).strip() in r["packed_context"]
    off = engine.resolve("where is the coffee machine", doc_ids=[docs["short"]["doc_id"]], fallback=False)
    assert off["metrics"]["fallback_reason"] is None and all(it["kind"] != "document" for it in off["items"])
    # threshold is configurable
    hi = engine.resolve("coffee", doc_ids=[docs["short"]["doc_id"]], short_doc_tokens=5, coverage_threshold=1.5)
    assert hi["metrics"]["fallback_reason"] is None


def test_high_coverage_fallback(engine, docs):
    two = [docs["two"]["doc_id"]]
    assert docs["two"]["tokens"] > 1200
    r = engine.resolve("ingestion worker token counts", doc_ids=two, mode="section", top_k=3)
    assert r["metrics"]["fallback_reason"] == "high_coverage"
    assert [it["kind"] for it in r["items"]] == ["document"]
    low = engine.resolve("ingestion worker token counts", doc_ids=two, mode="passage", top_k=1)
    assert low["metrics"]["fallback_reason"] is None


def test_fallback_respects_session_dedup(engine, docs):
    s = [docs["short"]["doc_id"]]
    sid = "fb-session"
    a = engine.resolve("coffee", doc_ids=s, session_id=sid)
    b = engine.resolve("descale", doc_ids=s, session_id=sid)
    assert a["items"] and b["items"] == []
    assert b["metrics"]["dedup_tokens_saved"] == docs["short"]["tokens"]


def test_canonical_packing_is_deterministic(engine, docs):
    g = [docs["guide"]["doc_id"]]
    q = "deployer token rotation and authentication failures"
    a = engine.resolve(q, doc_ids=g, top_k=4, fallback=False)
    b = engine.resolve(q, doc_ids=g, top_k=4, fallback=False)
    assert a["packed_context"] == b["packed_context"] and a["cache"]["prefix_hash"] == b["cache"]["prefix_hash"]
    starts = [c["char_start"] for c in a["citations"]]
    assert starts == sorted(starts)  # document order, not score order
    # the same items packed in a different order produce byte-identical context
    packed_rev, _ = engine.pack(list(reversed([dict(it, char_start=it["citation"]["char_start"]) for it in a["items"]])))
    assert packed_rev == a["packed_context"]
    header = engine.doc_header(engine.get_document(g[0]))
    assert a["packed_context"].startswith(header)
    # stable header prefix across turns of a session
    t1 = engine.resolve("rolling upgrade", doc_ids=g, session_id="cache-s", fallback=False)
    t2 = engine.resolve("error codes quota", doc_ids=g, session_id="cache-s", fallback=False)
    assert t1["packed_context"].split("\n", 1)[0] == t2["packed_context"].split("\n", 1)[0] == header


def test_multi_document_ordering(engine, docs):
    ids = [docs["guide"]["doc_id"], docs["pdf"]["doc_id"]]
    r = engine.resolve("antenna alignment and rolling upgrades", doc_ids=ids, top_k=6, fallback=False)
    doc_order = [m.group(1) for m in re.finditer(r'<document id="([^"]+)"', r["packed_context"])]
    assert doc_order == sorted(doc_order)


def test_telemetry_fields_and_exact_tokens(engine, docs):
    g = [docs["pdf"]["doc_id"]]
    r = engine.resolve("replace the desiccant pack", doc_ids=g, fallback=False)
    m = r["metrics"]
    for k in ("tokens_delivered", "whole_doc_tokens", "reduction_pct", "latency_ms", "dedup_tokens_saved", "fallback_reason"):
        assert k in m
    assert m["tokens_delivered"] == count_tokens(r["packed_context"])
    assert m["whole_doc_tokens"] == docs["pdf"]["tokens"]
    assert m["reduction_pct"] == round(100 * (1 - m["tokens_delivered"] / m["whole_doc_tokens"]), 2)
    c = next(c for c in r["citations"] if c["heading"] == "3 Maintenance")
    for k in ("doc_id", "node_id", "heading", "page_start", "page_end", "line_start", "line_end", "char_start", "char_end"):
        assert k in c
    assert c["page_start"] == 2


def test_role_scope_filtering(engine, docs):
    d = [docs["03-scoped"]["doc_id"]]
    worker = engine.search("restricted privileged orchestrator", doc_ids=d, mode="section")
    assert all(x["node_id"] != "restricted_step" for x in worker["results"])
    orch = engine.search("restricted privileged orchestrator", doc_ids=d, mode="section", role="orchestrator")
    assert orch["results"][0]["node_id"] == "restricted_step"
    fb = engine.resolve("anything", doc_ids=d)
    assert "orchestrator role" not in fb["packed_context"]  # whole-file fallback still hides restricted nodes


def test_read_section_dedup(engine, docs):
    g = docs["guide"]["doc_id"]
    a = engine.read_section(g, "error-codes", session_id="rs")
    assert not a["already_delivered"] and "ERR_4821" in a["packed_context"]
    b = engine.read_section(g, "error-codes", session_id="rs")
    assert b["already_delivered"] and b["packed_context"] == "" and b["metrics"]["dedup_tokens_saved"] > 0
    c = engine.read_section(g, "error-codes", session_id="rs", force=True)
    assert "ERR_4821" in c["packed_context"]


def test_bm25_only_mode_when_dense_disabled(engine, docs):
    r = engine.search("rollback", doc_ids=[docs["guide"]["doc_id"]], dense_weight=0)
    assert r["metrics"]["dense_used"] is False
    assert all("dense_rank" not in x["scores"] for x in r["results"])
