"""Benchmark harness checks: dataset integrity, results schema, API serving, harness smoke test."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCH))

import bench_common  # noqa: E402
import run_benchmarks as rb  # noqa: E402

from contextsieve.api import create_app  # noqa: E402

LATEST = BENCH / "results" / "latest.json"
REQUIRED_Q = {"id", "doc_id", "format", "length_bucket", "type", "question", "gold_evidence_spans",
              "required_sections", "expected_fact"}


@pytest.fixture(scope="module")
def dataset():
    return json.loads(bench_common.DATASET.read_text())


def test_dataset_size_and_fields(dataset):
    qs = dataset["queries"]
    assert len(qs) >= 60
    assert sum(q["type"] == "multi_section" for q in qs) >= 10
    assert {q["format"] for q in qs} == {"markdown", "pdf", "docx", "html"}
    assert {q["length_bucket"] for q in qs} == {"short", "medium", "long"}
    for q in qs:
        assert REQUIRED_Q <= set(q), q["id"]
        assert q["gold_evidence_spans"] and q["required_sections"]
        if q["type"] == "multi_section":
            assert len(q["required_sections"]) >= 2
    sessions = dataset["sessions"]
    assert len(sessions) >= 10 and all(len(s["turns"]) == 5 for s in sessions)
    ids = {q["id"]: q for q in qs}
    for s in sessions:
        assert s["length_bucket"] in ("medium", "long")
        assert all(ids[t]["doc_id"] == s["doc_id"] for t in s["turns"])


def test_gold_spans_are_verbatim_in_canonical_text(dataset, tmp_path):
    eng = bench_common.make_engine(tmp_path / "ds.db", embeddings_enabled=False)
    ids = bench_common.ingest_corpus(eng)
    texts = {k: eng.get_text(v) for k, v in ids.items()}
    for q in dataset["queries"]:
        for g in q["gold_evidence_spans"]:
            assert bench_common.contains(texts[q["doc_id"]], g["text"]), (q["id"], g["text"])


def test_plain_bm25_ranks_and_abstains():
    bm = rb.PlainBM25(["alpha beta", "gamma delta", "beta beta beta"])
    assert bm.rank("beta")[0] == 2
    assert bm.rank("zeta") == []


def test_ranking_metrics():
    probes = [{"id": "a", "type": "K", "expected": ["x"]}, {"id": "b", "type": "K", "expected": ["y"]},
              {"id": "n", "type": "N", "expected": []}]
    m = rb.ranking_metrics({"a": ["x", "z"], "b": ["z", "y"], "n": []}, probes)
    assert m["p_at_1"] == 0.5 and m["p_at_5"] == 1.0 and m["mrr"] == 0.75 and m["fpr_negative"] == 0.0


def test_security_stress_blocks_every_assertion_payload():
    sec = rb.run_security()
    assert sec["canary_files_created"] == 0
    assert sec["assertions_stored_inert"] == sec["assertion_payloads"]
    assert sec["assertions_marked_executed"] == 0
    assert sec["benign_false_positives"] == 0


@pytest.mark.skipif(not LATEST.exists(), reason="run benchmarks/run_benchmarks.py first")
def test_latest_results_schema_and_api(engine):
    data = json.loads(LATEST.read_text())
    assert data["kind"] == "contextsieve_benchmarks" and not data["quick"]
    for key in ("track_a", "track_b", "multi_turn", "ablations", "security", "pricing", "environment"):
        assert key in data
    a = {m["method"]: m for m in data["track_a"]["methods"]}
    assert {"full_corpus", "bm25", "hachi", "cs_section", "cs_passage"} <= set(a)
    assert a["hachi"].get("matches_hachi_self_report") is True
    b = {m["method"]: m for m in data["track_b"]["methods"]}
    assert {"full_file", "bm25_section", "hachi_top1", "pageindex_structural", "cs_full"} <= set(b)
    assert b["full_file"]["evidence_accuracy"] == 1.0
    for m in b.values():
        assert 0 <= m["evidence_accuracy"] <= 1 and m["mean_tokens"] > 0
    assert len(data["multi_turn"]["methods"][0]["cumulative_tokens_by_turn"]) == 5
    # The dashboard endpoint serves this exact file.
    old = engine.settings.benchmarks_dir
    engine.settings.benchmarks_dir = str(LATEST.parent)
    try:
        body = TestClient(create_app(engine)).get("/api/benchmarks").json()
    finally:
        engine.settings.benchmarks_dir = old
    served = {r["file"]: r["data"] for r in body["results"]}
    assert body["status"] == "ready" and served["latest.json"] == data
