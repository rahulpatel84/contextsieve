"""Empirical check of the multi-turn token bound (paper, Theorem 1).

For each of the benchmark's 10 five-turn sessions this replays the questions through resolve() with and without
session deduplication and records, per turn, the content tokens (sum of the delivered units' own token counts) and
the packed tokens (what the model is billed: content plus document header and per-unit citation headers).

    venv/bin/python benchmarks/verify_bound.py        # writes benchmarks/results/bound_check.json
"""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

from bench_common import BENCH, DATASET, WORK, ingest_corpus, make_engine

from contextsieve.tokens import count_tokens  # noqa: E402

OUT = BENCH / "results" / "bound_check.json"


def main() -> int:
    ds = json.loads(DATASET.read_text())
    qmap = {q["id"]: q for q in ds["queries"]}
    db = WORK / "bound_check.db"
    WORK.mkdir(parents=True, exist_ok=True)
    for suffix in ("", "-wal", "-shm"):
        Path(str(db) + suffix).unlink(missing_ok=True)
    eng = make_engine(db)
    ids = ingest_corpus(eng)
    nonce = uuid.uuid4().hex[:8]
    rows = []
    for s in ds["sessions"]:
        did = ids[s["doc_id"]]
        doc = eng.get_document(did)
        passages = eng.passages(did)
        tau_doc = int(doc["tokens"])
        tau_passages = sum(int(p["tokens"]) for p in passages)
        row = {"id": s["id"], "doc_id": s["doc_id"], "tau_doc": tau_doc, "tau_passages": tau_passages}
        for method in ("dedup", "nodedup"):
            sid = f"bound-{nonce}-{s['id']}-{method}"
            content, packed, units = [], [], []
            for qid in s["turns"]:
                r = eng.resolve(qmap[qid]["question"], doc_ids=[did], session_id=sid, dedup=(method == "dedup"), record=False)
                content.append(sum(int(it["tokens"]) for it in r["items"]))
                packed.append(count_tokens(r["packed_context"]) if r["items"] else 0)
                units.append([it["unit_id"] for it in r["items"]])
            eng.delete_session(sid)
            row[method] = {"content_by_turn": content, "packed_by_turn": packed, "content_total": sum(content),
                           "packed_total": sum(packed), "units_by_turn": units}
        flat = [u for turn in row["dedup"]["units_by_turn"] for u in turn]
        row["dedup_units_pairwise_distinct"] = len(flat) == len(set(flat))
        rows.append(row)
    out = {"schema_version": 1, "kind": "contextsieve_bound_check", "sessions": rows,
           "note": "content = sum of delivered units' token counts; packed = tiktoken cl100k_base of the packed context."}
    OUT.write_text(json.dumps(out, indent=1))
    for r in rows:
        print(r["id"], r["doc_id"], "tau_doc", r["tau_doc"], "tau_P", r["tau_passages"], "content", r["dedup"]["content_total"],
              "packed", r["dedup"]["packed_total"], "nodedup_content", r["nodedup"]["content_total"], r["dedup_units_pairwise_distinct"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
