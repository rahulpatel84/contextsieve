"""Runs Hachi's own retrieval engine (vendored copy, isolated venv) and emits JSON.

Invoked by run_benchmarks.py as:  .hachi_venv/bin/python runners/hachi_runner.py <job.json> <out.json>
Only engine calls are timed (time.perf_counter). Token counting happens in the parent process
with tiktoken so every method is measured with the same tokenizer.
"""

from __future__ import annotations

import json
import logging
import statistics
import sys
import time
from pathlib import Path


class _Count(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.quarantined = 0
        self.warnings = 0

    def emit(self, record: logging.LogRecord) -> None:
        self.warnings += 1
        if "quarantined" in record.getMessage():
            self.quarantined += 1


def three_pass(engine, query: str, top_k: int, resolve_n: int) -> dict:
    t0 = time.perf_counter()
    results = engine.search(query)
    t1 = time.perf_counter()
    names = [r["name"] for r in results]
    cands = names[:top_k]
    peek = engine.peek(cands) if cands else {}
    t2 = time.perf_counter()
    resolved = [engine.resolve_node(n) for n in cands[:resolve_n]]
    t3 = time.perf_counter()
    return {
        "ranking": names[:50],
        "n_results": len(results),
        "pass1": json.dumps(results[:top_k]),
        "pass2": json.dumps(peek) if cands else "",
        "pass3": resolved,
        "ms": {"search": (t1 - t0) * 1e3, "peek": (t2 - t1) * 1e3, "resolve": (t3 - t2) * 1e3, "total": (t3 - t0) * 1e3},
    }


def timed(engine, query: str, top_k: int, resolve_n: int, repeats: int) -> dict:
    three_pass(engine, query, top_k, resolve_n)  # warm-up
    runs = [three_pass(engine, query, top_k, resolve_n) for _ in range(repeats)]
    first = runs[0]
    first["latency_ms_runs"] = [r["ms"]["total"] for r in runs]
    first["deterministic"] = all(r["pass1"] == first["pass1"] and r["pass3"] == first["pass3"] for r in runs)
    return first


def main() -> int:
    job = json.loads(Path(sys.argv[1]).read_text())
    from hachi.og_engine.engine import SkillEngine

    counter = _Count()
    logging.getLogger().addHandler(counter)
    out: dict = {"mode": job["mode"]}
    reps = int(job.get("repeats", 5))
    if job["mode"] == "track_a":
        sys.path.insert(0, job["hachi_root"])
        from benchmarks.og_bench.metrics import compute_m1, load_probes  # Hachi's own metric code

        eng = SkillEngine()
        t0 = time.perf_counter()
        eng.load_directory(Path(job["skills_dir"]))
        out["load_ms"] = (time.perf_counter() - t0) * 1e3
        out["node_count"] = eng.node_count
        probes = load_probes(Path(job["probes"]))
        m1 = compute_m1(eng, probes)
        out["hachi_compute_m1"] = {k: getattr(m1, k) for k in ("p_at_1", "p_at_5", "r_at_5", "mrr", "fpr_negative", "n_queries", "n_negative")}
        out["probes"] = {}
        for p in probes:
            out["probes"][p["id"]] = timed(eng, p["query"], 5, 1, reps)
    elif job["mode"] == "track_b":
        out["docs"] = {}
        for doc_key, spec in job["docs"].items():
            counter.quarantined = 0
            eng = SkillEngine()
            t0 = time.perf_counter()
            eng.load_file(Path(spec["og_path"]))
            load_ms = (time.perf_counter() - t0) * 1e3
            res = {}
            for qid, q in spec["queries"].items():
                res[qid] = timed(eng, q, 5, 3, reps)
            out["docs"][doc_key] = {"node_count": eng.node_count, "load_ms": load_ms,
                                    "quarantined_nodes": counter.quarantined, "queries": res}
    else:
        raise SystemExit("unknown mode")
    Path(sys.argv[2]).write_text(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
