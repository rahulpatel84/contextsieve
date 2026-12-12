"""Builds PageIndex trees offline (pageindex.page_index_md.md_to_tree, no LLM) and runs a
structural title-matching traversal. Invoked from run_benchmarks.py inside .pageindex_venv.

PageIndex's own retrieval step is LLM reasoning over the tree. No LLM key is configured, so this
runner substitutes a deterministic title-keyword traversal and the results are labelled
"structural-only". Tree building is PageIndex's real code; node selection is not.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
import time
from pathlib import Path

STOP = set("a an and are as at be by can do does for from has have how i in is it its of on or should the this to what when where which who why with you your many much".split())


def terms(s: str) -> set[str]:
    out = set()
    for t in re.findall(r"[a-z0-9]+", s.lower()):
        if t in STOP or len(t) < 2:
            continue
        out.add(t[:-1] if len(t) > 4 and t.endswith("s") else t)
    return out


def flatten(nodes, path=()):
    for n in nodes:
        title = n.get("title", "")
        yield {"title": title, "path": path + (title,), "text": n.get("text", ""), "node_id": n.get("node_id")}
        yield from flatten(n.get("nodes", []) or [], path + (title,))


def select(flat, query: str, k: int):
    q = terms(query)
    scored = []
    for i, n in enumerate(flat):
        own = terms(n["title"])
        anc = terms(" ".join(n["path"][:-1]))
        s = 2.0 * len(q & own) + 0.5 * len(q & anc)
        scored.append((s, -i, n))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    picked = [n for s, _, n in scored[:k] if s > 0]
    return picked


def main() -> int:
    job = json.loads(Path(sys.argv[1]).read_text())
    from pageindex.page_index_md import md_to_tree

    reps = int(job.get("repeats", 5))
    out = {"docs": {}}
    for key, spec in job["docs"].items():
        t0 = time.perf_counter()
        tree = asyncio.run(md_to_tree(spec["md_path"], if_add_node_summary="no", if_add_node_text="yes", if_add_node_id="yes"))
        build_ms = (time.perf_counter() - t0) * 1e3
        flat = list(flatten(tree.get("structure", [])))
        res = {}
        for qid, q in spec["queries"].items():
            select(flat, q, 3)
            lat = []
            for _ in range(reps):
                t1 = time.perf_counter()
                picked = select(flat, q, 3)
                lat.append((time.perf_counter() - t1) * 1e3)
            res[qid] = {"titles": [p["title"] for p in picked], "texts": [p["text"] for p in picked], "latency_ms_runs": lat}
        out["docs"][key] = {"tree_nodes": len(flat), "build_ms": build_ms, "queries": res}
    Path(sys.argv[2]).write_text(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
