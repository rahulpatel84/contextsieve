"""ContextSieve engine: ingestion, pre-indexing, hybrid retrieval, sessions, packing and telemetry.

No language-model call happens on lookup: ranking is BM25 + local dense vectors fused with RRF.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .config import Settings
from .embed import Embedder
from .index import UnitSet, rrf_fuse
from .ingest import parse_document
from .ingest.og import export_og
from .store import Store
from .textutil import tokenize
from .tokens import count_tokens

DOC_ITEM = "__doc__"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _blob(v: np.ndarray | None) -> bytes | None:
    return None if v is None else np.asarray(v, dtype=np.float32).tobytes()


class NotFound(KeyError):
    pass


class DocIndex:
    """Everything needed to serve one document from memory."""

    def __init__(self, doc: dict[str, Any], nodes: list[dict[str, Any]], passages: list[dict[str, Any]],
                 edges: list[dict[str, Any]]) -> None:
        self.doc = doc
        self.nodes = nodes
        self.passages = passages
        self.edges = edges
        self.node_by_id = {n["node_id"]: n for n in nodes}
        self.passage_by_id = {p["passage_id"]: p for p in passages}
        self.passages_by_node: dict[str, list[dict[str, Any]]] = {}
        for p in passages:
            self.passages_by_node.setdefault(p["node_id"], []).append(p)
        self.requires: dict[str, list[str]] = {}
        for e in edges:
            if e["kind"] == "requires" and e["dst"] in self.node_by_id:
                self.requires.setdefault(e["src"], []).append(e["dst"])

    def unitset(self, granularity: str) -> UnitSet:
        us = UnitSet(granularity)
        doc_id = self.doc["doc_id"]
        rows = ([p for p in self.passages if p.get("block_type") != "heading"] if granularity == "passage"
                else self.nodes)
        vecs = []
        for r in rows:
            node = self.node_by_id[r["node_id"]]
            us.keys.append((doc_id, r["passage_id"] if granularity == "passage" else r["node_id"]))
            us.node_ids.append(r["node_id"])
            us.scopes.append(node.get("scope") or "all")
            us.tokens.append(int(r["tokens"]))
            us.terms.append(r["terms"])
            us.heading_terms.append(set(tokenize(" ".join(node["path"]))))
            us.char_starts.append(int(r["char_start"]))
            vecs.append(r.get("embedding"))
        if vecs and all(v is not None for v in vecs):
            us.matrix = np.vstack(vecs).astype(np.float32)
        return us


def _merge_unitsets(sets: list[UnitSet], granularity: str) -> UnitSet:
    out = UnitSet(granularity)
    mats = []
    for s in sets:
        out.keys += s.keys
        out.node_ids += s.node_ids
        out.scopes += s.scopes
        out.tokens += s.tokens
        out.terms += s.terms
        out.heading_terms += s.heading_terms
        out.char_starts += s.char_starts
        mats.append(s.matrix)
    if mats and all(m is not None for m in mats):
        out.matrix = np.vstack(mats) if len(mats) > 1 else mats[0]
    return out.build()


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return round(float(np.percentile(np.asarray(values, dtype=np.float64), q)), 3)


class Engine:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.store = Store(self.settings.db_path)
        self.embedder = Embedder(self.settings)
        self._docs: dict[str, DocIndex] = {}
        self._scopes: OrderedDict[tuple[str, tuple[str, ...]], UnitSet] = OrderedDict()
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ ingestion
    def ingest(self, filename: str, data: bytes, *, title: str | None = None) -> dict[str, Any]:
        if len(data) > self.settings.max_upload_bytes:
            raise ValueError(f"File too large ({len(data)} bytes > {self.settings.max_upload_bytes})")
        if not data:
            raise ValueError("Empty file")
        sha = hashlib.sha256(data).hexdigest()
        doc_id = "doc_" + sha[:16]
        existing = self.store.one("SELECT doc_id FROM documents WHERE doc_id=?", (doc_id,))
        if existing:
            out = self.get_document(doc_id)
            out["deduplicated"] = True
            return out
        t0 = time.perf_counter()
        parsed = parse_document(filename, data, target_tokens=self.settings.passage_target_tokens,
                                max_tokens=self.settings.passage_max_tokens)
        parse_ms = (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()
        if title:
            parsed.title = title
        for n in parsed.nodes:
            n.tokens = count_tokens(n.text)
        for p in parsed.passages:
            p.tokens = count_tokens(p.text)
        doc_tokens = count_tokens(parsed.text)
        node_by_id = {n.node_id: n for n in parsed.nodes}
        node_terms = [tokenize(" ".join(n.path) + "\n" + n.text + "\n" + " ".join(n.keywords) + "\n" + n.dense)
                      for n in parsed.nodes]
        passage_terms = [tokenize(" ".join(node_by_id[p.node_id].path) + "\n" + p.text) for p in parsed.passages]
        node_vecs = self.embedder.embed_passages([" > ".join(n.path) + "\n" + n.text for n in parsed.nodes])
        passage_vecs = self.embedder.embed_passages(
            [" > ".join(node_by_id[p.node_id].path) + "\n" + p.text for p in parsed.passages])
        index_ms = (time.perf_counter() - t1) * 1000
        embed_dim = int(node_vecs.shape[1]) if node_vecs is not None else None
        with self.store.tx() as c:
            c.execute(
                "INSERT INTO documents (doc_id,title,filename,source_format,sha256,text,raw,meta_json,warnings_json,tokens,"
                "node_count,passage_count,edge_count,page_count,embed_model,embed_dim,parse_ms,index_ms,created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (doc_id, parsed.title, filename, parsed.source_format, sha, parsed.text, data,
                 json.dumps(parsed.meta, default=str), json.dumps(parsed.warnings, default=str), doc_tokens,
                 len(parsed.nodes), len(parsed.passages), len(parsed.edges), parsed.page_count,
                 self.embedder.model_name if embed_dim else None, embed_dim, round(parse_ms, 3), round(index_ms, 3), _now()))
            for i, n in enumerate(parsed.nodes):
                c.execute(
                    "INSERT INTO nodes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (doc_id, n.node_id, n.ordinal, n.heading, n.level, json.dumps(n.path), n.node_type, n.text, n.tokens,
                     n.char_start, n.char_end, n.line_start, n.line_end, n.page_start, n.page_end, n.parent_id, n.scope,
                     json.dumps(n.keywords), n.confidence, n.dense, json.dumps(n.assertions), json.dumps(n.extra, default=str),
                     json.dumps(node_terms[i]), _blob(node_vecs[i]) if node_vecs is not None else None))
            for i, p in enumerate(parsed.passages):
                c.execute(
                    "INSERT INTO passages VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (doc_id, p.passage_id, p.node_id, p.ordinal, p.text, p.tokens, p.char_start, p.char_end, p.line_start,
                     p.line_end, p.page_start, p.page_end, p.block_type, json.dumps(passage_terms[i]),
                     _blob(passage_vecs[i]) if passage_vecs is not None else None))
            for e in parsed.edges:
                c.execute("INSERT OR IGNORE INTO edges VALUES (?,?,?,?,?,?)",
                          (doc_id, e.src, e.dst, e.kind, e.evidence, int(e.explicit)))
        self._invalidate()
        self._load_doc(doc_id)  # warm the in-memory index right away
        out = self.get_document(doc_id)
        out["deduplicated"] = False
        return out

    def _invalidate(self, doc_id: str | None = None) -> None:
        with self._lock:
            if doc_id:
                self._docs.pop(doc_id, None)
            self._scopes.clear()

    def delete_document(self, doc_id: str) -> bool:
        with self.store.tx() as c:
            cur = c.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,))
            deleted = cur.rowcount > 0
            c.execute("DELETE FROM session_items WHERE doc_id=?", (doc_id,))
        self._invalidate(doc_id)
        return deleted

    # ------------------------------------------------------------------ reads
    @staticmethod
    def _doc_row(r: Any) -> dict[str, Any]:
        d = dict(r)
        d.pop("raw", None)
        d.pop("text", None)
        d["meta"] = json.loads(d.pop("meta_json") or "{}")
        d["warnings"] = json.loads(d.pop("warnings_json") or "[]")
        d["warning_count"] = len(d["warnings"])
        d["security_warning_count"] = sum(1 for w in d["warnings"] if w.get("severity") in {"high", "medium"})
        d["assertions_blocked"] = sum(int(w.get("count", 0)) for w in d["warnings"] if w.get("type") == "assertion_blocked")
        return d

    def list_documents(self) -> list[dict[str, Any]]:
        rows = self.store.all("SELECT * FROM documents ORDER BY created_at DESC, doc_id")
        return [self._doc_row(r) for r in rows]

    def get_document(self, doc_id: str) -> dict[str, Any]:
        r = self.store.one("SELECT * FROM documents WHERE doc_id=?", (doc_id,))
        if not r:
            raise NotFound(doc_id)
        return self._doc_row(r)

    def get_text(self, doc_id: str) -> str:
        r = self.store.one("SELECT text FROM documents WHERE doc_id=?", (doc_id,))
        if not r:
            raise NotFound(doc_id)
        return str(r["text"])

    @staticmethod
    def _node_row(r: Any, with_vec: bool = False) -> dict[str, Any]:
        d = dict(r)
        d["path"] = json.loads(d.pop("path_json"))
        d["keywords"] = json.loads(d.pop("keywords_json"))
        d["assertions"] = json.loads(d.pop("assertions_json"))
        d["extra"] = json.loads(d.pop("extra_json"))
        d["terms"] = json.loads(d.pop("terms_json"))
        emb = d.pop("embedding")
        if with_vec:
            d["embedding"] = np.frombuffer(emb, dtype=np.float32) if emb else None
        return d

    @staticmethod
    def _passage_row(r: Any, with_vec: bool = False) -> dict[str, Any]:
        d = dict(r)
        d["terms"] = json.loads(d.pop("terms_json"))
        emb = d.pop("embedding")
        if with_vec:
            d["embedding"] = np.frombuffer(emb, dtype=np.float32) if emb else None
        return d

    def _load_doc(self, doc_id: str) -> DocIndex:
        with self._lock:
            if doc_id in self._docs:
                return self._docs[doc_id]
        dr = self.store.one("SELECT * FROM documents WHERE doc_id=?", (doc_id,))
        if not dr:
            raise NotFound(doc_id)
        doc = self._doc_row(dr)
        doc["text"] = dr["text"]
        nodes = [self._node_row(r, True) for r in self.store.all("SELECT * FROM nodes WHERE doc_id=? ORDER BY ordinal", (doc_id,))]
        passages = [self._passage_row(r, True) for r in self.store.all(
            "SELECT p.* FROM passages p JOIN nodes n ON n.doc_id=p.doc_id AND n.node_id=p.node_id "
            "WHERE p.doc_id=? ORDER BY n.ordinal, p.ordinal", (doc_id,))]
        edges = [dict(r) for r in self.store.all("SELECT * FROM edges WHERE doc_id=?", (doc_id,))]
        di = DocIndex(doc, nodes, passages, edges)
        with self._lock:
            self._docs[doc_id] = di
        return di

    def nodes(self, doc_id: str) -> list[dict[str, Any]]:
        di = self._load_doc(doc_id)
        out = []
        for n in di.nodes:
            d = {k: v for k, v in n.items() if k not in {"terms", "embedding"}}
            d["passage_count"] = len(di.passages_by_node.get(n["node_id"], []))
            d["citation"] = self._citation(di, n)
            out.append(d)
        return out

    def passages(self, doc_id: str, node_id: str | None = None) -> list[dict[str, Any]]:
        di = self._load_doc(doc_id)
        rows = di.passages_by_node.get(node_id, []) if node_id else di.passages
        out = []
        for p in rows:
            d = {k: v for k, v in p.items() if k not in {"terms", "embedding"}}
            d["citation"] = self._citation(di, di.node_by_id[p["node_id"]], p)
            out.append(d)
        return out

    def edges(self, doc_id: str) -> list[dict[str, Any]]:
        self.get_document(doc_id)
        return [dict(r) | {"explicit": bool(r["explicit"])} for r in
                self.store.all("SELECT * FROM edges WHERE doc_id=? ORDER BY kind, src, dst", (doc_id,))]

    def export_og(self, doc_id: str) -> str:
        di = self._load_doc(doc_id)
        nodes = [{k: v for k, v in n.items() if k not in {"terms", "embedding"}} for n in di.nodes]
        return export_og(di.doc, nodes, di.edges)

    # ------------------------------------------------------------------ retrieval core
    def _scope_ids(self, doc_ids: list[str] | None) -> list[str]:
        if doc_ids:
            ids = sorted(set(doc_ids))
            for d in ids:
                if not self.store.one("SELECT 1 FROM documents WHERE doc_id=?", (d,)):
                    raise NotFound(d)
            return ids
        return [r["doc_id"] for r in self.store.all("SELECT doc_id FROM documents ORDER BY doc_id")]

    def _unitset(self, granularity: str, doc_ids: list[str]) -> UnitSet:
        key = (granularity, tuple(doc_ids))
        with self._lock:
            if key in self._scopes:
                self._scopes.move_to_end(key)
                return self._scopes[key]
        us = _merge_unitsets([self._load_doc(d).unitset(granularity) for d in doc_ids], granularity)
        with self._lock:
            self._scopes[key] = us
            while len(self._scopes) > 32:
                self._scopes.popitem(last=False)
        return us

    @staticmethod
    def _visible(scope: str | None, role: str | None) -> bool:
        return (scope or "all") == "all" or (role is not None and scope == role)

    def _citation(self, di: DocIndex, node: dict[str, Any], passage: dict[str, Any] | None = None) -> dict[str, Any]:
        src = passage or node
        return {
            "doc_id": di.doc["doc_id"], "doc_title": di.doc["title"], "node_id": node["node_id"],
            "passage_id": passage["passage_id"] if passage else None, "heading": node["heading"],
            "heading_path": node["path"], "page_start": src.get("page_start"), "page_end": src.get("page_end"),
            "line_start": src["line_start"], "line_end": src["line_end"],
            "char_start": src["char_start"], "char_end": src["char_end"],
        }

    def _rank(self, query: str, doc_ids: list[str], granularity: str, *, role: str | None, bm25_weight: float,
              dense_weight: float, rrf_k: int, heading_boost: float) -> tuple[UnitSet, list[int], dict[int, dict], bool]:
        us = self._unitset(granularity, doc_ids)
        q_terms = tokenize(query)
        bm = us.bm25.scores(q_terms) if (us.bm25 and bm25_weight > 0) else {}
        dense_scores = None
        dense_used = False
        if dense_weight > 0 and us.matrix is not None and len(us.keys):
            qv = self.embedder.embed_query(query)
            if qv is not None and qv.shape[0] == us.matrix.shape[1]:
                dense_scores = us.matrix @ qv
                dense_used = True
        order, detail = rrf_fuse(bm, dense_scores, bm25_weight=bm25_weight, dense_weight=dense_weight if dense_used else 0.0,
                                 k=rrf_k, heading_boost=heading_boost, q_terms=set(q_terms),
                                 heading_terms=us.heading_terms, keys=us.keys)
        order = [i for i in order if self._visible(us.scopes[i], role)]
        return us, order, detail, dense_used

    def search(self, query: str, *, doc_ids: list[str] | None = None, mode: str = "passage", top_k: int = 10,
               role: str | None = None, bm25_weight: float = 1.0, dense_weight: float = 1.0, rrf_k: int = 60,
               heading_boost: float = 0.5, record: bool = True) -> dict[str, Any]:
        t0 = time.perf_counter()
        granularity = "passage" if mode == "passage" else "node"
        ids = self._scope_ids(doc_ids)
        if not ids or not query.strip():
            return {"query": query, "mode": mode, "results": [], "metrics": {"latency_ms": 0.0, "candidate_count": 0}}
        us, order, detail, dense_used = self._rank(query, ids, granularity, role=role, bm25_weight=bm25_weight,
                                                   dense_weight=dense_weight, rrf_k=rrf_k, heading_boost=heading_boost)
        retrieval_ms = (time.perf_counter() - t0) * 1000
        results = []
        for rank, i in enumerate(order[:top_k], start=1):
            doc_id, unit_id = us.keys[i]
            di = self._load_doc(doc_id)
            node = di.node_by_id[us.node_ids[i]]
            passage = di.passage_by_id.get(unit_id) if granularity == "passage" else None
            text = (passage or node)["text"]
            results.append({
                "rank": rank, "unit_id": unit_id, "kind": "passage" if passage else "node", "doc_id": doc_id,
                "node_id": node["node_id"], "heading": node["heading"], "path": node["path"], "node_type": node["node_type"],
                "tokens": us.tokens[i], "scores": detail.get(i, {}), "snippet": text[:280],
                "keywords": node.get("keywords", []), "citation": self._citation(di, node, passage),
            })
        latency_ms = (time.perf_counter() - t0) * 1000
        metrics = {"latency_ms": round(latency_ms, 3), "retrieval_ms": round(retrieval_ms, 3), "candidate_count": len(order),
                   "dense_used": dense_used, "scope_doc_ids": ids}
        if record:
            self._log("search", query, mode, None, latency_ms, retrieval_ms, None, None, None, None, None, len(results))
        return {"query": query, "mode": mode, "results": results, "metrics": metrics}

    # ------------------------------------------------------------------ sessions
    def _session_delivered(self, session_id: str | None) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {}
        if not session_id:
            return out
        for r in self.store.all("SELECT doc_id, item_id FROM session_items WHERE session_id=?", (session_id,)):
            out.setdefault(r["doc_id"], set()).add(r["item_id"])
        return out

    @staticmethod
    def _node_covered(di: DocIndex, node_id: str, S: set[str]) -> bool:
        if DOC_ITEM in S or node_id in S:
            return True
        ps = [p for p in di.passages_by_node.get(node_id, []) if p.get("block_type") != "heading"]
        return bool(ps) and all(p["passage_id"] in S for p in ps)

    @staticmethod
    def _passage_covered(p: dict[str, Any], S: set[str]) -> bool:
        return DOC_ITEM in S or p["passage_id"] in S or p["node_id"] in S

    def get_session(self, session_id: str) -> dict[str, Any]:
        s = self.store.one("SELECT * FROM sessions WHERE session_id=?", (session_id,))
        if not s:
            raise NotFound(session_id)
        items = [dict(r) for r in self.store.all(
            "SELECT doc_id, item_id, item_kind, tokens, turn, delivered_at FROM session_items WHERE session_id=? "
            "ORDER BY turn, doc_id, item_id", (session_id,))]
        return dict(s) | {"items": items, "item_count": len(items)}

    def list_sessions(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self.store.all("SELECT * FROM sessions ORDER BY updated_at DESC LIMIT 200")]

    def delete_session(self, session_id: str) -> bool:
        with self.store.tx() as c:
            c.execute("DELETE FROM session_items WHERE session_id=?", (session_id,))
            cur = c.execute("DELETE FROM sessions WHERE session_id=?", (session_id,))
            return cur.rowcount > 0

    def _record_session(self, session_id: str, items: list[dict[str, Any]], tokens: int, saved: int,
                        extra_doc_marks: list[str]) -> int:
        now = _now()
        with self.store.tx() as c:
            row = c.execute("SELECT turns FROM sessions WHERE session_id=?", (session_id,)).fetchone()
            if row is None:
                c.execute("INSERT INTO sessions VALUES (?,?,?,?,?,?)", (session_id, now, now, 0, 0, 0))
                turn = 1
            else:
                turn = int(row["turns"]) + 1
            c.execute("UPDATE sessions SET turns=?, updated_at=?, tokens_delivered=tokens_delivered+?, "
                      "dedup_tokens_saved=dedup_tokens_saved+? WHERE session_id=?", (turn, now, tokens, saved, session_id))
            for it in items:
                item_id = DOC_ITEM if it["kind"] == "document" else it["unit_id"]
                c.execute("INSERT OR IGNORE INTO session_items VALUES (?,?,?,?,?,?,?)",
                          (session_id, it["doc_id"], item_id, it["kind"], it["tokens"], turn, now))
            for doc_id in extra_doc_marks:
                c.execute("INSERT OR IGNORE INTO session_items VALUES (?,?,?,?,?,?,?)",
                          (session_id, doc_id, DOC_ITEM, "document", 0, turn, now))
        return turn

    # ------------------------------------------------------------------ resolve
    def _item(self, di: DocIndex, kind: str, node: dict[str, Any], passage: dict[str, Any] | None, role: str,
              score: float | None = None) -> dict[str, Any]:
        if kind == "document":
            return {"kind": "document", "unit_id": DOC_ITEM, "doc_id": di.doc["doc_id"], "node_id": None,
                    "heading": di.doc["title"], "path": [di.doc["title"]], "role": role, "score": score,
                    "text": di.doc["text"], "tokens": int(di.doc["tokens"]), "char_start": 0,
                    "citation": {"doc_id": di.doc["doc_id"], "doc_title": di.doc["title"], "node_id": None,
                                 "passage_id": None, "heading": di.doc["title"], "heading_path": [di.doc["title"]],
                                 "page_start": 1 if di.doc.get("page_count") else None,
                                 "page_end": di.doc.get("page_count"), "line_start": 1,
                                 "line_end": di.doc["text"].count("\n") + 1, "char_start": 0,
                                 "char_end": len(di.doc["text"])}}
        src = passage or node
        return {"kind": kind, "unit_id": passage["passage_id"] if passage else node["node_id"], "doc_id": di.doc["doc_id"],
                "node_id": node["node_id"], "heading": node["heading"], "path": node["path"], "role": role,
                "score": score, "text": src["text"], "tokens": int(src["tokens"]), "char_start": int(src["char_start"]),
                "block_type": (passage or {}).get("block_type"), "citation": self._citation(di, node, passage)}

    @staticmethod
    def _format_item(it: dict[str, Any]) -> str:
        c = it["citation"]
        loc = []
        if c.get("page_start"):
            loc.append(f"p.{c['page_start']}" + (f"-{c['page_end']}" if c.get("page_end") and c["page_end"] != c["page_start"] else ""))
        loc.append(f"L{c['line_start']}-{c['line_end']}")
        ref = it["unit_id"] if it["kind"] != "document" else "whole-document"
        header = f"[§ {' > '.join(it['path'])} | {ref} | {' | '.join(loc)}]"
        return header + "\n" + it["text"].strip()

    @staticmethod
    def doc_header(doc: dict[str, Any]) -> str:
        title = str(doc["title"]).replace('"', "'")
        return (f'<document id="{doc["doc_id"]}" title="{title}" format="{doc["source_format"]}" '
                f'tokens="{doc["tokens"]}">')

    def pack(self, items: list[dict[str, Any]]) -> tuple[str, str]:
        """Deterministic, prompt-cache-friendly packing: documents by id, items in document order."""
        by_doc: dict[str, list[dict[str, Any]]] = {}
        for it in items:
            by_doc.setdefault(it["doc_id"], []).append(it)
        blocks = []
        headers = []
        for doc_id in sorted(by_doc):
            di = self._load_doc(doc_id)
            its = sorted(by_doc[doc_id], key=lambda x: (x["char_start"], 0 if x["kind"] == "node" else 1, x["unit_id"]))
            header = self.doc_header(di.doc)
            headers.append(header)
            blocks.append(header + "\n" + "\n\n".join(self._format_item(it) for it in its) + "\n</document>")
        prefix_hash = hashlib.sha256("\n".join(headers).encode()).hexdigest()[:16] if headers else ""
        return "\n\n".join(blocks), prefix_hash

    def resolve(self, query: str, *, doc_ids: list[str] | None = None, session_id: str | None = None,
                mode: str = "passage", top_k: int | None = None, token_budget: int | None = None, dedup: bool = True,
                include_prereqs: bool = True, prereq_depth: int = 1, fallback: bool = True,
                short_doc_tokens: int | None = None, coverage_threshold: float | None = None, role: str | None = None,
                bm25_weight: float = 1.0, dense_weight: float = 1.0, rrf_k: int = 60, heading_boost: float = 0.5,
                min_score_ratio: float = 0.5, record: bool = True) -> dict[str, Any]:
        t0 = time.perf_counter()
        granularity = "passage" if mode == "passage" else "node"
        short_doc_tokens = self.settings.short_doc_tokens if short_doc_tokens is None else short_doc_tokens
        coverage_threshold = self.settings.coverage_threshold if coverage_threshold is None else coverage_threshold
        top_k = top_k or (6 if granularity == "passage" else 3)
        ids = self._scope_ids(doc_ids)
        whole_doc_tokens = sum(int(self._load_doc(d).doc["tokens"]) for d in ids)
        selected: list[dict[str, Any]] = []
        dense_used = False
        candidate_count = 0
        retrieval_ms = 0.0
        if ids and query.strip():
            us, order, detail, dense_used = self._rank(query, ids, granularity, role=role, bm25_weight=bm25_weight,
                                                       dense_weight=dense_weight, rrf_k=rrf_k, heading_boost=heading_boost)
            retrieval_ms = (time.perf_counter() - t0) * 1000
            candidate_count = len(order)
            used = 0
            top_score = detail.get(order[0], {}).get("fused", 0.0) if order else 0.0
            for i in order:
                if len(selected) >= top_k:
                    break
                if selected and detail.get(i, {}).get("fused", 0.0) < min_score_ratio * top_score:
                    break  # adaptive cut-off: stop at candidates far weaker than the best match
                if token_budget and selected and used + us.tokens[i] > token_budget:
                    continue
                doc_id, unit_id = us.keys[i]
                di = self._load_doc(doc_id)
                node = di.node_by_id[us.node_ids[i]]
                passage = di.passage_by_id.get(unit_id) if granularity == "passage" else None
                selected.append(self._item(di, "passage" if passage else "node", node, passage, "match",
                                           detail.get(i, {}).get("fused")))
                used += us.tokens[i]
        # prerequisite closure over explicit/structural "requires" edges
        if include_prereqs and selected:
            have_nodes = {(it["doc_id"], it["node_id"]) for it in selected}
            frontier = list(have_nodes)
            for _depth in range(max(0, prereq_depth)):
                nxt = []
                for doc_id, nid in frontier:
                    di = self._load_doc(doc_id)
                    for dst in di.requires.get(nid, []):
                        if (doc_id, dst) in have_nodes:
                            continue
                        node = di.node_by_id[dst]
                        if not self._visible(node.get("scope"), role):
                            continue
                        have_nodes.add((doc_id, dst))
                        nxt.append((doc_id, dst))
                        if granularity == "node" or node["tokens"] <= self.settings.prereq_max_tokens:
                            selected.append(self._item(di, "node", node, None, "prerequisite"))
                        else:
                            budget = self.settings.prereq_max_tokens
                            for p in di.passages_by_node.get(dst, []):
                                if p["tokens"] > budget:
                                    break
                                selected.append(self._item(di, "passage", node, p, "prerequisite"))
                                budget -= p["tokens"]
                frontier = nxt
        # whole-file fallback, per document
        fallback_by_doc: dict[str, str] = {}
        if fallback and selected:
            per_doc: dict[str, int] = {}
            for it in selected:
                per_doc[it["doc_id"]] = per_doc.get(it["doc_id"], 0) + it["tokens"]
            for doc_id, tok in per_doc.items():
                di = self._load_doc(doc_id)
                dtok = max(1, int(di.doc["tokens"]))
                if dtok <= short_doc_tokens:
                    fallback_by_doc[doc_id] = "short_document"
                elif tok / dtok >= coverage_threshold:
                    fallback_by_doc[doc_id] = "high_coverage"
            if fallback_by_doc:
                kept = [it for it in selected if it["doc_id"] not in fallback_by_doc]
                for doc_id in sorted(fallback_by_doc):
                    kept.append(self._item(self._load_doc(doc_id), "document", {}, None, "fallback"))
                selected = kept
        # session de-duplication
        delivered = self._session_delivered(session_id)
        final: list[dict[str, Any]] = []
        already: list[str] = []
        saved = 0
        doc_marks: list[str] = []
        seen_units: set[tuple[str, str]] = set()
        for it in selected:
            key = (it["doc_id"], it["unit_id"])
            if key in seen_units:
                continue
            seen_units.add(key)
            di = self._load_doc(it["doc_id"])
            S = delivered.get(it["doc_id"], set()) if dedup else set()
            if it["kind"] == "document":
                all_visible = all(self._visible(n.get("scope"), role) for n in di.nodes)
                if not S and all_visible:
                    final.append(it)
                    continue
                if DOC_ITEM in S:
                    saved += it["tokens"]
                    already.append(f"{it['doc_id']}:{DOC_ITEM}")
                    continue
                for n in di.nodes:
                    if not self._visible(n.get("scope"), role):
                        continue
                    if self._node_covered(di, n["node_id"], S):
                        saved += n["tokens"]
                        already.append(n["node_id"])
                        continue
                    ps = [p for p in di.passages_by_node.get(n["node_id"], []) if p.get("block_type") != "heading"]
                    covered = [p for p in ps if self._passage_covered(p, S)]
                    if covered:
                        saved += sum(p["tokens"] for p in covered)
                        already += [p["passage_id"] for p in covered]
                        final += [self._item(di, "passage", n, p, "fallback") for p in ps if not self._passage_covered(p, S)]
                    else:
                        final.append(self._item(di, "node", n, None, "fallback"))
                if all_visible:
                    doc_marks.append(it["doc_id"])
            elif it["kind"] == "node":
                if self._node_covered(di, it["node_id"], S):
                    saved += it["tokens"]
                    already.append(it["unit_id"])
                    continue
                ps = [p for p in di.passages_by_node.get(it["node_id"], []) if p.get("block_type") != "heading"]
                covered = [p for p in ps if self._passage_covered(p, S)]
                if covered:
                    saved += sum(p["tokens"] for p in covered)
                    already += [p["passage_id"] for p in covered]
                    node = di.node_by_id[it["node_id"]]
                    final += [self._item(di, "passage", node, p, it["role"], it["score"]) for p in ps
                              if not self._passage_covered(p, S)]
                else:
                    final.append(it)
            else:
                p = di.passage_by_id[it["unit_id"]]
                if self._passage_covered(p, S):
                    saved += it["tokens"]
                    already.append(it["unit_id"])
                    continue
                final.append(it)
        # drop exact duplicates that can arise from fallback + match overlap
        uniq: dict[tuple[str, str], dict[str, Any]] = {}
        for it in final:
            uniq.setdefault((it["doc_id"], it["unit_id"]), it)
        final = list(uniq.values())
        packed, prefix_hash = self.pack(final)
        tokens_delivered = count_tokens(packed)
        latency_ms = (time.perf_counter() - t0) * 1000
        reduction = round(100.0 * (1 - tokens_delivered / whole_doc_tokens), 2) if whole_doc_tokens else 0.0
        fallback_reason = None
        if fallback_by_doc:
            reasons = sorted(set(fallback_by_doc.values()))
            fallback_reason = reasons[0] if len(reasons) == 1 else ",".join(reasons)
        turn = None
        session_info = None
        if session_id:
            turn = self._record_session(session_id, final, tokens_delivered, saved, doc_marks)
            s = self.store.one("SELECT * FROM sessions WHERE session_id=?", (session_id,))
            session_info = dict(s) if s else None
        if record:
            self._log("resolve", query, mode, session_id, latency_ms, retrieval_ms, tokens_delivered, whole_doc_tokens,
                      reduction, saved, fallback_reason, len(final))
        ordered = sorted(final, key=lambda x: (x["doc_id"], x["char_start"], x["unit_id"]))
        return {
            "query": query, "mode": mode, "session_id": session_id, "turn": turn,
            "packed_context": packed,
            "items": [{k: v for k, v in it.items() if k != "char_start"} for it in ordered],
            "citations": [it["citation"] for it in ordered],
            "metrics": {
                "tokens_delivered": tokens_delivered, "whole_doc_tokens": whole_doc_tokens,
                "reduction_pct": reduction, "latency_ms": round(latency_ms, 3), "retrieval_ms": round(retrieval_ms, 3),
                "dedup_tokens_saved": saved, "already_delivered_ids": already, "fallback_reason": fallback_reason,
                "fallback_by_doc": fallback_by_doc, "items_delivered": len(final), "candidate_count": candidate_count,
                "dense_used": dense_used, "dedup": dedup, "token_encoding": "cl100k_base",
                "min_score_ratio": min_score_ratio,
            },
            "cache": {"canonical_order": "doc_id, then document order (char_start)", "prefix_hash": prefix_hash,
                      "stable_prefix": "<document ...> headers are immutable per document"},
            "session": session_info,
        }

    def read_section(self, doc_id: str, node_id: str, *, session_id: str | None = None, dedup: bool = True,
                     force: bool = False, role: str | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        di = self._load_doc(doc_id)
        node = di.node_by_id.get(node_id)
        if node is None or not self._visible(node.get("scope"), role):
            raise NotFound(node_id)
        S = self._session_delivered(session_id).get(doc_id, set()) if (session_id and dedup) else set()
        already = self._node_covered(di, node_id, S)
        it = self._item(di, "node", node, None, "read")
        if already and not force:
            text, tokens = "", 0
        else:
            text, _ = self.pack([it])
            tokens = count_tokens(text)
            if session_id:
                self._record_session(session_id, [it], tokens, 0, [])
        latency_ms = (time.perf_counter() - t0) * 1000
        self._log("read_section", node_id, "node", session_id, latency_ms, 0.0, tokens, int(di.doc["tokens"]),
                  round(100.0 * (1 - tokens / max(1, int(di.doc["tokens"]))), 2), node["tokens"] if already and not force else 0,
                  None, 1)
        return {"doc_id": doc_id, "node_id": node_id, "already_delivered": already, "packed_context": text,
                "citation": it["citation"],
                "metrics": {"tokens_delivered": tokens, "whole_doc_tokens": int(di.doc["tokens"]),
                            "latency_ms": round(latency_ms, 3),
                            "dedup_tokens_saved": node["tokens"] if already and not force else 0}}

    # ------------------------------------------------------------------ telemetry
    def _log(self, endpoint: str, query: str, mode: str | None, session_id: str | None, latency_ms: float,
             retrieval_ms: float | None, tokens: int | None, whole: int | None, reduction: float | None,
             saved: int | None, fallback_reason: str | None, items: int | None) -> None:
        self.store.execute(
            "INSERT INTO query_log (ts,endpoint,query,mode,session_id,latency_ms,retrieval_ms,tokens_delivered,"
            "whole_doc_tokens,reduction_pct,dedup_tokens_saved,fallback_reason,items) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (_now(), endpoint, query[:500], mode, session_id, round(latency_ms, 3),
             round(retrieval_ms, 3) if retrieval_ms is not None else None, tokens, whole, reduction, saved,
             fallback_reason, items))

    def metrics(self) -> dict[str, Any]:
        rows = [dict(r) for r in self.store.all("SELECT * FROM query_log ORDER BY id")]
        by_ep: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            by_ep.setdefault(r["endpoint"], []).append(r)
        endpoints = {}
        for ep, rs in by_ep.items():
            lat = [r["latency_ms"] for r in rs]
            ret = [r["retrieval_ms"] for r in rs if r["retrieval_ms"] is not None]
            red = [r["reduction_pct"] for r in rs if r["reduction_pct"] is not None]
            endpoints[ep] = {
                "count": len(rs), "latency_p50_ms": _percentile(lat, 50), "latency_p95_ms": _percentile(lat, 95),
                "retrieval_p50_ms": _percentile(ret, 50), "retrieval_p95_ms": _percentile(ret, 95),
                "avg_reduction_pct": round(float(np.mean(red)), 2) if red else None,
                "tokens_delivered_total": int(sum(r["tokens_delivered"] or 0 for r in rs)),
                "whole_doc_tokens_total": int(sum(r["whole_doc_tokens"] or 0 for r in rs)),
                "dedup_tokens_saved_total": int(sum(r["dedup_tokens_saved"] or 0 for r in rs)),
                "fallbacks": {k: sum(1 for r in rs if r["fallback_reason"] == k) for k in
                              sorted({r["fallback_reason"] for r in rs if r["fallback_reason"]})},
            }
        docs = self.store.one("SELECT COUNT(*) n, COALESCE(SUM(tokens),0) t, COALESCE(SUM(node_count),0) nn, "
                              "COALESCE(SUM(passage_count),0) pp, AVG(index_ms) im, AVG(parse_ms) pm FROM documents")
        return {
            "queries_total": len(rows), "endpoints": endpoints,
            "documents": {"count": docs["n"], "tokens": docs["t"], "nodes": docs["nn"], "passages": docs["pp"],
                          "avg_parse_ms": round(docs["pm"], 3) if docs["pm"] is not None else None,
                          "avg_index_ms": round(docs["im"], 3) if docs["im"] is not None else None},
            "recent": rows[-50:][::-1],
            "embedding": {"model": self.embedder.model_name, "enabled": self.settings.embeddings_enabled,
                          "error": self.embedder.error},
            "storage": {"journal_mode": self.store.journal_mode()},
        }

    def benchmarks(self) -> dict[str, Any]:
        d = Path(self.settings.benchmarks_dir)
        files = sorted(d.glob("*.json")) if d.exists() else []
        if not files:
            return {"status": "pending", "message": "No benchmark results yet. Phase 2 writes JSON to benchmarks/results/.",
                    "results": []}
        results = []
        for f in files:
            try:
                results.append({"file": f.name, "data": json.loads(f.read_text())})
            except Exception as exc:
                results.append({"file": f.name, "error": repr(exc)})
        return {"status": "ready", "results": results}

    def health(self) -> dict[str, Any]:
        return {"status": "ok", "journal_mode": self.store.journal_mode(), "embeddings": self.embedder.available,
                "embed_model": self.embedder.model_name, "documents": len(self._scope_ids(None))}
