"""SQLite persistence (WAL mode)."""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    filename TEXT NOT NULL,
    source_format TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    text TEXT NOT NULL,
    raw BLOB,
    meta_json TEXT NOT NULL DEFAULT '{}',
    warnings_json TEXT NOT NULL DEFAULT '[]',
    tokens INTEGER NOT NULL,
    node_count INTEGER NOT NULL,
    passage_count INTEGER NOT NULL,
    edge_count INTEGER NOT NULL,
    page_count INTEGER,
    embed_model TEXT,
    embed_dim INTEGER,
    parse_ms REAL,
    index_ms REAL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS nodes (
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    node_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    heading TEXT NOT NULL,
    level INTEGER NOT NULL,
    path_json TEXT NOT NULL,
    node_type TEXT NOT NULL,
    text TEXT NOT NULL,
    tokens INTEGER NOT NULL,
    char_start INTEGER NOT NULL, char_end INTEGER NOT NULL,
    line_start INTEGER NOT NULL, line_end INTEGER NOT NULL,
    page_start INTEGER, page_end INTEGER,
    parent_id TEXT,
    scope TEXT NOT NULL DEFAULT 'all',
    keywords_json TEXT NOT NULL DEFAULT '[]',
    confidence REAL NOT NULL DEFAULT 1.0,
    dense TEXT NOT NULL DEFAULT '',
    assertions_json TEXT NOT NULL DEFAULT '[]',
    extra_json TEXT NOT NULL DEFAULT '{}',
    terms_json TEXT NOT NULL,
    embedding BLOB,
    PRIMARY KEY (doc_id, node_id)
);
CREATE TABLE IF NOT EXISTS passages (
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    passage_id TEXT NOT NULL,
    node_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    text TEXT NOT NULL,
    tokens INTEGER NOT NULL,
    char_start INTEGER NOT NULL, char_end INTEGER NOT NULL,
    line_start INTEGER NOT NULL, line_end INTEGER NOT NULL,
    page_start INTEGER, page_end INTEGER,
    block_type TEXT NOT NULL DEFAULT 'text',
    terms_json TEXT NOT NULL,
    embedding BLOB,
    PRIMARY KEY (doc_id, passage_id)
);
CREATE TABLE IF NOT EXISTS edges (
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    src TEXT NOT NULL,
    dst TEXT NOT NULL,
    kind TEXT NOT NULL,
    evidence TEXT NOT NULL DEFAULT '',
    explicit INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (doc_id, src, dst, kind)
);
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    turns INTEGER NOT NULL DEFAULT 0,
    tokens_delivered INTEGER NOT NULL DEFAULT 0,
    dedup_tokens_saved INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS session_items (
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    doc_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    item_kind TEXT NOT NULL,
    tokens INTEGER NOT NULL,
    turn INTEGER NOT NULL,
    delivered_at TEXT NOT NULL,
    PRIMARY KEY (session_id, doc_id, item_id)
);
CREATE TABLE IF NOT EXISTS query_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    query TEXT NOT NULL,
    mode TEXT,
    session_id TEXT,
    latency_ms REAL NOT NULL,
    retrieval_ms REAL,
    tokens_delivered INTEGER,
    whole_doc_tokens INTEGER,
    reduction_pct REAL,
    dedup_tokens_saved INTEGER,
    fallback_reason TEXT,
    items INTEGER
);
CREATE INDEX IF NOT EXISTS idx_nodes_doc ON nodes(doc_id, ordinal);
CREATE INDEX IF NOT EXISTS idx_passages_doc ON passages(doc_id, node_id, ordinal);
CREATE INDEX IF NOT EXISTS idx_query_log_ts ON query_log(ts);
"""


class Store:
    def __init__(self, path: str) -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        with self.lock:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self.conn.execute("PRAGMA foreign_keys=ON")
            self.conn.execute("PRAGMA busy_timeout=5000")
            self.conn.executescript(SCHEMA)

    def journal_mode(self) -> str:
        with self.lock:
            return str(self.conn.execute("PRAGMA journal_mode").fetchone()[0])

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self.lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                yield self.conn
                self.conn.execute("COMMIT")
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise

    def all(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> list[sqlite3.Row]:
        with self.lock:
            return self.conn.execute(sql, params).fetchall()

    def one(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> sqlite3.Row | None:
        with self.lock:
            return self.conn.execute(sql, params).fetchone()

    def execute(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> None:
        with self.lock:
            self.conn.execute(sql, params)

    def close(self) -> None:
        with self.lock:
            self.conn.close()
