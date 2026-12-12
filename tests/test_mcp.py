"""MCP server: in-process tool calls and a real stdio subprocess session."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters

import mcp_server.server as mcp_mod

from conftest import GUIDE_MD

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def mcp_server(engine):
    mcp_mod.set_engine(engine)
    return mcp_mod.build_server()


async def test_tools_listed(mcp_server):
    async with Client(mcp_server) as c:
        names = sorted(t.name for t in (await c.list_tools()).tools)
    assert names == ["list_documents", "read_section", "resolve", "search"]


async def test_tool_calls_with_session(mcp_server, engine):
    did = engine.ingest("guide.md", GUIDE_MD.encode())["doc_id"]
    async with Client(mcp_server) as c:
        docs = (await c.call_tool("list_documents", {})).structured_content["documents"]
        assert any(d["doc_id"] == did for d in docs)
        s = (await c.call_tool("search", {"query": "rollback failed upgrade", "doc_ids": [did], "mode": "section"})).structured_content
        assert s["results"][0]["node_id"] == "rollback" and s["results"][0]["citation"]["line_start"] >= 1
        args = {"query": "error code ERR_5530", "doc_ids": [did], "session_id": "mcp-s"}
        r1 = (await c.call_tool("resolve", args)).structured_content
        r2 = (await c.call_tool("resolve", args)).structured_content
        assert r1["metrics"]["tokens_delivered"] > 0 and "ERR_5530" in r1["packed_context"]
        assert r2["metrics"]["tokens_delivered"] == 0 and r2["metrics"]["dedup_tokens_saved"] > 0
        assert r1["citations"] and {"doc_id", "node_id", "char_start", "char_end"} <= set(r1["citations"][0])
        rs = (await c.call_tool("read_section", {"doc_id": did, "node_id": "troubleshooting", "session_id": "mcp-s2"})).structured_content
        assert "deployer token" in rs["packed_context"]
        missing = (await c.call_tool("read_section", {"doc_id": did, "node_id": "nope"})).structured_content
        assert "error" in missing


async def test_stdio_subprocess(tmp_path):
    env = dict(os.environ)
    env.update({"CONTEXTSIEVE_DB": str(tmp_path / "mcp.db"), "PYTHONPATH": str(ROOT / "backend") + os.pathsep + str(ROOT),
                "CONTEXTSIEVE_MODEL_DIR": str(ROOT / "models")})
    # seed the database the subprocess will read
    from contextsieve.config import Settings
    from contextsieve.engine import Engine
    Engine(Settings(db_path=str(tmp_path / "mcp.db"))).ingest("guide.md", GUIDE_MD.encode())
    params = StdioServerParameters(command=sys.executable, args=["-m", "mcp_server.server"], env=env, cwd=str(ROOT))
    async with Client(params) as c:
        names = {t.name for t in (await c.list_tools()).tools}
        assert names == {"list_documents", "read_section", "resolve", "search"}
        docs = (await c.call_tool("list_documents", {})).structured_content["documents"]
        assert len(docs) == 1
        r = (await c.call_tool("resolve", {"query": "password recovery link", "session_id": "stdio"})).structured_content
        assert r["metrics"]["tokens_delivered"] > 0 and r["metrics"]["latency_ms"] > 0
        assert any(c_["node_id"] == "password-reset" for c_ in r["citations"])
