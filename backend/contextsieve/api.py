"""FastAPI REST API + static dashboard."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .config import Settings
from .engine import Engine, NotFound
from .ingest import UnsupportedFormat


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    doc_ids: list[str] | None = None
    mode: str = Field("passage", pattern="^(passage|section)$")
    top_k: int = Field(10, ge=1, le=100)
    role: str | None = None
    bm25_weight: float = Field(1.0, ge=0)
    dense_weight: float = Field(1.0, ge=0)
    rrf_k: int = Field(60, ge=1, le=1000)
    heading_boost: float = Field(0.5, ge=0)


class ResolveRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    doc_ids: list[str] | None = None
    session_id: str | None = Field(None, max_length=200)
    mode: str = Field("passage", pattern="^(passage|section)$")
    top_k: int | None = Field(None, ge=1, le=100)
    token_budget: int | None = Field(None, ge=1)
    dedup: bool = True
    include_prereqs: bool = True
    prereq_depth: int = Field(1, ge=0, le=5)
    fallback: bool = True
    short_doc_tokens: int | None = Field(None, ge=0)
    coverage_threshold: float | None = Field(None, ge=0, le=1)
    role: str | None = None
    bm25_weight: float = Field(1.0, ge=0)
    dense_weight: float = Field(1.0, ge=0)
    rrf_k: int = Field(60, ge=1, le=1000)
    heading_boost: float = Field(0.5, ge=0)
    min_score_ratio: float = Field(0.5, ge=0, le=1)


class ReadSectionRequest(BaseModel):
    doc_id: str
    node_id: str
    session_id: str | None = None
    dedup: bool = True
    force: bool = False
    role: str | None = None


@lru_cache(maxsize=1)
def default_engine() -> Engine:
    return Engine(Settings())


def create_app(engine: Engine | None = None) -> FastAPI:
    app = FastAPI(title="ContextSieve", version=__version__,
                  description="Document context API for AI agents: hybrid retrieval, passages, dedup, citations.")
    get_engine = (lambda: engine) if engine is not None else default_engine

    def eng() -> Engine:
        return get_engine()

    @app.exception_handler(NotFound)
    async def _nf(_req: Any, exc: NotFound) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": f"Not found: {exc.args[0] if exc.args else ''}"})

    @app.get("/api/health")
    def health(e: Engine = Depends(eng)) -> dict[str, Any]:
        return e.health() | {"version": __version__}

    @app.post("/api/documents", status_code=201)
    async def upload(file: UploadFile = File(...), title: str | None = Form(None), e: Engine = Depends(eng)) -> dict[str, Any]:
        data = await file.read()
        try:
            return e.ingest(file.filename or "upload", data, title=title)
        except UnsupportedFormat as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/documents")
    def list_docs(e: Engine = Depends(eng)) -> dict[str, Any]:
        return {"documents": e.list_documents()}

    @app.get("/api/documents/{doc_id}")
    def get_doc(doc_id: str, e: Engine = Depends(eng)) -> dict[str, Any]:
        return e.get_document(doc_id)

    @app.delete("/api/documents/{doc_id}")
    def delete_doc(doc_id: str, e: Engine = Depends(eng)) -> dict[str, Any]:
        if not e.delete_document(doc_id):
            raise NotFound(doc_id)
        return {"deleted": doc_id}

    @app.get("/api/documents/{doc_id}/nodes")
    def nodes(doc_id: str, e: Engine = Depends(eng)) -> dict[str, Any]:
        return {"doc_id": doc_id, "nodes": e.nodes(doc_id)}

    @app.get("/api/documents/{doc_id}/nodes/{node_id}")
    def node(doc_id: str, node_id: str, session_id: str | None = None, force: bool = False,
             e: Engine = Depends(eng)) -> dict[str, Any]:
        return e.read_section(doc_id, node_id, session_id=session_id, force=force)

    @app.get("/api/documents/{doc_id}/passages")
    def passages(doc_id: str, node_id: str | None = None, e: Engine = Depends(eng)) -> dict[str, Any]:
        return {"doc_id": doc_id, "passages": e.passages(doc_id, node_id)}

    @app.get("/api/documents/{doc_id}/edges")
    def edges(doc_id: str, e: Engine = Depends(eng)) -> dict[str, Any]:
        return {"doc_id": doc_id, "edges": e.edges(doc_id)}

    @app.get("/api/documents/{doc_id}/warnings")
    def warnings(doc_id: str, e: Engine = Depends(eng)) -> dict[str, Any]:
        d = e.get_document(doc_id)
        return {"doc_id": doc_id, "warnings": d["warnings"]}

    @app.get("/api/documents/{doc_id}/text", response_class=PlainTextResponse)
    def text(doc_id: str, e: Engine = Depends(eng)) -> str:
        return e.get_text(doc_id)

    @app.get("/api/documents/{doc_id}/export.og", response_class=PlainTextResponse)
    def export(doc_id: str, e: Engine = Depends(eng)) -> PlainTextResponse:
        body = e.export_og(doc_id)
        return PlainTextResponse(body, media_type="text/plain; charset=utf-8",
                                 headers={"Content-Disposition": f'attachment; filename="{doc_id}.og"'})

    @app.post("/api/search")
    def search(req: SearchRequest, e: Engine = Depends(eng)) -> dict[str, Any]:
        return e.search(req.query, doc_ids=req.doc_ids, mode=req.mode, top_k=req.top_k, role=req.role,
                        bm25_weight=req.bm25_weight, dense_weight=req.dense_weight, rrf_k=req.rrf_k,
                        heading_boost=req.heading_boost)

    @app.post("/api/resolve")
    def resolve(req: ResolveRequest, e: Engine = Depends(eng)) -> dict[str, Any]:
        return e.resolve(**req.model_dump())

    @app.post("/api/read_section")
    def read_section(req: ReadSectionRequest, e: Engine = Depends(eng)) -> dict[str, Any]:
        return e.read_section(req.doc_id, req.node_id, session_id=req.session_id, dedup=req.dedup, force=req.force,
                              role=req.role)

    @app.get("/api/sessions")
    def sessions(e: Engine = Depends(eng)) -> dict[str, Any]:
        return {"sessions": e.list_sessions()}

    @app.get("/api/sessions/{session_id}")
    def session(session_id: str, e: Engine = Depends(eng)) -> dict[str, Any]:
        return e.get_session(session_id)

    @app.delete("/api/sessions/{session_id}")
    def del_session(session_id: str, e: Engine = Depends(eng)) -> dict[str, Any]:
        if not e.delete_session(session_id):
            raise NotFound(session_id)
        return {"deleted": session_id}

    @app.get("/api/metrics")
    def metrics(e: Engine = Depends(eng)) -> dict[str, Any]:
        return e.metrics()

    @app.get("/api/benchmarks")
    def benchmarks(e: Engine = Depends(eng)) -> dict[str, Any]:
        return e.benchmarks()

    static_dir = Path((engine.settings if engine else Settings()).static_dir)
    if (static_dir / "index.html").exists():
        if (static_dir / "assets").exists():
            app.mount("/assets", StaticFiles(directory=static_dir / "assets"), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="Not found")
            candidate = (static_dir / full_path).resolve()
            if full_path and candidate.is_file() and static_dir.resolve() in candidate.parents:
                return FileResponse(candidate)
            return FileResponse(static_dir / "index.html")

    return app


app = create_app() if os.environ.get("CONTEXTSIEVE_NO_APP") != "1" else None
