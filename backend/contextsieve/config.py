"""Runtime settings, read from environment variables with safe defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


@dataclass
class Settings:
    db_path: str = field(default_factory=lambda: os.environ.get("CONTEXTSIEVE_DB", str(ROOT / "data" / "contextsieve.db")))
    model_dir: str = field(default_factory=lambda: os.environ.get("CONTEXTSIEVE_MODEL_DIR", str(ROOT / "models")))
    embed_model: str = field(default_factory=lambda: os.environ.get("CONTEXTSIEVE_EMBED_MODEL", "BAAI/bge-small-en-v1.5"))
    embeddings_enabled: bool = field(default_factory=lambda: _env_bool("CONTEXTSIEVE_EMBEDDINGS", True))
    benchmarks_dir: str = field(default_factory=lambda: os.environ.get("CONTEXTSIEVE_BENCHMARKS_DIR", str(ROOT / "benchmarks" / "results")))
    static_dir: str = field(default_factory=lambda: os.environ.get("CONTEXTSIEVE_STATIC_DIR", str(ROOT / "backend" / "static_ui")))
    # Whole-file fallback
    short_doc_tokens: int = 1200
    coverage_threshold: float = 0.70
    # Passage splitting
    passage_target_tokens: int = 120
    passage_max_tokens: int = 240
    # Prerequisite context
    prereq_max_tokens: int = 400
    # Upload limit
    max_upload_bytes: int = 25 * 1024 * 1024
