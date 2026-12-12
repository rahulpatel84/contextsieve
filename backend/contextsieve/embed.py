"""Local dense embeddings via fastembed (ONNX, CPU). Lazily loaded, shared per model."""

from __future__ import annotations

import threading

import numpy as np

from .config import Settings

_MODELS: dict[tuple[str, str], object] = {}
_LOCK = threading.Lock()


class Embedder:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model_name = settings.embed_model
        self.error: str | None = None
        self._model = None

    def _load(self):
        if self._model is not None or self.error is not None or not self.settings.embeddings_enabled:
            return self._model
        key = (self.model_name, self.settings.model_dir)
        with _LOCK:
            if key in _MODELS:
                self._model = _MODELS[key]
                return self._model
            try:
                from fastembed import TextEmbedding

                model = TextEmbedding(self.model_name, cache_dir=self.settings.model_dir)
                _MODELS[key] = model
                self._model = model
            except Exception as exc:  # pragma: no cover - depends on environment
                self.error = repr(exc)
        return self._model

    @property
    def available(self) -> bool:
        return self._load() is not None

    @staticmethod
    def _normalise(arr: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(arr, axis=-1, keepdims=True)
        norms[norms == 0] = 1.0
        return (arr / norms).astype(np.float32)

    def embed_passages(self, texts: list[str]) -> np.ndarray | None:
        model = self._load()
        if model is None or not texts:
            return None
        vecs = list(model.passage_embed([t[:2000] for t in texts], batch_size=64))  # type: ignore[attr-defined]
        return self._normalise(np.asarray(vecs, dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray | None:
        model = self._load()
        if model is None:
            return None
        vec = next(iter(model.query_embed([text])))  # type: ignore[attr-defined]
        return self._normalise(np.asarray(vec, dtype=np.float32))
