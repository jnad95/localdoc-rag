"""Local embedding wrapper using sentence-transformers (lazy singleton)."""

from __future__ import annotations

import threading
from typing import Callable, Optional

from .config import get_settings

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_lock = threading.Lock()
_model = None
_model_name: Optional[str] = None


def _get_model(model_name: Optional[str] = None):
    """Lazily load and cache the SentenceTransformer model."""
    global _model, _model_name
    target = model_name or get_settings().embedding_model
    if _model is not None and _model_name == target:
        return _model
    with _lock:
        if _model is not None and _model_name == target:
            return _model
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(target)
        _model_name = target
        return _model


def _needs_bge_prefix(model_name: str) -> bool:
    return "bge" in model_name.lower()


def embed_docs(
    texts: list[str],
    batch_size: int = 32,
    model_name: Optional[str] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> list[list[float]]:
    """Embed document chunks in batches with L2 normalization (no query prefix)."""
    if not texts:
        return []
    model = _get_model(model_name)
    total = len(texts)
    vectors: list[list[float]] = []
    for start in range(0, total, batch_size):
        batch = texts[start : start + batch_size]
        encoded = model.encode(
            batch,
            batch_size=len(batch),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        for row in encoded:
            vectors.append([float(x) for x in row])
        if progress_cb is not None:
            progress_cb(min(start + len(batch), total), total)
    return vectors


def embed_query(query: str, model_name: Optional[str] = None) -> list[float]:
    """Embed a single search query, applying the bge instruction prefix when needed."""
    target = model_name or get_settings().embedding_model
    text = f"{BGE_QUERY_PREFIX}{query}" if _needs_bge_prefix(target) else query
    model = _get_model(target)
    encoded = model.encode(
        [text],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return [float(x) for x in encoded[0]]
