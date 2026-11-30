"""Dependency providers (section 5.6, `api/deps.py`).

These are FastAPI `Depends()` factories that inject the shared
components without creating them per request. The embedder and the Chroma
index are built once and reused. The document registry is not a provider:
its SQLite connection is thread-bound, so each route opens and closes its
own. No secrets are constructed here; the `LLMClient` builds its delegate
from `Settings` lazily, so routes stay clean.
"""

from __future__ import annotations

import secrets
import threading
from typing import Annotated

from fastapi import Depends, Header, HTTPException, status

from app.config import Settings, get_settings
from app.embeddings.base import Embedder
from app.generation.llm_client import LLMClient
from app.storage.chroma import ChromaIndex

__all__ = [
    "get_chroma_index",
    "get_embedder",
    "get_llm_client",
    "get_settings_dep",
    "require_api_key",
]


def get_settings_dep() -> Settings:
    return get_settings()


def require_api_key(
    settings: Annotated[Settings, Depends(get_settings_dep)],
    x_api_key: Annotated[str | None, Header()] = None,
) -> None:
    """Reject requests lacking the configured `X-API-Key` (no-op when unset)."""
    if settings.api_key is None:
        return
    expected = settings.api_key.get_secret_value().encode()
    supplied = (x_api_key or "").encode()
    if not secrets.compare_digest(supplied, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid API key")


_build_lock = threading.RLock()
_embedder: Embedder | None = None
_chroma_index: ChromaIndex | None = None


def _create_embedder() -> Embedder:
    from app.embeddings.factory import build_embedder

    try:
        return build_embedder(get_settings())
    except Exception as exc:
        # A missing key surfaces here as `ConfigurationError`; any other
        # failure is dependency trouble (`dependency_unavailable`).
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Embedding service unavailable: {type(exc).__name__}",
        ) from exc


def get_embedder() -> Embedder:
    """Return the shared embedder (OpenAI or local, per settings).

    Built under a lock: concurrent first requests must not race to build it.
    A failed build is not cached, so the next request retries.
    """
    global _embedder
    with _build_lock:
        if _embedder is None:
            _embedder = _create_embedder()
        return _embedder


def get_chroma_index() -> ChromaIndex:
    """Return the shared Chroma index, created once under a lock.

    chromadb's PersistentClient is not safe to construct concurrently for the
    same path (it raises KeyError in its shared-system registry), so the first
    creation is serialised. Failures are not cached.
    """
    global _chroma_index
    with _build_lock:
        if _chroma_index is None:
            settings = get_settings()
            _chroma_index = ChromaIndex(
                persist_directory=settings.chroma_persist_dir,
                embedder=get_embedder(),
            )
        return _chroma_index


def get_llm_client(settings: Annotated[Settings, Depends(get_settings_dep)]) -> LLMClient:
    """Build the LLM adapter from settings; fails lazily on missing key."""
    return LLMClient(settings=settings)
