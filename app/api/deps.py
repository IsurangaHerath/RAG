"""Dependency providers (section 5.6, `api/deps.py`).

These are FastAPI `Depends()` factories that inject the shared
components without creating them per request. The embedder and the Chroma
index are built once and reused. The document registry is not a provider:
its SQLite connection is thread-bound, so each route opens and closes its
own. No secrets are constructed here; the `LLMClient` builds its delegate
from `Settings` lazily, so routes stay clean.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated

from fastapi import Depends, HTTPException, status

from app.config import Settings, get_settings
from app.embeddings.base import Embedder
from app.generation.llm_client import LLMClient
from app.storage.chroma import ChromaIndex

__all__ = [
    "get_chroma_index",
    "get_embedder",
    "get_llm_client",
    "get_settings_dep",
]


def get_settings_dep() -> Settings:
    return get_settings()


@lru_cache(maxsize=1)
def _build_embedder() -> Embedder:
    """Build the embedder once. Failures are not cached, so a retry rebuilds."""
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
    """Return the shared embedder (OpenAI or local, per settings)."""
    return _build_embedder()


@lru_cache(maxsize=1)
def _build_chroma_index() -> ChromaIndex:
    """Build the process-wide index once. Failures are not cached, so a retry rebuilds."""
    settings = get_settings()
    return ChromaIndex(
        persist_directory=settings.chroma_persist_dir,
        embedder=_build_embedder(),
    )


def get_chroma_index() -> ChromaIndex:
    """Return the shared Chroma index, created on first use and reused after."""
    return _build_chroma_index()


def get_llm_client(settings: Annotated[Settings, Depends(get_settings_dep)]) -> LLMClient:
    """Build the LLM adapter from settings; fails lazily on missing key."""
    return LLMClient(settings=settings)
