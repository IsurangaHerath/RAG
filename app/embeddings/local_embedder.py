"""Local embedder: fastembed (ONNX) running inside the process, no network.

Implements the `Embedder` contract (`app/embeddings/base.py`) so it can
replace `OpenAIEmbedder` when the embedding provider is ``local``. Documents
and queries go through the same ``embed`` call, which keeps
``embed_query(t) == embed_documents([t])[0]`` as the contract requires.

The model object is injected, so tests substitute a stub and never download
weights. ``from_settings`` builds the real fastembed model.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, Protocol

from app.domain.errors import DependencyError
from app.embeddings.base import require_embedding_text

if TYPE_CHECKING:
    from app.config import Settings

__all__ = ["LocalEmbedder"]


class _TextModel(Protocol):
    """The slice of ``fastembed.TextEmbedding`` this adapter uses."""

    def embed(self, documents: Iterable[str]) -> Iterable[Any]: ...


class LocalEmbedder:
    """`Embedder` backed by a local fastembed model."""

    def __init__(self, model: _TextModel, *, model_name: str) -> None:
        self._model = model
        self._model_name = model_name
        self._dimension: int | None = None

    @classmethod
    def from_settings(cls, settings: Settings) -> LocalEmbedder:
        """Load the configured fastembed model (weights come from the local cache)."""
        from fastembed import TextEmbedding

        try:
            model = TextEmbedding(model_name=settings.embedding_model)
        except Exception as exc:
            raise DependencyError(
                "The local embedding model could not be loaded",
                code="dependency_unavailable",
                detail=f"{type(exc).__name__}: {exc}",
            ) from exc
        return cls(model, model_name=settings.embedding_model)

    @property
    def model(self) -> str:
        return self._model_name

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        for text in texts:
            require_embedding_text(text)
        return self._vectors(list(texts))

    def embed_query(self, text: str) -> list[float]:
        require_embedding_text(text)
        return self._vectors([text])[0]

    def _vectors(self, texts: list[str]) -> list[list[float]]:
        try:
            raw = list(self._model.embed(texts))
        except Exception as exc:
            raise DependencyError(
                "The local embedding model failed",
                code="dependency_unavailable",
                detail=f"{type(exc).__name__}: {exc}",
            ) from exc

        if len(raw) != len(texts):
            raise DependencyError(
                f"Expected {len(texts)} vector(s), got {len(raw)}",
                code="embedding_count_mismatch",
            )
        vectors = [self._validate(vector) for vector in raw]
        for vector in vectors:
            if self._dimension is None:
                self._dimension = len(vector)
            elif len(vector) != self._dimension:
                raise DependencyError(
                    f"Embedding dimension changed from {self._dimension} to {len(vector)}",
                    code="embedding_dimension_mismatch",
                )
        return vectors

    @staticmethod
    def _validate(vector: Any) -> list[float]:
        """Return a plain ``list[float]``; reject empty or non-finite components."""
        try:
            components = [float(x) for x in vector]
        except (TypeError, ValueError) as exc:
            raise DependencyError(
                "The local model returned a malformed vector",
                code="embedding_invalid_vector",
                detail=type(exc).__name__,
            ) from exc
        if not components or not all(math.isfinite(x) for x in components):
            raise DependencyError(
                "The local model returned an empty or non-finite vector",
                code="embedding_invalid_vector",
            )
        return components
