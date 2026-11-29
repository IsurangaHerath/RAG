"""Offline tests for LocalEmbedder's own behaviour (beyond the shared contract suite).

The fastembed model is replaced by a stub, so nothing is downloaded.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np
import pytest

from app.domain.errors import DependencyError, ValidationError
from app.embeddings.factory import build_embedder
from app.embeddings.local_embedder import LocalEmbedder


class _ScriptedModel:
    """Yields the vectors it was given, so each test controls the output exactly."""

    def __init__(self, vectors: list[list[float]]) -> None:
        self._vectors = vectors

    def embed(self, documents: Iterable[str]) -> Iterator[np.ndarray]:
        del documents
        for vector in self._vectors:
            yield np.asarray(vector, dtype=np.float32)


class _FailingModel:
    def embed(self, documents: Iterable[str]) -> Iterator[np.ndarray]:
        del documents
        raise RuntimeError("onnx runtime exploded")
        yield  # pragma: no cover - makes this a generator


def test_vectors_are_plain_python_floats() -> None:
    embedder = LocalEmbedder(_ScriptedModel([[0.25, 0.5, 0.75]]), model_name="stub")
    (vector,) = embedder.embed_documents(["one"])
    assert isinstance(vector, list)
    assert all(type(component) is float for component in vector)


def test_empty_batch_returns_empty_without_calling_the_model() -> None:
    embedder = LocalEmbedder(_FailingModel(), model_name="stub")
    assert embedder.embed_documents([]) == []


def test_blank_text_is_rejected_with_the_contract_code() -> None:
    embedder = LocalEmbedder(_ScriptedModel([[1.0]]), model_name="stub")
    with pytest.raises(ValidationError) as excinfo:
        embedder.embed_documents(["  "])
    assert excinfo.value.code == "empty_embedding_input"


def test_model_failure_becomes_dependency_error() -> None:
    embedder = LocalEmbedder(_FailingModel(), model_name="stub")
    with pytest.raises(DependencyError) as excinfo:
        embedder.embed_query("question")
    assert excinfo.value.code == "dependency_unavailable"


def test_wrong_vector_count_is_refused() -> None:
    embedder = LocalEmbedder(_ScriptedModel([[1.0, 0.0]]), model_name="stub")
    with pytest.raises(DependencyError) as excinfo:
        embedder.embed_documents(["a", "b"])
    assert excinfo.value.code == "embedding_count_mismatch"


def test_non_finite_component_is_refused() -> None:
    embedder = LocalEmbedder(_ScriptedModel([[1.0, float("nan")]]), model_name="stub")
    with pytest.raises(DependencyError) as excinfo:
        embedder.embed_query("question")
    assert excinfo.value.code == "embedding_invalid_vector"


def test_dimension_change_between_calls_is_refused() -> None:
    model = _ScriptedModel([[1.0, 0.0]])
    embedder = LocalEmbedder(model, model_name="stub")
    embedder.embed_query("first")
    model._vectors = [[1.0, 0.0, 0.0]]
    with pytest.raises(DependencyError) as excinfo:
        embedder.embed_query("second")
    assert excinfo.value.code == "embedding_dimension_mismatch"


def test_factory_defaults_to_openai_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.config import Settings

    called: dict[str, bool] = {"openai": False, "local": False}

    class _OpenAI:
        @classmethod
        def from_settings(cls, settings: Settings) -> str:
            called["openai"] = True
            return "openai"

    monkeypatch.setattr("app.embeddings.openai_embedder.OpenAIEmbedder", _OpenAI)
    settings = Settings(openai_api_key="sk-test-value")
    assert settings.embedding_provider == "openai"
    assert build_embedder(settings) == "openai"
    assert called["openai"] is True
