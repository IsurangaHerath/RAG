"""Offline tests for API-key auth, upload guards, headers and prompt hardening."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.api.deps import get_chroma_index, get_embedder
from app.api.routes.documents import _safe_name
from app.config import get_settings
from app.main import create_app
from app.storage.chroma import ChromaIndex
from tests.fakes import FakeEmbedder


@pytest.fixture
def secured(tmp_path, monkeypatch) -> Iterator[TestClient]:
    data_dir = tmp_path / "data"
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    monkeypatch.setenv("API_KEY", "s3cret-key")
    get_settings.cache_clear()
    embedder = FakeEmbedder()
    index = ChromaIndex(persist_directory=data_dir / "chroma", embedder=embedder)
    app = create_app()
    app.dependency_overrides[get_embedder] = lambda: embedder
    app.dependency_overrides[get_chroma_index] = lambda: index
    try:
        with TestClient(app) as client:
            yield client
    finally:
        get_settings.cache_clear()


def test_v1_requires_api_key(secured: TestClient) -> None:
    assert secured.get("/v1/documents").status_code == 401
    assert secured.get("/v1/documents", headers={"X-API-Key": "wrong"}).status_code == 401
    assert secured.get("/v1/documents", headers={"X-API-Key": "s3cret-key"}).status_code == 200


def test_health_and_index_stay_open(secured: TestClient) -> None:
    assert secured.get("/healthz").status_code == 200
    assert secured.get("/").status_code == 200


def test_security_headers_and_csp(secured: TestClient) -> None:
    response = secured.get("/")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert "script-src 'sha256-" in response.headers["content-security-policy"]


def test_oversized_content_length_rejected(secured: TestClient) -> None:
    response = secured.post(
        "/v1/documents",
        headers={"X-API-Key": "s3cret-key"},
        files={"file": ("big.txt", b"x" * (2 * 1024 * 1024), "text/plain")},
    )
    assert response.status_code == 413


@pytest.mark.parametrize("raw", [None, "", "..", "a\x00b.txt", "CON.txt", "x" * 300 + ".txt"])
def test_safe_name_rejects(raw: str | None) -> None:
    with pytest.raises(HTTPException):
        _safe_name(raw)


@pytest.mark.parametrize("raw", ["..\\..\\evil.txt", "../../evil.txt", "C:\\tmp\\evil.txt"])
def test_safe_name_strips_directories(raw: str) -> None:
    assert _safe_name(raw) == "evil.txt"
