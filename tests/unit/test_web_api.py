"""Offline tests for the browser interface and document endpoints.

The app runs through FastAPI's TestClient with the embedder replaced by the
offline FakeEmbedder and a temporary data directory. No network, no API key,
no model download.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_chroma_index, get_embedder
from app.config import get_settings
from app.main import create_app
from app.storage.chroma import ChromaIndex
from tests.fakes import FakeEmbedder


@pytest.fixture
def client(tmp_path, monkeypatch) -> Iterator[TestClient]:
    data_dir = tmp_path / "data"
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    get_settings.cache_clear()

    embedder = FakeEmbedder()
    index = ChromaIndex(persist_directory=data_dir / "chroma", embedder=embedder)
    app = create_app()
    app.dependency_overrides[get_embedder] = lambda: embedder
    app.dependency_overrides[get_chroma_index] = lambda: index
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        get_settings.cache_clear()


def _upload(client: TestClient, name: str, data: bytes):  # type: ignore[no-untyped-def]
    return client.post("/v1/documents", files={"file": (name, data, "text/plain")})


def test_index_page_is_served(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "Technical Document Intelligence" in response.text


def test_upload_list_and_delete_round_trip(client: TestClient) -> None:
    response = _upload(client, "notes.txt", b"Payments settle within two business days.\n")
    assert response.status_code == 201
    body = response.json()
    assert body["status"] == "indexed"
    assert body["filename"] == "notes.txt"
    assert body["chunk_count"] >= 1

    listing = client.get("/v1/documents").json()
    assert listing["total"] == 1
    assert listing["results"][0]["filename"] == "notes.txt"

    deleted = client.delete(f"/v1/documents/{body['doc_id']}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert client.get("/v1/documents").json()["total"] == 0


def test_same_filename_replaces_the_document(client: TestClient) -> None:
    _upload(client, "notes.txt", b"First version of the notes.\n")
    _upload(client, "notes.txt", b"Second version, entirely different text.\n")
    listing = client.get("/v1/documents").json()
    assert listing["total"] == 1


def test_path_like_filename_is_reduced_to_its_name(client: TestClient) -> None:
    response = _upload(client, "../../secret/notes.txt", b"Some text.\n")
    assert response.status_code == 201
    assert response.json()["filename"] == "notes.txt"


def test_unsupported_extension_is_rejected(client: TestClient) -> None:
    response = _upload(client, "malware.exe", b"not a document")
    assert response.status_code == 400
    assert "unsupported file type" in response.json()["detail"]


def test_oversize_upload_is_rejected(client: TestClient) -> None:
    response = _upload(client, "big.txt", b"a" * (1024 * 1024 + 1))
    assert response.status_code == 413


def test_delete_unknown_document_is_404(client: TestClient) -> None:
    response = client.delete("/v1/documents/doc_0000000000000000")
    assert response.status_code == 404
    assert response.json()["code"] == "not_found"
