"""Document management endpoints (section 5.6, `routes/documents.py`).

- `POST /v1/documents`: upload one PDF/TXT/Markdown file, index it, return its status.
- `GET /v1/documents`: list registered documents (no text, no hashes).
- `DELETE /v1/documents/{doc_id}`: remove the document's chunks and its record.

Uploads are staged under the real (sanitised) filename in a temporary
directory, so the indexer records that filename as the document's name, then
the staging directory is removed. The same filename replaces the document.

The registry's SQLite connection is thread-bound, so each route opens its own
registry and closes it, rather than sharing one across worker threads.
"""

from __future__ import annotations

import shutil
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile

from app.api.deps import get_chroma_index, get_embedder, get_settings_dep
from app.api.schemas import DocumentListResponse, DocumentStatusResponse
from app.config import Settings
from app.domain.errors import NotFoundError
from app.domain.models import EXTENSION_TO_MEDIA_TYPE
from app.embeddings.base import Embedder
from app.ingestion.indexer import index_directory
from app.storage.chroma import ChromaIndex
from app.storage.registry import DocumentRegistry

router = APIRouter(prefix="/v1/documents", tags=["documents"])

_MAX_LIST_PAGE = 200
_MAX_FILENAME_CHARS = 255
_WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL"} | {
    f"{p}{i}" for p in ("COM", "LPT") for i in range(1, 10)
}


@contextmanager
def _open_registry() -> Iterator[DocumentRegistry]:
    registry = DocumentRegistry()
    try:
        yield registry
    finally:
        registry.close()


def _safe_name(raw: str | None) -> str:
    """Reduce an uploaded filename to a bare name, rejecting empty or path-like input."""
    # PureWindowsPath treats both `/` and `\` as separators on every platform.
    name = PureWindowsPath(raw or "").name.strip()
    if not name or name in {".", ".."}:
        raise HTTPException(status_code=400, detail="upload needs a filename")
    if len(name) > _MAX_FILENAME_CHARS or any(ord(ch) < 32 or ch in '<>:"|?*' for ch in name):
        raise HTTPException(status_code=400, detail="invalid filename")
    if name.split(".")[0].upper() in _WINDOWS_RESERVED:
        raise HTTPException(status_code=400, detail="invalid filename")
    return name


@router.post("", response_model=DocumentStatusResponse, status_code=201)
def upload_document(
    file: Annotated[UploadFile, File()],
    settings: Annotated[Settings, Depends(get_settings_dep)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
    index: Annotated[ChromaIndex, Depends(get_chroma_index)],
) -> DocumentStatusResponse:
    """Index one uploaded document and report the outcome."""
    name = _safe_name(file.filename)
    if Path(name).suffix.lower() not in EXTENSION_TO_MEDIA_TYPE:
        allowed = ", ".join(sorted(EXTENSION_TO_MEDIA_TYPE))
        raise HTTPException(status_code=400, detail=f"unsupported file type; allowed: {allowed}")

    limit = settings.max_upload_mb * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(
            status_code=413,
            detail=f"file is larger than the {settings.max_upload_mb} MB limit",
        )

    staging = settings.data_dir / "staging" / uuid.uuid4().hex
    staging.mkdir(parents=True)
    try:
        (staging / name).write_bytes(data)
        with _open_registry() as registry:
            result = index_directory(
                staging,
                embedder=embedder,
                store=index,
                registry=registry,
                recursive=False,
            )
            if not result.outcomes:
                raise HTTPException(status_code=400, detail="no supported content in upload")
            outcome = result.outcomes[0]
            record = registry.get(outcome.doc_id)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    status_value = (
        str(outcome.status) if outcome.status else (str(record.status) if record else "unknown")
    )
    error = record.error if record and record.error else None
    if error is None and outcome.is_failed:
        error = outcome.reason or outcome.code
    return DocumentStatusResponse(
        doc_id=outcome.doc_id,
        filename=name,
        status=status_value,
        chunk_count=outcome.chunk_count,
        error=error,
    )


@router.get("", response_model=DocumentListResponse)
def list_documents(
    limit: Annotated[int, Query(ge=1, le=_MAX_LIST_PAGE)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> DocumentListResponse:
    """Return one page of registered documents, plus the total count."""
    with _open_registry() as registry:
        records = registry.list(limit=limit, offset=offset)
        total = registry.count()
    return DocumentListResponse(
        results=[
            DocumentStatusResponse(
                doc_id=record.doc_id,
                filename=record.filename,
                status=str(record.status),
                error=record.error,
            )
            for record in records
        ],
        total=total,
    )


@router.delete("/{doc_id}")
def delete_document(
    doc_id: str,
    index: Annotated[ChromaIndex, Depends(get_chroma_index)],
) -> dict[str, object]:
    """Remove a document's chunks, then its registry record.

    Chunks go first: if that fails, the record stays visible and the delete can
    be retried. A registry record is only removed once the index no longer holds
    the chunks.
    """
    with _open_registry() as registry:
        if registry.get(doc_id) is None:
            raise NotFoundError(f"document {doc_id} not found", code="not_found")
        chunks_removed = index.delete_document(doc_id)
        registry.delete(doc_id)
    return {"doc_id": doc_id, "deleted": True, "chunks_removed": chunks_removed}
