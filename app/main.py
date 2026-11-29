"""FastAPI application factory and entrypoint (`uvicorn app.main:app`).

Wires the routers and maps typed `RAGError`s to their HTTP status codes
with the `{code, message}` body from `RAGError.to_dict()`. `detail` is
never returned to clients.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse

from app.api.routes import documents, health, query
from app.domain.errors import RAGError

_WEB_PAGE = Path(__file__).resolve().parent / "web" / "index.html"


def create_app() -> FastAPI:
    app = FastAPI(title="Technical Document Intelligence RAG")
    app.include_router(health.router)
    app.include_router(query.router)
    app.include_router(documents.router)

    @app.exception_handler(RAGError)
    async def _rag_error_handler(_request: Request, exc: RAGError) -> JSONResponse:
        return JSONResponse(status_code=exc.http_status, content=exc.to_dict())

    @app.get("/", include_in_schema=False)
    def web_interface() -> FileResponse:
        """The single-page browser interface for upload, documents and questions."""
        return FileResponse(_WEB_PAGE, media_type="text/html")

    return app


app = create_app()
