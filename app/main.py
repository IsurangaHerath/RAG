"""FastAPI application factory and entrypoint (`uvicorn app.main:app`).

Wires the routers and maps typed `RAGError`s to their HTTP status codes
with the `{code, message}` body from `RAGError.to_dict()`. `detail` is
never returned to clients.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import re
from collections.abc import Awaitable, Callable
from pathlib import Path

from fastapi import Depends, FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse

from app.api.deps import require_api_key
from app.api.routes import documents, health, query
from app.config import get_settings
from app.domain.errors import RAGError

logger = logging.getLogger(__name__)

_WEB_PAGE = Path(__file__).resolve().parent / "web" / "index.html"

#: Multipart framing overhead allowed on top of the configured upload limit.
_MULTIPART_SLACK_BYTES = 64 * 1024


def _csp() -> str:
    """CSP for the single-page UI: the one inline script is allowed by hash."""
    html = _WEB_PAGE.read_text(encoding="utf-8")
    match = re.search(r"<script>(.*?)</script>", html, re.DOTALL)
    script_src = "'self'"
    if match:
        digest = base64.b64encode(hashlib.sha256(match.group(1).encode()).digest()).decode()
        script_src = f"'sha256-{digest}'"
    return (
        f"default-src 'none'; script-src {script_src}; style-src 'unsafe-inline'; "
        "connect-src 'self'; img-src 'self' data:; base-uri 'none'; "
        "form-action 'self'; frame-ancestors 'none'"
    )


def create_app() -> FastAPI:
    app = FastAPI(title="Technical Document Intelligence RAG")
    csp = _csp()
    app.include_router(health.router)
    app.include_router(query.router, dependencies=[Depends(require_api_key)])
    app.include_router(documents.router, dependencies=[Depends(require_api_key)])

    @app.middleware("http")
    async def _guard(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        """Reject oversized uploads early and add security headers."""
        if request.method == "POST" and request.url.path == "/v1/documents":
            limit = get_settings().max_upload_mb * 1024 * 1024 + _MULTIPART_SLACK_BYTES
            declared = request.headers.get("content-length", "")
            if declared.isdigit() and int(declared) > limit:
                return JSONResponse(status_code=413, content={"detail": "upload too large"})
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers.setdefault("Cache-Control", "no-store")
        if request.url.path == "/":
            response.headers["Content-Security-Policy"] = csp
        return response

    @app.exception_handler(Exception)
    async def _unhandled_error_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.error("unhandled error", exc_info=exc)
        return JSONResponse(
            status_code=500,
            content={"code": "internal_error", "message": "Internal server error."},
        )

    @app.exception_handler(RAGError)
    async def _rag_error_handler(_request: Request, exc: RAGError) -> JSONResponse:
        return JSONResponse(status_code=exc.http_status, content=exc.to_dict())

    @app.get("/", include_in_schema=False)
    def web_interface() -> FileResponse:
        """The single-page browser interface for upload, documents and questions."""
        return FileResponse(_WEB_PAGE, media_type="text/html")

    return app


app = create_app()
