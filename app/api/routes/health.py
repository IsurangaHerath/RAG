"""Health and readiness endpoints (section 5.6, `routes/health.py`).

`/healthz` is a liveness check — the process is running.
`/readyz` checks that the two dependencies (`ChromaIndex`, `LLMClient`)
are configured. A missing `OPENAI_API_KEY` makes `LLMClient` unavailable,
so readiness fails with `503`; the health endpoint stays `200` because
liveness does not require external connectivity (section 5.6, architecture).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Response
from fastapi.responses import JSONResponse

from app.api.deps import get_chroma_index, get_settings_dep
from app.api.schemas import HealthResponse, ReadyResponse
from app.config import Settings
from app.storage.chroma import ChromaIndex

router = APIRouter(tags=["health"])


@router.get("/healthz", response_model=HealthResponse)
async def healthz() -> HealthResponse:
    """Liveness: the process is alive (section 5.6)."""
    return HealthResponse(status="ok")


@router.get("/readyz", response_model=ReadyResponse)
async def readyz(
    settings: Annotated[Settings, Depends(get_settings_dep)],
    index: Annotated[ChromaIndex, Depends(get_chroma_index)],
) -> Response:
    """Readiness: Chroma index and OpenAI key are configured (section 5.6).

    A missing `OPENAI_API_KEY` makes `openai: unavailable` and the response
    `503 not_ready`, so a load balancer can distinguish "not ready" from a
    crash.
    """
    chroma_status = "ready" if index is not None else "unavailable"
    openai_status = "ready" if settings.has_openai_key else "unavailable"
    ready = chroma_status == "ready" and openai_status == "ready"
    body = ReadyResponse(
        status="ready" if ready else "not_ready",
        chroma=chroma_status,
        openai=openai_status,
    )
    return JSONResponse(
        status_code=200 if ready else 503,
        content=body.model_dump(),
    )
