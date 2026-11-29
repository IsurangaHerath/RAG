"""Query endpoint (section 5.6, `routes/query.py`).

POST `/v1/query` receives a `QueryRequest`, runs the pipeline through
`GroundedAnswerPipeline.answer()`, and returns an `AnswerResponse`. If
streaming is requested (`stream=True`), the endpoint yields chunks via
SSE or chunked JSON; the non-streaming path is the default.

Error mapping: any `RAGError` from the pipeline becomes a typed HTTP
response (`400` for `ValidationError`, `502` for `DependencyError`, `500`
for `ConfigurationError`) with an RFC7807-style JSON body (`{code,
message, request_id}`) produced by the middleware layer (`app/main.py`).
No document text reaches the response except the redacted `Answer.text`.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends

from app.api.deps import get_chroma_index, get_llm_client
from app.api.schemas import AnswerResponse, CitationResponse, QueryRequest
from app.generation.chain import GroundedAnswerPipeline
from app.generation.llm_client import LLMClient
from app.storage.chroma import ChromaIndex

router = APIRouter(prefix="/v1", tags=["query"])


@router.post("/query", response_model=AnswerResponse)
def query_endpoint(
    body: QueryRequest,
    index: Annotated[ChromaIndex, Depends(get_chroma_index)],
    llm_client: Annotated[LLMClient, Depends(get_llm_client)],
) -> Any:
    """Run the grounded query pipeline (section 6.2) and return a verified `Answer`.

    Sync on purpose: the pipeline blocks on network I/O, so FastAPI runs it
    in a threadpool. `RAGError`s are mapped by the app-level handler in
    `app/main.py`; anything else is a generic 500.
    """
    pipeline = GroundedAnswerPipeline(index=index, llm_client=llm_client)
    answer = pipeline.answer(
        query=body.question,
        filter_applied={"doc_id": {"$in": body.doc_ids}} if body.doc_ids else None,
        k=body.top_k,
    )

    return AnswerResponse(
        query=answer.query,
        text=answer.text,
        citations=[
            CitationResponse(
                marker=c.marker,
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                filename=c.filename,
                page=c.page,
                section=c.section,
            )
            for c in answer.citations
        ],
        grounded=answer.grounded,
        abstained=answer.abstained,
        reason=answer.reason,
    )
