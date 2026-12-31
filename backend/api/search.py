"""Retrieval-only endpoint: inspect what a retriever returns, without calling the LLM.

Used for debugging in the UI, and by the retrieval experiments that compare dense, BM25
and hybrid retrieval.
"""

import time
from collections.abc import Callable

from fastapi import APIRouter, Depends, Request

from backend.api.chat import LLM_ERROR_STATUS
from backend.api.dependencies import (
    api_error,
    charge_public_use,
    get_principal,
    get_repository,
    get_retriever_factory,
    validate_document_ids,
)
from backend.auth import Principal
from backend.config import get_settings
from backend.generation.llm_client import LLMError
from backend.retrieval.hybrid_search import Retriever, RetrievalUnavailableError
from backend.schemas import SearchRequest, SearchResponse
from backend.storage.repositories import DocumentRepository

router = APIRouter(prefix="/api/retrieval", tags=["retrieval"])


@router.post("/search", response_model=SearchResponse)
def search(
    request: SearchRequest,
    http: Request,
    principal: Principal = Depends(get_principal),
    retriever_factory: Callable[[str], Retriever] = Depends(get_retriever_factory),
    repository: DocumentRepository = Depends(get_repository),
) -> SearchResponse:
    validate_document_ids(request.document_ids, repository)
    charge_public_use("search", http, principal)
    settings = get_settings()
    top_k = request.top_k or settings.retrieval_top_k
    started = time.perf_counter()
    try:
        retriever = retriever_factory(request.retriever or settings.retrieval_mode)
        results = retriever.search(request.query, top_k, request.document_ids)
    except RetrievalUnavailableError as exc:
        raise api_error(503, "retrieval_unavailable", str(exc)) from exc
    except LLMError as exc:  # the embedding API failed (e.g. rate limit) in dense-only mode
        raise api_error(LLM_ERROR_STATUS.get(exc.code, 502), exc.code, exc.message) from exc
    latency_ms = (time.perf_counter() - started) * 1000

    return SearchResponse(
        query=request.query, retriever=retriever.name, top_k=top_k,
        results=results, latency_ms=round(latency_ms, 2),
    )
