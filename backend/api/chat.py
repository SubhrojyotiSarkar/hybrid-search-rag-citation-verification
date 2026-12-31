"""Question answering endpoint."""

import logging

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel

from backend.api.dependencies import (
    api_error,
    charge_public_use,
    get_answer_generator,
    get_principal,
    get_public_quota,
    get_repository,
    validate_document_ids,
)
from backend.auth import Principal
from backend.generation.answer_generator import AnswerGenerator
from backend.generation.llm_client import LLMError
from backend.schemas import AskRequest, AskResponse
from backend.storage.repositories import DocumentRepository

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chat", tags=["chat"])

# HTTP status per LLMError code; anything unlisted is a 502 (bad response from upstream).
LLM_ERROR_STATUS = {
    "llm_rate_limited": 429,
    "llm_unavailable": 503,
    "llm_auth_failed": 503,
    "llm_permission_denied": 503,
    "llm_model_not_found": 503,
    "llm_refused": 422,
}


class PublicUsage(BaseModel):
    limited: bool  # false for signed-in users
    questions_remaining: int | None = None
    questions_limit: int | None = None
    searches_remaining: int | None = None
    searches_limit: int | None = None


@router.get("/usage", response_model=PublicUsage)
def usage(http: Request, principal: Principal = Depends(get_principal)) -> PublicUsage:
    """How many free questions and searches this visitor has left today."""
    if not principal.anonymous:
        return PublicUsage(limited=False)
    quota = get_public_quota(http)
    asks, searches = quota.usage("ask", http), quota.usage("search", http)
    return PublicUsage(limited=True, questions_remaining=asks.remaining, questions_limit=asks.limit,
                       searches_remaining=searches.remaining, searches_limit=searches.limit)


@router.post("/ask", response_model=AskResponse)
def ask(
    request: AskRequest,
    http: Request,
    principal: Principal = Depends(get_principal),
    generator: AnswerGenerator = Depends(get_answer_generator),
    repository: DocumentRepository = Depends(get_repository),
) -> AskResponse:
    validate_document_ids(request.document_ids, repository)
    charge_public_use("ask", http, principal)
    try:
        return generator.answer(request.question, request.document_ids)
    except LLMError as exc:
        logger.warning("Answer generation failed: %s (%s)", exc.code, exc.message)
        raise api_error(LLM_ERROR_STATUS.get(exc.code, 502), exc.code, exc.message) from exc
    except Exception as exc:
        logger.exception("Unexpected error while answering")
        raise api_error(500, "internal_error", "Unexpected error while answering the question.") from exc
