"""Application settings, loaded from environment variables and the local .env file.

Every tunable value (database, model names, chunk sizes, LLM provider) lives here so that
experiments are reproducible: the active configuration can be logged and compared.
Environment variables take precedence over values in .env. On Vercel, settings come from
the project's Environment Variables.
"""

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
VERCEL_MAX_UPLOAD_MB = 4.0  # Vercel rejects request bodies over 4.5 MB (multipart adds overhead)
VERCEL_MAX_DOCUMENT_CHUNKS = 250

logger = logging.getLogger(__name__)

# RAG_ENV_FILE overrides which settings file is read; an empty value reads none. The test
# suite sets it to "" so a developer's personal .env (e.g. AUTH_ENABLED=true) cannot change
# test behaviour.
_env_file_override = os.environ.get("RAG_ENV_FILE")
if _env_file_override is None:
    ENV_FILE: Path | None = PROJECT_ROOT / ".env"
else:
    ENV_FILE = Path(_env_file_override) if _env_file_override else None


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_version: str = "2.0.0"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # Database. On Vercel: the Neon Postgres connection string (Vercel's Neon integration
    # sets DATABASE_URL). Unset: a local SQLite file under DATA_DIR.
    database_url: str | None = Field(default=None, validation_alias=AliasChoices("database_url", "postgres_url"))
    data_dir: Path = Path("data")

    # Uploads. Vercel caps a request body at 4.5 MB, so on Vercel the limit is at most 4 MB
    # whatever is configured (see max_upload_bytes).
    max_upload_mb: float = Field(default=4.0, gt=0)

    # Pages with fewer visible (non-whitespace) characters are reported as empty,
    # e.g. scanned images or blank pages.
    min_page_chars: int = Field(default=20, ge=1)

    # Chunking (tokens = words and punctuation marks).
    chunk_size_tokens: int = Field(default=220, gt=0)
    chunk_overlap_tokens: int = Field(default=40, ge=0)

    # Embeddings: Gemini API (no local model). 768 dimensions keep the database small.
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL
    embedding_dimensions: int = Field(default=768, ge=128, le=3072)
    embedding_batch_size: int = Field(default=50, gt=0, le=100)
    # Free tier: 100 embedded texts per minute (each text counts as one request).
    embedding_requests_per_minute: int = Field(default=90, gt=0)
    # An upload is embedded within its request: at 90 texts per minute, 250 chunks take
    # about 3 minutes. Larger documents are refused up front when a limit applies. Unset
    # means no limit, except on Vercel (300 s per function call), where it is 250.
    max_document_chunks: int | None = Field(default=None, gt=0)

    # Retrieval. retrieval_top_k passages are sent to the LLM.
    retrieval_mode: Literal["dense", "bm25", "hybrid"] = "hybrid"
    retrieval_top_k: int = Field(default=8, gt=0, validation_alias=AliasChoices("retrieval_top_k", "dense_top_k"))
    # Hybrid: candidates taken from each retriever before fusion, and the RRF constant.
    hybrid_candidates_per_retriever: int = Field(default=20, gt=0)
    rrf_k: int = Field(default=60, ge=0)
    # BM25: term-frequency saturation (k1) and document-length normalization (b).
    bm25_k1: float = Field(default=1.5, ge=0)
    bm25_b: float = Field(default=0.75, ge=0, le=1)

    # Citation verification (one extra LLM call per answer; recovery adds up to 2 per attempt).
    verification_enabled: bool = True
    # Regenerate (with more evidence and the verifier's feedback) at most this many times.
    max_recovery_attempts: int = Field(default=1, ge=0, le=2)
    # Passages retrieved for a recovery attempt (more evidence than the first attempt).
    recovery_top_k: int = Field(default=12, gt=0, le=50)
    # "remove": unsupported claims are dropped from the answer (and listed separately);
    # "flag": they stay in the answer, marked, and the answer is "contains_unresolved_claims".
    unsupported_claim_policy: Literal["remove", "flag"] = "remove"
    verification_max_claims_per_call: int = Field(default=10, gt=0)
    # On Vercel (300 s per request), recovery is skipped when another attempt would not
    # finish within this many seconds. Not applied locally, so evaluations stay comparable.
    answer_time_budget_seconds: float = Field(default=230, gt=0)

    # Browser origins allowed to call the API from another site (comma-separated), e.g. the
    # Cloudflare Pages address of the UI. Empty: only same-site pages (the UI this app serves).
    cors_allow_origins: str = ""

    # Login. Off by default for local development; turn it on before exposing the app.
    # With it on, requests fail closed (500) unless a secret key and an admin exist.
    auth_enabled: bool = False
    auth_secret_key: SecretStr | None = None
    auth_token_ttl_minutes: int = Field(default=480, gt=0, le=10080)

    # Public demo: with login enabled, visitors without an account can read, search and ask
    # (as a read-only "visitor"); uploads, deletions and reviews still need an admin login.
    # Visitors share your Gemini quota, so their questions and searches are capped per day
    # (UTC) per visitor (by IP address) and for the whole site.
    public_access: bool = False
    public_questions_per_visitor: int = Field(default=10, ge=0)
    public_questions_per_day: int = Field(default=100, ge=0)
    public_searches_per_visitor: int = Field(default=50, ge=0)
    public_searches_per_day: int = Field(default=500, ge=0)

    # Evaluation dataset location (the file ships with the code).
    evaluation_dir: Path = Path("evaluation")
    # Pace answer-evaluation runs to the provider's per-minute request quota.
    eval_requests_per_minute: int = Field(default=5, gt=0)

    # LLM provider (Google Gemini). The key is a SecretStr so it never appears in logs.
    llm_provider: str = "gemini"
    gemini_api_key: SecretStr | None = None
    # A free-tier model by default. Changing it may select a model without a free tier.
    gemini_model: str = "gemini-3.8-flash"
    # Reasoning depth: higher is more thorough but slower and uses more of the quota.
    gemini_thinking_level: Literal["low", "medium", "high"] = "medium"
    # Includes Gemini's thinking tokens.
    llm_max_tokens: int = Field(default=16000, gt=0)
    # Below Vercel's 300 s function limit, leaving time for retrieval and verification.
    llm_timeout_seconds: float = Field(default=90.0, gt=0)

    @field_validator("embedding_model_name")
    @classmethod
    def _replace_local_embedding_model(cls, value: str) -> str:
        # A .env from version 1 names a local sentence-transformers model, which no longer runs here.
        if value.startswith(("sentence-transformers/", "BAAI/", "intfloat/")):
            logger.warning("EMBEDDING_MODEL_NAME=%s is a local model (removed in v2); using %s. Update your .env.",
                           value, DEFAULT_EMBEDDING_MODEL)
            return DEFAULT_EMBEDDING_MODEL
        return value

    @field_validator("retrieval_mode", mode="before")
    @classmethod
    def _replace_rerank_mode(cls, value):
        if value == "hybrid_rerank":  # cross-encoder reranking was removed in v2
            logger.warning("RETRIEVAL_MODE=hybrid_rerank was removed (no reranker on Vercel); using hybrid.")
            return "hybrid"
        return value

    @field_validator("data_dir", "evaluation_dir")
    @classmethod
    def _resolve_dir(cls, value: Path) -> Path:
        return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()

    @model_validator(mode="after")
    def _check_chunking(self) -> "Settings":
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError("chunk_overlap_tokens must be smaller than chunk_size_tokens")
        return self

    @property
    def database_location(self) -> str:
        """The connection URL. Contains the database password: never log or print it."""
        return self.database_url or f"sqlite:///{(self.data_dir / 'rag.db').as_posix()}"

    @property
    def database_label(self) -> str:
        """A description of the database that is safe to show (no credentials)."""
        url = self.database_location
        if url.startswith("sqlite"):
            return f"SQLite file {url.split(':///', 1)[-1]}"
        host = url.split("@", 1)[-1].split("/", 1)[0].split("?", 1)[0]
        return f"Postgres at {host}"

    @property
    def dataset_path(self) -> Path:
        return self.evaluation_dir / "datasets" / "questions.jsonl"

    @property
    def effective_max_upload_mb(self) -> float:
        return min(self.max_upload_mb, VERCEL_MAX_UPLOAD_MB) if os.environ.get("VERCEL") else self.max_upload_mb

    @property
    def effective_max_document_chunks(self) -> int | None:
        if self.max_document_chunks is not None:
            return self.max_document_chunks
        return VERCEL_MAX_DOCUMENT_CHUNKS if os.environ.get("VERCEL") else None

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip().rstrip("/") for o in self.cors_allow_origins.split(",") if o.strip()]

    @property
    def effective_answer_time_budget(self) -> float | None:
        return self.answer_time_budget_seconds if os.environ.get("VERCEL") else None

    @property
    def max_upload_bytes(self) -> int:
        return int(self.effective_max_upload_mb * 1024 * 1024)

    @property
    def llm_model(self) -> str:
        """Provider-neutral name used in health checks and logs."""
        return self.gemini_model

    @property
    def llm_configured(self) -> bool:
        if self.gemini_api_key is None:
            return False
        key = self.gemini_api_key.get_secret_value().strip()
        # The .env.example placeholder does not count as a configured key.
        return bool(key) and key != "your-api-key-here"


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings (cached; call get_settings.cache_clear() in tests)."""
    return Settings()
