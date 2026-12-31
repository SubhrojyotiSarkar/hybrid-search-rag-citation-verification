"""FastAPI entry point (local: uvicorn; Vercel: api/index.py imports `app`).

Run locally from the project root:
    .\\.venv\\Scripts\\python.exe -m uvicorn backend.main:app --reload
then open http://127.0.0.1:8000 (the web UI in public/ is served by this app locally;
on Vercel it is served by Vercel's CDN).

Services (database, embedder, LLM client, auth) are created on the first request rather
than in a startup hook: serverless platforms create and discard instances freely, and the
instance must work whichever request arrives first. Creation is cheap: no model is loaded.
"""

import logging
import os
import threading
import time
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.api import auth as auth_routes
from backend.api import chat, documents, evaluation, search
from backend.api.dependencies import get_principal
from backend.auth import AuthConfigurationError, build_auth
from backend.config import PROJECT_ROOT, get_settings
from backend.generation.llm_client import LLMClient, create_llm_client
from backend.ingestion.chunker import RegexTokenizer, Tokenizer
from backend.logging_config import configure_logging, new_request_id, request_id_var
from backend.retrieval.embeddings import Embedder, GeminiEmbedder
from backend.retrieval.hybrid_search import RetrievalServices
from backend.retrieval.index_cache import IndexCache
from backend.schemas import DocumentStatus, HealthResponse
from backend.storage.database import Database
from backend.storage.repositories import DocumentRepository

configure_logging(get_settings().log_level)
logger = logging.getLogger(__name__)
access_logger = logging.getLogger("backend.access")

PUBLIC_DIR = PROJECT_ROOT / "public"


def create_app(
    embedder: Embedder | None = None,
    tokenizer: Tokenizer | None = None,
    llm_client: LLMClient | None = None,
    public_dir: Path | None = PUBLIC_DIR,
) -> FastAPI:
    """Build the app. Tests pass lightweight fakes; production uses the Gemini API."""
    app = FastAPI(title="Hybrid-Search RAG with Citation Verification", version=get_settings().app_version)
    app.state.ready = False
    init_lock = threading.Lock()

    def initialize() -> None:
        settings = get_settings()
        db = Database(settings.database_location)
        db.initialize()
        logger.info("Database: %s", settings.database_label)

        # Fail closed: if login is enabled but misconfigured, build_auth raises and every
        # request gets a 500 rather than an unprotected app.
        auth = build_auth(settings, db)
        if not auth.enabled:
            logger.warning("Login is DISABLED (AUTH_ENABLED=false): anyone who can reach this server has "
                           "full access. Enable it before exposing the app.")
        elif settings.public_access:
            logger.info("Public access is ON: visitors can read, search and ask without signing in "
                        "(%d questions per visitor and %d in total per day).",
                        settings.public_questions_per_visitor, settings.public_questions_per_day)

        active_embedder = embedder
        if active_embedder is None and settings.llm_configured:
            active_embedder = GeminiEmbedder(
                settings.gemini_api_key.get_secret_value(), settings.embedding_model_name,
                settings.embedding_dimensions, settings.embedding_batch_size, settings.llm_timeout_seconds,
                texts_per_minute=settings.embedding_requests_per_minute,
            )
        if active_embedder is None:
            logger.warning("No GEMINI_API_KEY: uploads and dense search are unavailable (BM25 still works).")

        try:
            llm = llm_client or create_llm_client(settings)
        except ValueError as exc:
            logger.error("LLM is unavailable: %s", exc)
            llm = None
        if llm is None:
            logger.warning("No LLM configured (GEMINI_API_KEY); question answering will be unavailable.")

        dimension = getattr(active_embedder, "dimension", settings.embedding_dimensions)
        app.state.db = db
        app.state.auth = auth
        app.state.tokenizer = tokenizer or RegexTokenizer()
        app.state.retrieval = RetrievalServices(active_embedder, IndexCache(dimension, settings.bm25_k1, settings.bm25_b))
        app.state.llm = llm
        app.state.ready = True

    def ensure_initialized() -> None:
        if app.state.ready:
            return
        with init_lock:
            if not app.state.ready:
                initialize()

    app.state.ensure_initialized = ensure_initialized  # used by the CLI tools

    # Every /api route needs a logged-in user (no-op while login is disabled); routes that
    # change data additionally require an admin (declared on the routes themselves).
    logged_in = [Depends(get_principal)]
    app.include_router(auth_routes.router)
    app.include_router(documents.router)  # per-route: reads / admin changes / PDF file tokens
    app.include_router(search.router, dependencies=logged_in)
    app.include_router(chat.router, dependencies=logged_in)
    app.include_router(evaluation.router, dependencies=logged_in)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        """Give every request an ID (logged on every line, returned in X-Request-ID), log one
        access line with latency, and turn unhandled exceptions into a clean JSON 500."""
        request_id = new_request_id(request.headers.get("X-Request-ID"))
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        try:
            if request.url.path.startswith("/api") or request.url.path == "/health":
                ensure_initialized()
            response = await call_next(request)
        except AuthConfigurationError as exc:
            logger.error("Refusing requests: %s", exc)
            response = JSONResponse(status_code=500, content={"detail": {
                "code": "auth_misconfigured", "message": "Login is enabled but not configured on the server.",
                "request_id": request_id}})
        except Exception:
            # Full details go to the log only; the client gets a stable code and the ID.
            logger.exception("Unhandled error in %s %s", request.method, request.url.path)
            response = JSONResponse(status_code=500, content={"detail": {
                "code": "internal_error", "message": "An unexpected error occurred.", "request_id": request_id}})
        duration_ms = (time.perf_counter() - started) * 1000
        log = access_logger.debug if request.url.path in ("/health", "/ping") else access_logger.info
        principal = getattr(request.state, "principal", None)
        user = f" user={principal.username}" if principal else ""
        log("%s %s -> %d (%.0f ms)%s", request.method, request.url.path, response.status_code, duration_ms, user)
        request_id_var.reset(token)
        response.headers["X-Request-ID"] = request_id
        return response

    # Added last so it wraps everything: preflight requests are answered before login or
    # initialization, and error responses still carry the CORS headers the browser needs.
    # Logins use a bearer token, not cookies, so credentials are not allowed.
    cors_origins = get_settings().cors_origins
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_methods=["GET", "POST", "PUT", "DELETE"],
            allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
            expose_headers=["X-Request-ID"],
            max_age=600,
        )

    def health(request: Request) -> HealthResponse:
        """Liveness check that also reports the active configuration (never secrets)."""
        settings = get_settings()
        state = request.app.state
        indexed = [d for d in DocumentRepository(state.db).list_all() if d.status == DocumentStatus.INDEXED]
        embeddings = state.retrieval.embedder is not None
        return HealthResponse(
            status="ok" if embeddings else "degraded",
            app_version=settings.app_version,
            database="sqlite" if settings.database_location.startswith("sqlite") else "postgres",
            embedding_model=settings.embedding_model_name,
            embeddings_configured=embeddings,
            retrieval_mode=settings.retrieval_mode,
            auth_enabled=state.auth.enabled,
            public_access=state.auth.enabled and settings.public_access,
            indexed_documents=len(indexed),
            indexed_chunks=sum(d.chunk_count for d in indexed),
            llm_provider=settings.llm_provider,
            llm_model=settings.llm_model,
            llm_configured=state.llm is not None,
            max_upload_mb=settings.effective_max_upload_mb,
        )

    app.add_api_route("/health", health, methods=["GET"], response_model=HealthResponse)
    app.add_api_route("/api/health", health, methods=["GET"], response_model=HealthResponse)

    def ping() -> dict:
        """Keep-alive for uptime monitors: answers without touching the database, so pinging
        it keeps the web server awake without also keeping the (metered) database awake."""
        return {"status": "ok"}

    app.add_api_route("/ping", ping, methods=["GET", "HEAD"], include_in_schema=False)

    if os.environ.get("VERCEL"):
        # Vercel's CDN serves public/ (e.g. /index.html); this only catches "/" if it
        # reaches the function.
        app.add_api_route("/", lambda: RedirectResponse("/index.html"), methods=["GET"], include_in_schema=False)
    elif public_dir is not None and public_dir.is_dir():
        # Locally, this app serves the web UI too.
        app.mount("/", StaticFiles(directory=public_dir, html=True), name="ui")
    return app


app = create_app()
