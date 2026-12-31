"""Database connection and schema (SQLAlchemy Core).

The same SQL runs on SQLite (local development and tests) and PostgreSQL (Neon, in
production on Vercel). The database is the single source of truth: documents, their PDF
files, chunks with their embeddings, user accounts, failed-login records, evaluation runs
and human reviews. Serverless functions have no persistent disk, so nothing that must
survive a request lives anywhere else; in-memory indexes are caches rebuilt from here.
"""

import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

from sqlalchemy import (
    Column,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    event,
)
from sqlalchemy.engine import Connection, Engine

metadata = MetaData()

documents = Table(
    "documents", metadata,
    Column("document_id", String(64), primary_key=True),
    Column("filename", Text, nullable=False),
    Column("sha256", String(64), nullable=False, unique=True),
    Column("size_bytes", Integer, nullable=False),
    Column("status", String(32), nullable=False),
    Column("page_count", Integer),
    Column("empty_pages", Text, nullable=False, default="[]"),
    Column("chunk_count", Integer, nullable=False, default=0),
    Column("error_code", String(64)),
    Column("error_message", Text),
    Column("metadata", Text, nullable=False, default="{}"),
    Column("created_at", String(32), nullable=False),
    Column("updated_at", String(32), nullable=False),
)

# The original PDF, kept for "open PDF" links and re-processing.
document_files = Table(
    "document_files", metadata,
    Column("document_id", String(64), ForeignKey("documents.document_id", ondelete="CASCADE"), primary_key=True),
    Column("content", LargeBinary, nullable=False),
)

# vector_id is an auto-incrementing integer: it orders chunks and keys the in-memory
# vector and BM25 caches. embedding holds the float32 vector bytes (NULL until embedded).
chunks = Table(
    "chunks", metadata,
    Column("vector_id", Integer, primary_key=True, autoincrement=True),
    Column("chunk_id", String(128), nullable=False, unique=True),
    Column("document_id", String(64), ForeignKey("documents.document_id", ondelete="CASCADE"), nullable=False),
    Column("chunk_index", Integer, nullable=False),
    Column("page_number", Integer, nullable=False),
    Column("page_label", String(32)),
    Column("start_char", Integer, nullable=False),
    Column("end_char", Integer, nullable=False),
    Column("token_count", Integer, nullable=False),
    Column("text", Text, nullable=False),
    Column("context", Text),
    Column("embedding", LargeBinary),
    Index("idx_chunks_document_id", "document_id"),
)

users = Table(
    "users", metadata,
    Column("username", String(64), primary_key=True),
    Column("role", String(16), nullable=False),
    Column("password_hash", Text, nullable=False),
    Column("created_at", String(32), nullable=False),
)

# Failed logins, shared by every serverless instance (in-memory counters would not be).
login_failures = Table(
    "login_failures", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("username", String(64), nullable=False),
    Column("failed_at", Float, nullable=False),
    Index("idx_login_failures_username", "username"),
)

# Questions and searches by public visitors, for the daily limits. `visitor` is a keyed
# hash of the IP address: raw addresses are never stored.
public_usage = Table(
    "public_usage", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("kind", String(16), nullable=False),  # "ask" or "search"
    Column("visitor", String(64), nullable=False),
    Column("day", String(10), nullable=False),  # UTC date, YYYY-MM-DD
    Column("used_at", Float, nullable=False),
    Index("idx_public_usage_day_kind", "day", "kind"),
)

evaluation_runs = Table(
    "evaluation_runs", metadata,
    Column("run_id", String(64), primary_key=True),
    Column("kind", String(16), nullable=False),
    Column("created_at", String(32), nullable=False),
    Column("payload", Text, nullable=False),  # the full run record as JSON
)

evaluation_reviews = Table(
    "evaluation_reviews", metadata,
    Column("run_id", String(64), ForeignKey("evaluation_runs.run_id", ondelete="CASCADE"), primary_key=True),
    Column("claim_key", String(255), primary_key=True),
    Column("human_verdict", String(32), nullable=False),
    Column("notes", Text, nullable=False, default=""),
    Column("reviewed_at", String(32), nullable=False),
)


class InvalidDatabaseUrlError(ValueError):
    """The database URL is malformed. The message never contains the URL (it holds the password)."""


_HOST_LABEL = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")


def _check_postgres_host(url: str) -> None:
    try:
        host = urlsplit(url).hostname or ""
    except ValueError:
        host = ""
    if not host or not all(_HOST_LABEL.match(label) for label in host.split(".")):
        raise InvalidDatabaseUrlError(
            "DATABASE_URL is not a valid Postgres URL: its host name is missing or malformed. "
            "Copy the full URL (it looks like postgresql://user:password@ep-xxxx.region.aws.neon.tech/neondb"
            "?sslmode=require) from Vercel -> Storage -> your database -> .env.local, "
            "and paste it inside quotes."
        )


def normalize_database_url(url: str) -> str:
    """Use the psycopg 3 driver for Postgres URLs as Neon/Vercel provide them."""
    url = url.strip().strip("\"'")
    for prefix in ("postgres://", "postgresql://", "postgresql+psycopg://"):
        if url.startswith(prefix):
            _check_postgres_host(url)
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


class Database:
    def __init__(self, url: str) -> None:
        self.url = normalize_database_url(url)
        self.is_sqlite = self.url.startswith("sqlite")
        if self.is_sqlite:
            path = self.url.split("///", 1)[-1]
            if path and path != ":memory:":
                Path(path).parent.mkdir(parents=True, exist_ok=True)
            self.engine: Engine = create_engine(self.url, connect_args={"check_same_thread": False})
            # SQLite enforces foreign keys (ON DELETE CASCADE) only when asked, per connection.
            event.listen(self.engine, "connect", lambda conn, _: conn.execute("PRAGMA foreign_keys = ON"))
        else:
            # pre_ping: serverless instances can sit idle long enough for Neon to close
            # connections; check before use instead of failing the request.
            # prepare_threshold=None: Neon's default (pooled) URL goes through PgBouncer in
            # transaction mode, where server-side prepared statements are not reliable.
            self.engine = create_engine(self.url, pool_pre_ping=True, pool_size=3, max_overflow=2,
                                        connect_args={"prepare_threshold": None})

    def initialize(self) -> None:
        """Create missing tables (idempotent)."""
        metadata.create_all(self.engine)

    @contextmanager
    def connect(self) -> Iterator[Connection]:
        """One unit of work: commit on success, roll back on error."""
        with self.engine.begin() as conn:
            yield conn
