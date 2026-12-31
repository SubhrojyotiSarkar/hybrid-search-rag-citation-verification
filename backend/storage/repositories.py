"""Read/write access to the database. All queries live here (SQLAlchemy Core, so they run
unchanged on SQLite and PostgreSQL)."""

import json
from datetime import UTC, datetime

import numpy as np
from sqlalchemy import delete, func, insert, select, update
from sqlalchemy.exc import IntegrityError

from backend.schemas import Chunk, DocumentRecord, DocumentStatus, index_text
from backend.storage.database import (
    Database,
    chunks,
    document_files,
    documents,
    evaluation_reviews,
    evaluation_runs,
    login_failures,
    public_usage,
    users,
)

CHUNK_FIELDS = [chunks.c.chunk_id, chunks.c.document_id, documents.c.filename, chunks.c.page_number,
                chunks.c.page_label, chunks.c.chunk_index, chunks.c.start_char, chunks.c.end_char,
                chunks.c.token_count, chunks.c.text, chunks.c.context]


class DuplicateHashError(Exception):
    """A document with the same file hash already exists."""


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _row_to_chunk(row) -> Chunk:
    data = dict(row._mapping)
    data.pop("vector_id", None)
    return Chunk(**data)


def _row_to_document(row) -> DocumentRecord:
    data = dict(row._mapping)
    data["empty_pages"] = json.loads(data["empty_pages"] or "[]")
    data["metadata"] = json.loads(data["metadata"] or "{}")
    return DocumentRecord(**data)


def _joined():
    return chunks.join(documents, documents.c.document_id == chunks.c.document_id)


class DocumentRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    # ---- documents ------------------------------------------------------------------------

    def create(self, document_id: str, filename: str, sha256: str, size_bytes: int, content: bytes) -> None:
        """Create the document record and store its PDF, in one transaction."""
        now = now_iso()
        try:
            with self.db.connect() as conn:
                conn.execute(insert(documents).values(
                    document_id=document_id, filename=filename, sha256=sha256, size_bytes=size_bytes,
                    status=DocumentStatus.PROCESSING.value, empty_pages="[]", chunk_count=0,
                    metadata="{}", created_at=now, updated_at=now))
                conn.execute(insert(document_files).values(document_id=document_id, content=content))
        except IntegrityError as exc:
            raise DuplicateHashError(sha256) from exc

    def get(self, document_id: str) -> DocumentRecord | None:
        with self.db.connect() as conn:
            row = conn.execute(select(documents).where(documents.c.document_id == document_id)).first()
        return _row_to_document(row) if row else None

    def get_by_sha256(self, sha256: str) -> DocumentRecord | None:
        with self.db.connect() as conn:
            row = conn.execute(select(documents).where(documents.c.sha256 == sha256)).first()
        return _row_to_document(row) if row else None

    def list_all(self) -> list[DocumentRecord]:
        with self.db.connect() as conn:
            rows = conn.execute(select(documents).order_by(documents.c.created_at.desc())).all()
        return [_row_to_document(row) for row in rows]

    def get_file(self, document_id: str) -> bytes | None:
        with self.db.connect() as conn:
            row = conn.execute(select(document_files.c.content)
                               .where(document_files.c.document_id == document_id)).first()
        return bytes(row.content) if row else None

    def save_chunks(self, document_id: str, new_chunks: list[Chunk], page_count: int,
                    empty_pages: list[int], metadata: dict[str, str], replace: bool = False) -> None:
        """Store all chunks and mark the document CHUNKED in a single transaction.

        replace=True first deletes the document's existing chunks in the same transaction
        (re-processing): readers see either all old chunks or all new ones, never a mix.
        """
        with self.db.connect() as conn:
            if replace:
                conn.execute(delete(chunks).where(chunks.c.document_id == document_id))
            if new_chunks:
                conn.execute(insert(chunks), [
                    {"chunk_id": c.chunk_id, "document_id": c.document_id, "chunk_index": c.chunk_index,
                     "page_number": c.page_number, "page_label": c.page_label, "start_char": c.start_char,
                     "end_char": c.end_char, "token_count": c.token_count, "text": c.text, "context": c.context}
                    for c in new_chunks
                ])
            conn.execute(update(documents).where(documents.c.document_id == document_id).values(
                status=DocumentStatus.CHUNKED.value, page_count=page_count, empty_pages=json.dumps(empty_pages),
                chunk_count=len(new_chunks), metadata=json.dumps(metadata), error_code=None,
                error_message=None, updated_at=now_iso()))

    def mark_failed(self, document_id: str, error_code: str, error_message: str,
                    page_count: int | None = None, empty_pages: list[int] | None = None) -> None:
        values = {"status": DocumentStatus.FAILED.value, "error_code": error_code, "error_message": error_message,
                  "empty_pages": json.dumps(empty_pages or []), "updated_at": now_iso()}
        if page_count is not None:
            values["page_count"] = page_count
        with self.db.connect() as conn:
            conn.execute(update(documents).where(documents.c.document_id == document_id).values(**values))

    def save_embeddings_and_mark_indexed(self, document_id: str, vectors: dict[int, np.ndarray]) -> None:
        """Store every chunk's embedding and mark the document INDEXED, in one transaction:
        a document is searchable only once all of its vectors exist."""
        with self.db.connect() as conn:
            for vector_id, vector in vectors.items():
                conn.execute(update(chunks).where(chunks.c.vector_id == vector_id)
                             .values(embedding=np.asarray(vector, dtype=np.float32).tobytes()))
            conn.execute(update(documents).where(documents.c.document_id == document_id)
                         .values(status=DocumentStatus.INDEXED.value, updated_at=now_iso()))

    def delete(self, document_id: str) -> bool:
        """Delete a document; its file and chunks go with it (ON DELETE CASCADE)."""
        with self.db.connect() as conn:
            result = conn.execute(delete(documents).where(documents.c.document_id == document_id))
        return result.rowcount > 0

    # ---- chunks ---------------------------------------------------------------------------

    def list_chunks(self, document_id: str) -> list[Chunk]:
        with self.db.connect() as conn:
            rows = conn.execute(select(*CHUNK_FIELDS).select_from(_joined())
                                .where(chunks.c.document_id == document_id)
                                .order_by(chunks.c.chunk_index)).all()
        return [_row_to_chunk(row) for row in rows]

    def chunk_texts_for_document(self, document_id: str) -> list[tuple[int, str]]:
        """(vector_id, index text) pairs to embed: table context (if any) + chunk text."""
        with self.db.connect() as conn:
            rows = conn.execute(select(chunks.c.vector_id, chunks.c.context, chunks.c.text)
                                .where(chunks.c.document_id == document_id)
                                .order_by(chunks.c.vector_id)).all()
        return [(row.vector_id, index_text(row.context, row.text)) for row in rows]

    def index_version(self) -> tuple:
        """Changes whenever the set of searchable chunks changes (upload, delete,
        re-process); the in-memory caches reload when it does."""
        with self.db.connect() as conn:
            row = conn.execute(
                select(func.count(chunks.c.vector_id), func.max(chunks.c.vector_id), func.max(documents.c.updated_at))
                .select_from(_joined()).where(documents.c.status == DocumentStatus.INDEXED.value)
            ).first()
        return tuple(row)

    def indexed_chunk_data(self) -> list[tuple[int, str, bytes]]:
        """(vector_id, index text, embedding bytes) for every chunk of an INDEXED document."""
        with self.db.connect() as conn:
            rows = conn.execute(
                select(chunks.c.vector_id, chunks.c.context, chunks.c.text, chunks.c.embedding)
                .select_from(_joined()).where(documents.c.status == DocumentStatus.INDEXED.value)
                .order_by(chunks.c.vector_id)
            ).all()
        return [(row.vector_id, index_text(row.context, row.text), row.embedding) for row in rows]

    def indexed_vector_ids(self, document_ids: list[str]) -> set[int]:
        """vector_ids of the given documents, restricted to INDEXED ones."""
        if not document_ids:
            return set()
        with self.db.connect() as conn:
            rows = conn.execute(select(chunks.c.vector_id).select_from(_joined()).where(
                documents.c.status == DocumentStatus.INDEXED.value,
                chunks.c.document_id.in_(document_ids))).all()
        return {row.vector_id for row in rows}

    def get_indexed_chunks(self, vector_ids: list[int]) -> dict[int, Chunk]:
        """Map vector_id -> Chunk, only for chunks belonging to INDEXED documents."""
        if not vector_ids:
            return {}
        with self.db.connect() as conn:
            rows = conn.execute(select(chunks.c.vector_id, *CHUNK_FIELDS).select_from(_joined()).where(
                documents.c.status == DocumentStatus.INDEXED.value,
                chunks.c.vector_id.in_(vector_ids))).all()
        return {row.vector_id: _row_to_chunk(row) for row in rows}


class UserRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def list_users(self) -> dict[str, str]:
        with self.db.connect() as conn:
            rows = conn.execute(select(users.c.username, users.c.role)).all()
        return {row.username: row.role for row in rows}

    def get(self, username: str):
        with self.db.connect() as conn:
            return conn.execute(select(users).where(users.c.username == username)).first()

    def upsert(self, username: str, role: str, password_hash: str) -> None:
        with self.db.connect() as conn:
            conn.execute(delete(users).where(users.c.username == username))
            conn.execute(insert(users).values(username=username, role=role, password_hash=password_hash,
                                              created_at=now_iso()))

    def remove(self, username: str) -> bool:
        with self.db.connect() as conn:
            return conn.execute(delete(users).where(users.c.username == username)).rowcount > 0


class LoginFailureRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def record(self, username: str, at: float) -> None:
        with self.db.connect() as conn:
            conn.execute(insert(login_failures).values(username=username, failed_at=at))

    def since(self, username: str, cutoff: float) -> list[float]:
        with self.db.connect() as conn:
            conn.execute(delete(login_failures).where(login_failures.c.failed_at < cutoff))  # housekeeping
            rows = conn.execute(select(login_failures.c.failed_at).where(
                login_failures.c.username == username, login_failures.c.failed_at >= cutoff)
                .order_by(login_failures.c.failed_at)).all()
        return [row.failed_at for row in rows]

    def clear(self, username: str) -> None:
        with self.db.connect() as conn:
            conn.execute(delete(login_failures).where(login_failures.c.username == username))


class PublicUsageRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def record(self, kind: str, visitor: str, day: str, at: float) -> None:
        with self.db.connect() as conn:
            conn.execute(delete(public_usage).where(public_usage.c.day < day))  # housekeeping: past days
            conn.execute(insert(public_usage).values(kind=kind, visitor=visitor, day=day, used_at=at))

    def count(self, kind: str, day: str, visitor: str | None = None) -> int:
        query = select(func.count()).select_from(public_usage).where(public_usage.c.kind == kind, public_usage.c.day == day)
        if visitor is not None:
            query = query.where(public_usage.c.visitor == visitor)
        with self.db.connect() as conn:
            return conn.execute(query).scalar_one()


class EvaluationRepository:
    def __init__(self, db: Database) -> None:
        self.db = db

    def save_run(self, run: dict) -> None:
        """Insert or replace a run. Updated in place (not deleted and re-inserted), so the
        run's human reviews, which cascade on delete, are kept."""
        values = {"kind": run.get("kind") or run["run_id"].split("_", 1)[0], "payload": json.dumps(run)}
        with self.db.connect() as conn:
            updated = conn.execute(update(evaluation_runs).where(evaluation_runs.c.run_id == run["run_id"])
                                   .values(**values)).rowcount
            if not updated:
                conn.execute(insert(evaluation_runs).values(run_id=run["run_id"], created_at=now_iso(), **values))

    def list_runs(self) -> list[dict]:
        with self.db.connect() as conn:
            rows = conn.execute(select(evaluation_runs).order_by(evaluation_runs.c.run_id.desc())).all()
        return [json.loads(row.payload) for row in rows]

    def get_run(self, run_id: str) -> dict | None:
        with self.db.connect() as conn:
            row = conn.execute(select(evaluation_runs.c.payload).where(evaluation_runs.c.run_id == run_id)).first()
        return json.loads(row.payload) if row else None

    def reviews(self, run_id: str) -> dict[str, dict]:
        with self.db.connect() as conn:
            rows = conn.execute(select(evaluation_reviews).where(evaluation_reviews.c.run_id == run_id)).all()
        return {row.claim_key: {"human_verdict": row.human_verdict, "notes": row.notes, "reviewed_at": row.reviewed_at}
                for row in rows}

    def review_counts(self) -> dict[str, int]:
        with self.db.connect() as conn:
            rows = conn.execute(select(evaluation_reviews.c.run_id, func.count())
                                .group_by(evaluation_reviews.c.run_id)).all()
        return {row[0]: row[1] for row in rows}

    def save_review(self, run_id: str, key: str, human_verdict: str | None, notes: str = "") -> None:
        with self.db.connect() as conn:
            conn.execute(delete(evaluation_reviews).where(evaluation_reviews.c.run_id == run_id,
                                                          evaluation_reviews.c.claim_key == key))
            if human_verdict is not None:
                conn.execute(insert(evaluation_reviews).values(run_id=run_id, claim_key=key, human_verdict=human_verdict,
                                                               notes=notes.strip(), reviewed_at=now_iso()))
