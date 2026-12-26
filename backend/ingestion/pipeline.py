"""Ingestion orchestration: validate -> store -> extract -> chunk -> embed -> index.

Every failure after the document record exists is recorded on that record (status FAILED
with a reason code), so problems are visible in the document list rather than silent.

Everything lives in the database (the PDF bytes, chunks and their embeddings), so any
serverless instance can serve any document. The search indexes are in-memory caches
rebuilt from the database when its contents change (see retrieval/index_cache.py).
"""

import hashlib
import logging
import uuid
from pathlib import Path

from backend.config import Settings
from backend.ingestion.chunker import Tokenizer, chunk_pages
from backend.ingestion.pdf_loader import PDFExtractionError, extract_pdf
from backend.retrieval.embeddings import Embedder
from backend.schemas import DocumentRecord, index_text
from backend.storage.repositories import DocumentRepository, DuplicateHashError

logger = logging.getLogger(__name__)

MAX_FILENAME_LENGTH = 255


class IngestionError(Exception):
    """An ingestion failure that should be reported to the user. Carries an HTTP status."""

    status_code = 400

    def __init__(self, code: str, message: str, document_id: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.document_id = document_id


class InvalidUploadError(IngestionError):
    status_code = 400


class UploadTooLargeError(IngestionError):
    status_code = 413


class DuplicateDocumentError(IngestionError):
    status_code = 409


class ExtractionFailedError(IngestionError):
    status_code = 422


class EmbeddingFailedError(IngestionError):
    status_code = 500


class DocumentTooLongError(IngestionError):
    status_code = 413


class DocumentNotFoundError(IngestionError):
    status_code = 404


class StoredFileMissingError(IngestionError):
    status_code = 409


def new_document_id() -> str:
    return f"doc_{uuid.uuid4().hex[:12]}"


class IngestionPipeline:
    def __init__(
        self, settings: Settings, repository: DocumentRepository, tokenizer: Tokenizer, embedder: Embedder | None
    ) -> None:
        self.settings = settings
        self.repository = repository
        self.tokenizer = tokenizer
        self.embedder = embedder

    def ingest(self, filename: str, content: bytes) -> DocumentRecord:
        filename = self._validate(filename, content)
        if self.embedder is None:
            raise EmbeddingFailedError(
                "embeddings_unavailable", "Uploads need GEMINI_API_KEY, which is used to compute embeddings."
            )
        sha256 = hashlib.sha256(content).hexdigest()

        existing = self.repository.get_by_sha256(sha256)
        if existing:
            raise self._duplicate_error(existing.document_id, existing.filename)

        document_id = new_document_id()
        try:
            self.repository.create(document_id, filename, sha256, len(content), content)
        except DuplicateHashError:
            # Another upload of the same file won the race between the check and the insert.
            existing = self.repository.get_by_sha256(sha256)
            raise self._duplicate_error(existing.document_id if existing else None, filename)

        try:
            extraction = extract_pdf(content, self.settings.min_page_chars)

            if all(page.is_empty for page in extraction.pages):
                message = (
                    f"No extractable text found on any of the {extraction.page_count} page(s). "
                    "The PDF may be scanned images, which need OCR (not supported yet)."
                )
                self.repository.mark_failed(
                    document_id, "no_extractable_text", message,
                    extraction.page_count, extraction.empty_page_numbers,
                )
                raise ExtractionFailedError("no_extractable_text", message, document_id)

            chunks = chunk_pages(
                extraction.pages, document_id, filename, self.tokenizer,
                self.settings.chunk_size_tokens, self.settings.chunk_overlap_tokens,
            )
            self._check_chunk_limit(document_id, len(chunks), extraction.page_count)
            self.repository.save_chunks(
                document_id, chunks, extraction.page_count,
                extraction.empty_page_numbers, extraction.metadata,
            )
            self._index_document(document_id)
        except PDFExtractionError as exc:
            self.repository.mark_failed(document_id, exc.code, exc.message)
            raise ExtractionFailedError(exc.code, exc.message, document_id) from exc
        except IngestionError:
            raise
        except Exception:
            logger.exception("Unexpected ingestion failure for %s", document_id)
            self.repository.mark_failed(
                document_id, "internal_error", "Unexpected error while processing the document."
            )
            raise

        logger.info("Ingested %s (%s): %d chunks", document_id, filename, len(chunks))
        return self.repository.get(document_id)

    def reprocess(self, document_id: str) -> DocumentRecord:
        """Re-extract, re-chunk and re-embed a stored document in place, keeping its
        document_id (so citations, PDF links and evaluation records stay valid), e.g. after
        the chunking logic changed.

        Everything is computed before anything is replaced: if extraction or embedding
        fails, the old chunks stay searchable.
        """
        document = self.repository.get(document_id)
        if document is None:
            raise DocumentNotFoundError("document_not_found", f"No document with id '{document_id}'.")
        if self.embedder is None:
            raise EmbeddingFailedError("embeddings_unavailable", "Reprocessing needs GEMINI_API_KEY.", document_id)
        content = self.repository.get_file(document_id)
        if content is None:
            raise StoredFileMissingError(
                "file_missing", "The stored PDF is missing; delete the document and upload it again.", document_id
            )
        try:
            extraction = extract_pdf(content, self.settings.min_page_chars)
        except PDFExtractionError as exc:
            raise ExtractionFailedError(exc.code, exc.message, document_id) from exc
        if all(page.is_empty for page in extraction.pages):
            raise ExtractionFailedError("no_extractable_text", "No extractable text found in the stored PDF.", document_id)
        chunks = chunk_pages(
            extraction.pages, document_id, document.filename, self.tokenizer,
            self.settings.chunk_size_tokens, self.settings.chunk_overlap_tokens,
        )
        self._check_chunk_limit(document_id, len(chunks), None)
        vectors = self._embed([index_text(chunk.context, chunk.text) for chunk in chunks], document_id, mark_failed=False)

        self.repository.save_chunks(
            document_id, chunks, extraction.page_count, extraction.empty_page_numbers,
            extraction.metadata, replace=True,
        )
        pairs = self.repository.chunk_texts_for_document(document_id)
        self.repository.save_embeddings_and_mark_indexed(
            document_id, {vector_id: vector for (vector_id, _), vector in zip(pairs, vectors)}
        )
        logger.info("Reprocessed %s (%s): %d chunks", document_id, document.filename, len(chunks))
        return self.repository.get(document_id)

    def _check_chunk_limit(self, document_id: str, chunk_count: int, page_count: int | None) -> None:
        """Refuse documents that cannot be embedded within one serverless call (free-tier
        embedding quota), instead of letting the call time out half-way."""
        limit = self.settings.effective_max_document_chunks
        if limit is None or chunk_count <= limit:
            return
        message = (f"This document has {chunk_count} chunks; the hosted version embeds at most {limit} per "
                   "document (free-tier embedding quota and time limit). Upload a shorter PDF, e.g. split it.")
        if page_count is not None:
            self.repository.mark_failed(document_id, "document_too_long", message, page_count)
        raise DocumentTooLongError("document_too_long", message, document_id)

    def _index_document(self, document_id: str) -> None:
        pairs = self.repository.chunk_texts_for_document(document_id)
        vectors = self._embed([text for _, text in pairs], document_id, mark_failed=True)
        self.repository.save_embeddings_and_mark_indexed(
            document_id, {vector_id: vector for (vector_id, _), vector in zip(pairs, vectors)}
        )

    def _embed(self, texts: list[str], document_id: str, mark_failed: bool):
        try:
            return self.embedder.encode(texts)
        except Exception as exc:
            logger.exception("Embedding failed for %s", document_id)
            message = "The embedding service failed to process this document (it may be rate-limited; try again later)."
            if mark_failed:
                self.repository.mark_failed(document_id, "embedding_failed", message)
            raise EmbeddingFailedError("embedding_failed", message, document_id) from exc

    def delete(self, document_id: str) -> bool:
        """Remove a document with its file and chunks (cascade). False if it did not exist."""
        return self.repository.delete(document_id)

    def _validate(self, filename: str, content: bytes) -> str:
        """Check name, size and PDF signature; return the filename stripped of any path."""
        name = Path(filename.replace("\\", "/")).name.strip()
        if not name or len(name) > MAX_FILENAME_LENGTH:
            raise InvalidUploadError("invalid_filename", "The file needs a valid name.")
        if not name.lower().endswith(".pdf"):
            raise InvalidUploadError("not_a_pdf", "Only PDF files are supported.")
        if len(content) > self.settings.max_upload_bytes:
            raise UploadTooLargeError(
                "file_too_large", f"The file exceeds the {self.settings.effective_max_upload_mb:g} MB limit."
            )
        if not content:
            raise InvalidUploadError("empty_file", "The uploaded file is empty.")
        if not content.startswith(b"%PDF-"):
            raise InvalidUploadError("not_a_pdf", "The file does not look like a PDF.")
        return name

    @staticmethod
    def _duplicate_error(document_id: str | None, filename: str) -> DuplicateDocumentError:
        return DuplicateDocumentError(
            "duplicate_document",
            f"This file has already been uploaded as '{filename}'. Delete it first to re-ingest.",
            document_id,
        )
