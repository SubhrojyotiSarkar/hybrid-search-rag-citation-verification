"""Maintenance commands for the document collection.

Run from the project root. They act on the database named by DATABASE_URL (the local
SQLite file by default; set DATABASE_URL to the Neon connection string to maintain the
deployed site):

    .\\.venv\\Scripts\\python.exe -m backend.maintenance status
    .\\.venv\\Scripts\\python.exe -m backend.maintenance reprocess --all
    .\\.venv\\Scripts\\python.exe -m backend.maintenance reprocess doc_3fa2f0eb7ba0

status     Documents by status, chunk counts, and chunks of indexed documents that have no
           (or a wrongly sized) embedding.
reprocess  Re-extract, re-chunk and re-embed stored PDFs in place, keeping document IDs (use
           after the chunking logic, CHUNK_SIZE_TOKENS or the embedding model changed). A
           single document can also be re-processed from the Documents tab.
"""

import argparse
import sys

import numpy as np

from backend.config import get_settings


def index_status(app) -> dict:
    from backend.storage.repositories import DocumentRepository

    settings = get_settings()
    repository = DocumentRepository(app.state.db)
    documents = repository.list_all()
    by_status: dict[str, int] = {}
    for document in documents:
        status = str(document.status.value)
        by_status[status] = by_status.get(status, 0) + 1
    data = repository.indexed_chunk_data()
    dimension = app.state.retrieval.cache.dimension  # the active embedder's vector size
    expected_bytes = dimension * np.dtype(np.float32).itemsize
    bad = sum(1 for _, _, embedding in data if embedding is None or len(embedding) != expected_bytes)
    return {
        "database": settings.database_label,
        "documents": len(documents),
        "by_status": by_status,
        "indexed_chunks": len(data),
        "chunks_without_valid_embedding": bad,
        "consistent": bad == 0,
        "embedding_model": f"{settings.embedding_model_name} ({dimension} dims)",
    }


def reprocess_documents(app, document_ids: list[str] | None) -> list[dict]:
    """Re-chunk and re-embed the given documents (all, if None). One failure does not stop the rest."""
    from backend.ingestion.pipeline import IngestionError, IngestionPipeline
    from backend.storage.repositories import DocumentRepository

    repository = DocumentRepository(app.state.db)
    pipeline = IngestionPipeline(get_settings(), repository, app.state.tokenizer, app.state.retrieval.embedder)
    targets = document_ids or [d.document_id for d in repository.list_all()]
    results = []
    for document_id in targets:
        before = repository.get(document_id)
        try:
            after = pipeline.reprocess(document_id)
            results.append({"document_id": document_id, "filename": after.filename, "ok": True,
                            "chunks_before": before.chunk_count if before else None, "chunks_after": after.chunk_count})
        except IngestionError as exc:
            results.append({"document_id": document_id, "ok": False, "error": f"{exc.code}: {exc.message}"})
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status")
    reprocess = commands.add_parser("reprocess")
    reprocess.add_argument("document_ids", nargs="*")
    reprocess.add_argument("--all", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "reprocess" and not (args.all or args.document_ids):
        parser.error("reprocess needs document IDs or --all")

    from backend.evaluation.run_retrieval_eval import open_app

    app = open_app()
    if args.command == "status":
        for key, value in index_status(app).items():
            print(f"{key:32} {value}")
        return 0

    results = reprocess_documents(app, None if args.all else args.document_ids)
    for result in results:
        if result["ok"]:
            print(f"OK   {result['document_id']} {result['filename']}: "
                  f"{result['chunks_before']} -> {result['chunks_after']} chunks")
        else:
            print(f"FAIL {result['document_id']}: {result['error']}")
    return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
