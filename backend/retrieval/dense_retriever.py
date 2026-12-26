"""Dense (semantic) retrieval: embed the query, search the vector snapshot, load chunks
from the database. The baseline that hybrid retrieval is measured against."""

from backend.retrieval.embeddings import Embedder
from backend.retrieval.index_cache import VectorIndex
from backend.schemas import RetrievedChunk
from backend.storage.repositories import DocumentRepository


class DenseRetriever:
    name = "dense"

    def __init__(self, embedder: Embedder, vectors: VectorIndex, repository: DocumentRepository) -> None:
        self.embedder = embedder
        self.vectors = vectors
        self.repository = repository

    def search(self, query: str, top_k: int, document_ids: list[str] | None = None) -> list[RetrievedChunk]:
        allowed_ids = None
        if document_ids is not None:
            allowed_ids = self.repository.indexed_vector_ids(document_ids)
            if not allowed_ids:
                return []

        hits = self.vectors.search(self.embedder.encode_query(query), top_k, allowed_ids)

        # Only chunks of INDEXED documents are returned (a snapshot can be a moment stale).
        chunks = self.repository.get_indexed_chunks([vector_id for vector_id, _ in hits])
        results: list[RetrievedChunk] = []
        for vector_id, score in hits:
            chunk = chunks.get(vector_id)
            if chunk is not None:
                results.append(RetrievedChunk(chunk=chunk, score=score, rank=len(results) + 1, retriever=self.name))
        return results
