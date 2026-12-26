"""In-memory search indexes, rebuilt from the database whenever the documents change.

The database holds every chunk's text and embedding. A serverless instance keeps a
snapshot (a NumPy matrix for exact vector search and a BM25 index) and checks a cheap
"index version" (count, max id, last update of searchable chunks) on each request; it
reloads only when that changes. Exact search over a few thousand chunks is milliseconds,
so no separate vector database is needed at this scale.
"""

import logging
import threading
from dataclasses import dataclass

import numpy as np

from backend.retrieval.bm25_search import BM25Index
from backend.storage.repositories import DocumentRepository

logger = logging.getLogger(__name__)


class VectorIndex:
    """Exact inner-product search (cosine on normalized vectors) over a fixed snapshot."""

    def __init__(self, ids: list[int], matrix: np.ndarray) -> None:
        self.ids = np.asarray(ids, dtype=np.int64)
        self.matrix = matrix

    @property
    def count(self) -> int:
        return len(self.ids)

    def search(self, query_vector: np.ndarray, top_k: int, allowed_ids: set[int] | None = None) -> list[tuple[int, float]]:
        """Up to top_k (vector_id, score) pairs, best first; allowed_ids restricts the search."""
        if self.count == 0 or (allowed_ids is not None and not allowed_ids):
            return []
        scores = self.matrix @ np.asarray(query_vector, dtype=np.float32)
        candidates = np.arange(self.count)
        if allowed_ids is not None:
            candidates = candidates[np.isin(self.ids, list(allowed_ids))]
        # Highest score first; ties broken by vector_id so results are deterministic.
        order = candidates[np.lexsort((self.ids[candidates], -scores[candidates]))][:top_k]
        return [(int(self.ids[i]), float(scores[i])) for i in order]


@dataclass(frozen=True)
class IndexSnapshot:
    version: tuple
    vectors: VectorIndex
    bm25: BM25Index


class IndexCache:
    def __init__(self, dimension: int, bm25_k1: float = 1.5, bm25_b: float = 0.75) -> None:
        self.dimension = dimension
        self.bm25_k1, self.bm25_b = bm25_k1, bm25_b
        self._snapshot: IndexSnapshot | None = None
        self._lock = threading.Lock()

    def snapshot(self, repository: DocumentRepository) -> IndexSnapshot:
        version = repository.index_version()
        current = self._snapshot
        if current is not None and current.version == version:
            return current
        with self._lock:
            if self._snapshot is not None and self._snapshot.version == version:
                return self._snapshot
            self._snapshot = self._build(repository, version)
            return self._snapshot

    def _build(self, repository: DocumentRepository, version: tuple) -> IndexSnapshot:
        rows = repository.indexed_chunk_data()
        ids, texts, vectors = [], [], []
        for vector_id, text, embedding in rows:
            ids.append(vector_id)
            texts.append(text)
            vector = np.frombuffer(embedding, dtype=np.float32) if embedding else np.zeros(self.dimension, np.float32)
            if vector.shape != (self.dimension,):
                # Embedded with another dimension or model: excluded from dense search until re-processed.
                logger.warning("Chunk %s has an embedding of shape %s; expected (%d,)", vector_id, vector.shape, self.dimension)
                vector = np.zeros(self.dimension, np.float32)
            vectors.append(vector)
        matrix = np.vstack(vectors) if vectors else np.empty((0, self.dimension), np.float32)
        bm25 = BM25Index(self.bm25_k1, self.bm25_b)
        bm25.add(list(zip(ids, texts)))
        logger.info("Search indexes loaded: %d chunks", len(ids))
        return IndexSnapshot(version, VectorIndex(ids, matrix), bm25)
