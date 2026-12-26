"""Text embedding behind a small interface, so the provider can be swapped or faked in tests.

Production uses the Gemini embedding API: no local model, so the app fits a serverless
function (no PyTorch). Documents and queries are embedded with different task types,
which the model uses to optimise retrieval.

Free-tier quota: every text counts as one request (batching saves round trips, not quota),
at most 100 per minute. Requests are therefore paced to `texts_per_minute`, and a 429 is
retried after the delay Google suggests, within a bounded total wait.
"""

import logging
import re
import threading
import time
from functools import lru_cache
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    model_name: str
    dimension: int

    def encode(self, texts: list[str]) -> np.ndarray:
        """Embed passages: a (len(texts), dimension) float32 array of L2-normalized vectors."""
        ...

    def encode_query(self, text: str) -> np.ndarray:
        """Embed one search query: a (dimension,) float32 L2-normalized vector."""
        ...


_RETRY_DELAY = re.compile(r"retry(?:Delay'?\"?:\s*'?\"?| in )(\d+(?:\.\d+)?)s", re.IGNORECASE)


def suggested_retry_delay(exc) -> float | None:
    """The wait Google suggests in a 429 response ("retryDelay": "37s"), plus a margin."""
    match = _RETRY_DELAY.search(f"{getattr(exc, 'details', '')} {getattr(exc, 'message', '')}")
    return float(match.group(1)) + 1.0 if match else None


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(norms == 0, 1.0, norms)


class GeminiEmbedder:
    """Gemini embeddings (gemini-embedding-001 by default).

    Reduced dimensions (e.g. 768) are not normalized by the API, so vectors are normalized
    here; the inner product of two vectors is then their cosine similarity.
    """

    def __init__(self, api_key: str, model_name: str, dimension: int, batch_size: int = 50,
                 timeout_seconds: float = 60.0, texts_per_minute: int = 90, max_rate_limit_wait: float = 120.0,
                 sleep=time.sleep, clock=time.monotonic) -> None:
        from google import genai
        from google.genai import types

        from backend.generation.llm_client import SlidingWindowRateLimiter

        self._types = types
        # 429 is not retried by the SDK (its quick backoff would only burn more quota): see _call.
        self.client = genai.Client(api_key=api_key, http_options=types.HttpOptions(
            timeout=int(timeout_seconds * 1000),
            retry_options=types.HttpRetryOptions(attempts=3, http_status_codes=[408, 500, 502, 503, 504]),
        ))
        self.model_name = model_name
        self.dimension = dimension
        self.batch_size = max(1, min(batch_size, texts_per_minute))
        self.limiter = SlidingWindowRateLimiter(texts_per_minute, clock=clock, sleep=sleep)
        self.max_rate_limit_wait = max_rate_limit_wait
        self.sleep = sleep
        self._lock = threading.Lock()
        # Repeated questions (and evaluation runs) do not spend quota twice.
        self.encode_query = lru_cache(maxsize=256)(self._encode_query)

    def _call(self, batch: list[str], task_type: str):
        from google.genai import errors

        from backend.generation.llm_client import _map_api_error

        with self._lock:  # one slot per text, shared by all requests of this instance
            for _ in batch:
                self.limiter.acquire()
        waited = 0.0
        while True:
            try:
                return self.client.models.embed_content(
                    model=self.model_name, contents=batch,
                    config=self._types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.dimension),
                )
            except errors.APIError as exc:
                error = _map_api_error(exc, self.model_name)
                remaining = self.max_rate_limit_wait - waited
                if error.code != "llm_rate_limited" or remaining <= 0:
                    raise error from exc
                # Another instance or a burst used the quota: wait as long as Google suggests.
                delay = min(suggested_retry_delay(exc) or 60.0, remaining)
                logger.warning("Embedding quota reached; retrying in %.0f s", delay)
                self.sleep(delay)
                waited += delay

    def _embed(self, texts: list[str], task_type: str) -> np.ndarray:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            response = self._call(batch, task_type)
            if len(response.embeddings or []) != len(batch):
                raise ValueError(f"expected {len(batch)} embeddings, got {len(response.embeddings or [])}")
            vectors.extend(e.values for e in response.embeddings)
        return _normalize(np.asarray(vectors, dtype=np.float32).reshape(len(texts), self.dimension))

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def _encode_query(self, text: str) -> np.ndarray:
        return self._embed([text], "RETRIEVAL_QUERY")[0]
