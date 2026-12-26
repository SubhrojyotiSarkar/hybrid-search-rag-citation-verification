"""The Gemini embedder (with a fake API client: no network), the regex tokenizer and the
in-memory index cache that is rebuilt when the database changes."""

from types import SimpleNamespace

import numpy as np
import pytest

from backend.generation.llm_client import LLMError
from backend.ingestion.chunker import RegexTokenizer
from backend.retrieval.embeddings import GeminiEmbedder
from backend.retrieval.index_cache import IndexCache, VectorIndex


class FakeModels:
    """Stands in for client.models: returns one vector per input, records every call."""

    def __init__(self, dimension, error=None, drop_one=False, failures=None):
        self.dimension, self.error, self.drop_one = dimension, error, drop_one
        self.failures = list(failures or [])  # errors raised by the first calls, then success
        self.calls = []

    def embed_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": list(contents), "task_type": config.task_type,
                           "dims": config.output_dimensionality})
        if self.error is not None:
            raise self.error
        if self.failures:
            raise self.failures.pop(0)
        vectors = [SimpleNamespace(values=[float(len(text))] + [1.0] * (self.dimension - 1)) for text in contents]
        return SimpleNamespace(embeddings=vectors[:-1] if self.drop_one else vectors)


def embedder(dimension=4, batch_size=2, options=None, **fake):
    instance = GeminiEmbedder("not-a-real-key", "gemini-embedding-001", dimension, batch_size, **(options or {}))
    instance.client = SimpleNamespace(models=FakeModels(dimension, **fake))
    return instance


def quota_error(retry="37s"):
    from google.genai import errors

    return errors.APIError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                                           "message": f"Quota exceeded. Please retry in {retry}.",
                                           "details": [{"retryDelay": retry}]}})


class FakeTime:
    def __init__(self):
        self.now, self.sleeps = 0.0, []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(round(seconds))
        self.now += seconds


def test_documents_are_embedded_in_batches_and_normalized():
    e = embedder()
    vectors = e.encode(["a", "bb", "ccc"])

    calls = e.client.models.calls
    assert [c["contents"] for c in calls] == [["a", "bb"], ["ccc"]]
    assert {c["task_type"] for c in calls} == {"RETRIEVAL_DOCUMENT"} and {c["dims"] for c in calls} == {4}
    assert vectors.shape == (3, 4) and vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)


def test_queries_use_the_query_task_type_and_are_cached():
    e = embedder()
    first = e.encode_query("what is RRF?")
    second = e.encode_query("what is RRF?")

    assert first.shape == (4,) and np.array_equal(first, second)
    assert [c["task_type"] for c in e.client.models.calls] == ["RETRIEVAL_QUERY"]  # one API call


def test_empty_input_makes_no_call():
    e = embedder()
    assert e.encode([]).shape == (0, 4)
    assert e.client.models.calls == []


def test_a_missing_embedding_is_an_error_not_a_misalignment():
    with pytest.raises(ValueError, match="expected 2 embeddings"):
        embedder(drop_one=True).encode(["a", "b"])


def test_api_errors_become_llm_errors():
    from google.genai import errors

    error = errors.APIError(403, {"error": {"code": 403, "message": "denied", "status": "PERMISSION_DENIED"}})
    with pytest.raises(LLMError) as raised:
        embedder(error=error).encode(["a"])
    assert raised.value.code == "llm_permission_denied"


def test_texts_are_paced_to_the_per_minute_quota():
    # Free tier: every text counts as a request. 5 texts at 2/minute need two waits.
    fake_time = FakeTime()
    e = embedder(batch_size=50, options={"texts_per_minute": 2, "sleep": fake_time.sleep, "clock": fake_time.clock})

    e.encode(["a", "b", "c", "d", "e"])

    assert [len(c["contents"]) for c in e.client.models.calls] == [2, 2, 1]  # batches capped at the quota
    assert fake_time.sleeps == [60, 60]


def test_quota_errors_wait_the_suggested_delay_then_retry():
    fake_time = FakeTime()
    e = embedder(failures=[quota_error("37s")], options={"sleep": fake_time.sleep, "clock": fake_time.clock})

    assert e.encode(["a"]).shape == (1, 4)
    assert fake_time.sleeps == [38]  # Google's suggestion plus a margin
    assert len(e.client.models.calls) == 2


def test_quota_waits_are_bounded():
    fake_time = FakeTime()
    e = embedder(error=quota_error("50s"),
                 options={"sleep": fake_time.sleep, "clock": fake_time.clock, "max_rate_limit_wait": 100})

    with pytest.raises(LLMError) as raised:
        e.encode(["a"])
    assert raised.value.code == "llm_rate_limited"
    assert sum(fake_time.sleeps) <= 100


def test_regex_tokenizer_offsets_cover_words_and_punctuation():
    text = "RMSE: 0.06248, (GOOGL)"
    spans = RegexTokenizer().token_offsets(text)
    assert [text[a:b] for a, b in spans] == ["RMSE", ":", "0", ".", "06248", ",", "(", "GOOGL", ")"]


def test_vector_index_ranks_by_similarity_and_filters():
    index = VectorIndex([10, 11, 12], np.array([[1, 0], [0.6, 0.8], [0, 1]], dtype=np.float32))
    query = np.array([1, 0], dtype=np.float32)

    assert [vector_id for vector_id, _ in index.search(query, 2)] == [10, 11]
    assert [vector_id for vector_id, _ in index.search(query, 5, allowed_ids={11, 12})] == [11, 12]


class FakeRepository:
    def __init__(self):
        self.rows = [(1, "alpha text", np.ones(2, np.float32).tobytes())]
        self.version = (1,)
        self.loads = 0

    def index_version(self):
        return self.version

    def indexed_chunk_data(self):
        self.loads += 1
        return list(self.rows)


def test_cache_rebuilds_only_when_the_database_changes(caplog):
    repository, cache = FakeRepository(), IndexCache(dimension=2)

    first = cache.snapshot(repository)
    assert cache.snapshot(repository) is first and repository.loads == 1

    repository.rows.append((2, "beta text", np.ones(3, np.float32).tobytes()))  # wrong size
    repository.version = (2,)
    second = cache.snapshot(repository)

    assert repository.loads == 2 and second.vectors.count == 2 and second.bm25.count == 2
    assert "expected (2,)" in caplog.text
