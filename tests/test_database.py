import pytest
from sqlalchemy import func, select

from backend.storage.database import (
    Database,
    InvalidDatabaseUrlError,
    chunks,
    document_files,
    normalize_database_url,
)
from backend.storage.repositories import DocumentRepository


def test_postgres_urls_use_the_psycopg_driver():
    # Neon / Vercel hand out postgres:// or postgresql:// URLs.
    assert normalize_database_url("postgres://u:p@host/db?sslmode=require") == "postgresql+psycopg://u:p@host/db?sslmode=require"
    assert normalize_database_url("postgresql://u:p@host/db") == "postgresql+psycopg://u:p@host/db"
    assert normalize_database_url("postgresql+psycopg://u:p@host/db") == "postgresql+psycopg://u:p@host/db"
    assert normalize_database_url("sqlite:///x.db") == "sqlite:///x.db"


def test_initialize_creates_the_parent_directory_and_is_idempotent(tmp_path):
    db = Database(f"sqlite:///{(tmp_path / 'nested' / 'app.db').as_posix()}")
    db.initialize()
    db.initialize()
    assert (tmp_path / "nested" / "app.db").is_file()


def test_deleting_a_document_removes_its_file_and_chunks(tmp_path):
    from backend.schemas import Chunk

    db = Database(f"sqlite:///{(tmp_path / 'app.db').as_posix()}")
    db.initialize()
    repository = DocumentRepository(db)
    repository.create("doc_1", "a.pdf", "abc", 4, b"%PDF")
    chunk = Chunk(chunk_id="doc_1_p0001_c0000", document_id="doc_1", filename="a.pdf", page_number=1,
                  chunk_index=0, start_char=0, end_char=4, token_count=1, text="text")
    repository.save_chunks("doc_1", [chunk], 1, [], {})
    assert repository.get_file("doc_1") == b"%PDF"

    assert repository.delete("doc_1") is True

    with db.connect() as conn:
        assert conn.execute(select(func.count()).select_from(chunks)).scalar() == 0
        assert conn.execute(select(func.count()).select_from(document_files)).scalar() == 0
    assert repository.get_file("doc_1") is None


@pytest.mark.parametrize(
    "url",
    [
        "postgresql://...paste from Vercel Storage...",
        "postgresql://user:pw@/neondb",
        "postgres://user:pw@ep-x..aws.neon.tech/neondb",
        "postgresql://user:pw@" + "a" * 64 + ".neon.tech/neondb",
    ],
)
def test_malformed_postgres_urls_get_a_clear_error_without_the_password(url):
    with pytest.raises(InvalidDatabaseUrlError) as excinfo:
        normalize_database_url(url)
    assert "pw" not in str(excinfo.value)
    assert "host name" in str(excinfo.value)


def test_quotes_and_whitespace_around_a_pasted_url_are_removed():
    url = '  "postgresql://user:pw@ep-cool-1234.us-east-2.aws.neon.tech/neondb?sslmode=require"  '
    assert normalize_database_url(url) == (
        "postgresql+psycopg://user:pw@ep-cool-1234.us-east-2.aws.neon.tech/neondb?sslmode=require"
    )
