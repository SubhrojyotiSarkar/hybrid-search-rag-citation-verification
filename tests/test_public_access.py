"""Public demo access: visitors without an account can read, search and ask within daily
limits; admin actions still need a login; /ping never touches the database."""

import pytest
from fastapi.testclient import TestClient

from backend.config import get_settings
from tests.conftest import FakeLLM
from tests.test_auth import ADMIN_PW, enable_auth, headers
from tests.test_chat import answer_citing_first_source
from tests.test_verification_flow import ML_PDF


def make_client(app_factory, monkeypatch, **limits):
    enable_auth(monkeypatch)
    monkeypatch.setenv("PUBLIC_ACCESS", "true")
    monkeypatch.setenv("VERIFICATION_ENABLED", "false")
    for name, value in limits.items():
        monkeypatch.setenv(name.upper(), str(value))
    get_settings.cache_clear()
    return TestClient(app_factory(llm_client=FakeLLM(output=answer_citing_first_source)))


@pytest.fixture
def public_client(app_factory, monkeypatch):
    with make_client(app_factory, monkeypatch) as client:
        admin = headers(client, "admin", ADMIN_PW)
        upload = client.post("/api/documents/upload", headers=admin, files={"file": ("ml.pdf", ML_PDF, "application/pdf")})
        assert upload.status_code == 201
        client.doc_id = upload.json()["document_id"]
        yield client


def visitor(ip: str) -> dict:
    return {"X-Forwarded-For": ip}


def test_visitors_can_read_search_and_ask(public_client):
    c = public_client
    assert c.get("/api/health").json()["public_access"] is True
    me = c.get("/api/auth/me").json()
    assert me["anonymous"] is True and me["role"] == "viewer"
    assert c.get("/api/documents").status_code == 200
    assert c.get(f"/api/documents/{c.doc_id}/chunks").status_code == 200
    assert c.get(f"/api/documents/{c.doc_id}/file").status_code == 200
    assert c.get("/api/evaluation/runs").status_code == 200
    assert c.post("/api/retrieval/search", json={"query": "L2 regularization"}).status_code == 200
    answer = c.post("/api/chat/ask", json={"question": "What does L2 regularization do?"})
    assert answer.status_code == 200 and answer.json()["claims"]


def test_visitors_cannot_change_anything(public_client):
    c = public_client
    forbidden = [
        c.post("/api/documents/upload", files={"file": ("x.pdf", ML_PDF, "application/pdf")}),
        c.delete(f"/api/documents/{c.doc_id}"),
        c.post(f"/api/documents/{c.doc_id}/reprocess"),
        c.put("/api/evaluation/runs/answers_20261027T000000Z/reviews",
              json={"key": "q1/a1/claim_001", "human_verdict": "supported"}),
    ]
    assert [r.status_code for r in forbidden] == [403] * 4
    assert all(r.json()["detail"]["code"] == "admin_required" for r in forbidden)
    assert c.get(f"/api/documents/{c.doc_id}").status_code == 200


def test_invalid_token_is_still_refused(public_client):
    # An expired or forged session must not silently become a visitor session.
    response = public_client.get("/api/documents", headers={"Authorization": "Bearer not-a-token"})
    assert response.status_code == 401
    assert public_client.get(f"/api/documents/{public_client.doc_id}/file?token=bad").status_code == 401


def test_per_visitor_question_limit(app_factory, monkeypatch):
    with make_client(app_factory, monkeypatch, public_questions_per_visitor=2) as c:
        admin = headers(c, "admin", ADMIN_PW)
        c.post("/api/documents/upload", headers=admin, files={"file": ("ml.pdf", ML_PDF, "application/pdf")})
        ask = {"question": "What does L2 regularization do?"}

        usage = c.get("/api/chat/usage", headers=visitor("1.1.1.1")).json()
        assert usage["limited"] and usage["questions_remaining"] == 2 and usage["questions_limit"] == 2
        assert [c.post("/api/chat/ask", json=ask, headers=visitor("1.1.1.1")).status_code for _ in range(3)] == [200, 200, 429]
        refused = c.post("/api/chat/ask", json=ask, headers=visitor("1.1.1.1"))
        assert refused.json()["detail"]["code"] == "public_limit_visitor"
        assert c.get("/api/chat/usage", headers=visitor("1.1.1.1")).json()["questions_remaining"] == 0

        # Another visitor has their own allowance; signed-in users are not limited.
        assert c.post("/api/chat/ask", json=ask, headers=visitor("2.2.2.2")).status_code == 200
        assert c.post("/api/chat/ask", json=ask, headers={**admin, **visitor("1.1.1.1")}).status_code == 200
        assert c.get("/api/chat/usage", headers=admin).json() == {
            "limited": False, "questions_remaining": None, "questions_limit": None,
            "searches_remaining": None, "searches_limit": None}


def test_site_wide_limit_applies_to_all_visitors(app_factory, monkeypatch):
    with make_client(app_factory, monkeypatch, public_searches_per_day=2) as c:
        admin = headers(c, "admin", ADMIN_PW)
        c.post("/api/documents/upload", headers=admin, files={"file": ("ml.pdf", ML_PDF, "application/pdf")})
        codes = [c.post("/api/retrieval/search", json={"query": "L2"}, headers=visitor(f"9.9.9.{i}")).status_code
                 for i in range(3)]
        assert codes == [200, 200, 429]
        last = c.post("/api/retrieval/search", json={"query": "L2"}, headers=visitor("8.8.8.8"))
        assert last.json()["detail"]["code"] == "public_limit_site"
        assert c.post("/api/retrieval/search", json={"query": "L2"}, headers=admin).status_code == 200


def test_visitor_ips_are_not_stored(app_factory, monkeypatch):
    with make_client(app_factory, monkeypatch) as c:
        c.post("/api/retrieval/search", json={"query": "L2"}, headers=visitor("203.0.113.7"))
        from backend.storage.database import public_usage
        with c.app.state.db.connect() as conn:
            rows = conn.execute(public_usage.select()).all()
        assert len(rows) == 1 and "203.0.113.7" not in rows[0].visitor and len(rows[0].visitor) == 32


def test_without_public_access_login_is_required(app_factory, monkeypatch):
    enable_auth(monkeypatch)
    with TestClient(app_factory()) as c:
        assert c.get("/api/health").json()["public_access"] is False
        assert c.get("/api/documents").status_code == 401
        assert c.post("/api/chat/ask", json={"question": "x"}).status_code == 401


def test_ping_does_not_touch_the_database(app_factory, monkeypatch):
    enable_auth(monkeypatch)
    with TestClient(app_factory()) as c:
        response = c.get("/ping")
        assert response.status_code == 200 and response.json() == {"status": "ok"}
        assert c.head("/ping").status_code == 200
        assert c.app.state.ready is False  # services (and the database) were never initialized
