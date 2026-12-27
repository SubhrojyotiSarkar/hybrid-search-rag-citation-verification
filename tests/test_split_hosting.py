"""UI and API on different sites (Cloudflare Pages + Render): CORS, limits, frontend config."""

import os
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import get_settings

UI = "https://hybrid-rag.pages.dev"
SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "write_frontend_config.py"


def cors_client(app_factory, monkeypatch, origins=UI):
    monkeypatch.setenv("CORS_ALLOW_ORIGINS", origins)
    get_settings.cache_clear()
    return TestClient(app_factory())


def test_the_configured_ui_site_may_call_the_api(app_factory, monkeypatch):
    with cors_client(app_factory, monkeypatch, origins=f"{UI}/, http://localhost:8000") as client:
        response = client.get("/api/health", headers={"Origin": UI})
        assert response.headers["access-control-allow-origin"] == UI
        assert "access-control-allow-credentials" not in response.headers

        preflight = client.options("/api/chat/ask", headers={
            "Origin": UI, "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "authorization,content-type"})
        assert preflight.status_code == 200
        assert preflight.headers["access-control-allow-origin"] == UI


def test_other_sites_get_no_cors_permission(app_factory, monkeypatch):
    with cors_client(app_factory, monkeypatch) as client:
        response = client.get("/api/health", headers={"Origin": "https://evil.example"})
        assert "access-control-allow-origin" not in response.headers
        preflight = client.options("/api/chat/ask", headers={
            "Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
        assert preflight.status_code == 400


def test_without_configured_origins_cross_site_calls_are_not_allowed(client):
    response = client.get("/api/health", headers={"Origin": UI})
    assert "access-control-allow-origin" not in response.headers


def test_error_responses_still_carry_cors_headers(app_factory, monkeypatch):
    # Otherwise the browser hides the error message from the UI.
    with cors_client(app_factory, monkeypatch) as client:
        response = client.get("/api/documents/doc_missing", headers={"Origin": UI})
        assert response.status_code == 404
        assert response.headers["access-control-allow-origin"] == UI


def test_health_reports_the_upload_limit_for_the_ui(app_factory, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "10")
    get_settings.cache_clear()
    with TestClient(app_factory()) as client:
        assert client.get("/health").json()["max_upload_mb"] == 10
    monkeypatch.setenv("VERCEL", "1")
    get_settings.cache_clear()
    with TestClient(app_factory()) as client:
        assert client.get("/health").json()["max_upload_mb"] == 4


def test_chunk_limit_is_off_by_default_except_on_vercel(monkeypatch):
    for name in ("VERCEL", "MAX_DOCUMENT_CHUNKS"):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    assert get_settings().effective_max_document_chunks is None
    monkeypatch.setenv("MAX_DOCUMENT_CHUNKS", "600")
    get_settings.cache_clear()
    assert get_settings().effective_max_document_chunks == 600
    monkeypatch.delenv("MAX_DOCUMENT_CHUNKS")
    monkeypatch.setenv("VERCEL", "1")
    get_settings.cache_clear()
    assert get_settings().effective_max_document_chunks == 250
    get_settings.cache_clear()


def run_config_script(tmp_path, value):
    # Run a copy so the real public/config.js is never touched.
    (tmp_path / "scripts").mkdir(parents=True)
    (tmp_path / "public").mkdir()
    script = tmp_path / "scripts" / SCRIPT.name
    script.write_text(SCRIPT.read_text(encoding="utf-8"), encoding="utf-8")
    env = {"PATH": "", "SYSTEMROOT": os.environ.get("SYSTEMROOT", "")}
    if value is not None:
        env["RAG_API_BASE"] = value
    result = subprocess.run([sys.executable, "-I", str(script)], env=env, capture_output=True, text=True)
    config = tmp_path / "public" / "config.js"
    return result, config.read_text(encoding="utf-8") if config.exists() else None


def test_frontend_config_points_the_ui_at_the_api(tmp_path):
    result, config = run_config_script(tmp_path, "https://hybrid-rag-api.onrender.com/")
    assert result.returncode == 0, result.stderr
    assert 'window.RAG_API_BASE = "https://hybrid-rag-api.onrender.com";' in config


def test_frontend_config_defaults_to_the_same_site(tmp_path):
    result, config = run_config_script(tmp_path, None)
    assert result.returncode == 0
    assert 'window.RAG_API_BASE = "";' in config


def test_frontend_config_rejects_bad_addresses(tmp_path):
    for i, bad in enumerate(("http://hybrid-rag-api.onrender.com", "https://x.onrender.com/api", "onrender.com")):
        result, config = run_config_script(tmp_path / str(i), bad)
        assert result.returncode == 1 and config is None, bad
