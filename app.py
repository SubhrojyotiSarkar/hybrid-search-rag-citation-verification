"""Vercel entrypoint: Vercel detects this file and serves the FastAPI `app` it defines.
Files in public/ (the web UI) are served by Vercel's CDN, not by this function."""

from backend.main import app

__all__ = ["app"]
