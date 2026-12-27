"""Write public/config.js, which tells the web UI where the backend API lives.

Used as the Cloudflare Pages build command (standard library only, no install needed):
    python3 scripts/write_frontend_config.py
It reads RAG_API_BASE, e.g. https://hybrid-rag-api.onrender.com, from the environment.
Without it the UI calls the API on its own site (local development, Vercel).
"""

import json
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit

CONFIG_FILE = Path(__file__).resolve().parent.parent / "public" / "config.js"


def main() -> int:
    base = os.environ.get("RAG_API_BASE", "").strip().rstrip("/")
    if base:
        parts = urlsplit(base)
        local = parts.hostname in ("localhost", "127.0.0.1")
        if parts.scheme not in ("https", "http") or not parts.hostname or (parts.scheme == "http" and not local):
            print(f"RAG_API_BASE must be an https:// address, got {base!r}", file=sys.stderr)
            return 1
        if parts.path or parts.query:
            print("RAG_API_BASE must be just the address (no /api or other path).", file=sys.stderr)
            return 1
    CONFIG_FILE.write_text(
        "// Written by scripts/write_frontend_config.py during the frontend build.\n"
        f"window.RAG_API_BASE = {json.dumps(base)};\n",
        encoding="utf-8",
    )
    print(f"Wrote {CONFIG_FILE.name}: API at {base or '(same site)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
