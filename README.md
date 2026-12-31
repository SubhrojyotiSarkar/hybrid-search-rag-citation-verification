# Hybrid-Search RAG with Citation Verification

A document question-answering system that answers only from uploaded PDFs, cites the exact
page and passage behind every claim, and **independently checks each citation** before
showing it. Claims whose cited passage does not support them are removed or flagged, and
the system abstains when the documents do not contain the answer.

The goal is not "a chatbot over PDFs" but a measurable answer to: *does each claim have
identifiable supporting evidence?* Retrieval quality and citation reliability are both
evaluated against human-reviewed data.

It runs entirely on free tiers: **Cloudflare Pages** (web UI), **Render** (FastAPI
backend), **Neon Postgres** (storage) and the **Gemini API** (embeddings, answers,
verification). It can also run on Vercel alone (see [Alternative: Vercel](#alternative-vercel)).

## What it does

| Stage | Implementation |
|---|---|
| Ingestion | PyMuPDF page-by-page extraction, printed page labels (e.g. "p. 186" in a journal article), token-bounded overlapping chunks that never cross pages, table caption/header context carried into continuation chunks |
| Dense retrieval | Gemini `gemini-embedding-001` (768 dimensions, separate document/query task types), exact cosine search in NumPy over embeddings stored in the database |
| Keyword retrieval | BM25 (rank-bm25 with Lucene IDF), technical-term-aware tokenizer |
| Fusion | Reciprocal Rank Fusion of dense + BM25; falls back to BM25 alone if the embedding API fails |
| Generation | Google Gemini (`gemini-3.8-flash`, free tier) with schema-constrained output: atomic claims, each with source labels |
| Verification | A separate LLM call per answer judges every claim against only its own cited passages (supported / contradicted / insufficient evidence); its evidence quote must be found in the passage by code |
| Recovery | One bounded retry with more evidence and the rejected claims as feedback; unsupported claims removed (listed separately) or the system abstains |
| Evaluation | Retrieval metrics (hit@k, recall@k, MRR), answer/citation metrics, human review in the web UI |
| Access | Login with admin / read-only viewer roles, signed expiring tokens, brute-force lockout |

Distinct answer states are never collapsed into one green check:
`verified_within_provided_evidence`, `contains_unresolved_claims`, `verification_failed`
(technical failure, never shown as verified), `insufficient_evidence`, `unverified`.

## Architecture

```
Browser ── static UI (public/, Cloudflare Pages)
   │
   └── /api/* (CORS) ──► FastAPI on Render (uvicorn)
                     │
PDF ──► extract ──► chunk (+ table context) ──► Gemini embeddings ──► Postgres (Neon):
                                                                     PDFs, chunks, vectors,
                                                                     users, evaluation runs
question ──► dense (NumPy over cached vectors) ─┐
             BM25 (in-memory, rebuilt on change)┴► RRF ──► top-k passages
                                                              │
              Gemini: claims + citations ◄────────────────────┘
                         │
              Gemini verifier (claim + its cited passages only) ──► code quote check
                         │
              retry once with feedback, or remove / abstain ──► answer + citations + statuses
```

Hosting instances are created, put to sleep and discarded at will, so **all state lives
in the database**; each instance keeps only a cache of the search indexes and reloads it when the
database changes. Details and design decisions: [docs/architecture.md](docs/architecture.md).

## Results

Version 1 of this project (local MiniLM embeddings + FAISS + a cross-encoder reranker) was
evaluated on a small dataset; those numbers **do not apply to this version**, which uses
Gemini embeddings and no reranker. The evaluation has to be re-run on this version (see
[Evaluation](#evaluation)); results appear in the Evaluation tab and in
`evaluation/results/`. The case study that motivated hybrid retrieval (a numeric table row
that dense retrieval missed) is in [docs/evaluation.md](docs/evaluation.md).

The dataset is still small (2 questions), so any numbers illustrate the pipeline; they are
not evidence that one configuration is better in general.

## Run it locally (Windows, PowerShell)

Requirements: Python 3.11 or 3.12 and a free [Google AI Studio](https://aistudio.google.com/apikey)
API key (no billing account needed). Run every command from the project root.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
notepad .env   # set GEMINI_API_KEY (never put it in .env.example)
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload
```

Open http://127.0.0.1:8000 (the same web UI as the hosted version). API docs:
http://127.0.0.1:8000/docs. Locally the data is stored in `data/rag.db` (SQLite).

## Deploy: Render (API) + Cloudflare Pages (UI), free

The Render service also serves the web UI, so **the Render link alone is a working site**:
steps 5 and 6 (Cloudflare Pages) are optional.

The backend and the database must exist first, because the UI needs the backend's address
and the backend needs the UI's address (to allow it through CORS).

1. **Push the repository to GitHub** (`.env` and `data/` are gitignored and never uploaded).
2. **Create the database**: sign in at https://neon.tech → *New project* (free plan) →
   *Connect* → copy the **pooled** connection string (`postgresql://...-pooler...`).
   Never commit it; it contains the password.
3. **Create the admin account in Neon**, from your PC (the app creates its tables on first use):

   ```powershell
   $env:DATABASE_URL = "postgresql://...paste the whole string once..."
   .\.venv\Scripts\python.exe -m backend.auth_admin add-user yourname --role admin
   .\.venv\Scripts\python.exe -m backend.auth_admin add-user guest --role viewer   # optional, for visitors
   Remove-Item Env:DATABASE_URL
   ```

4. **Deploy the backend on Render**: sign in at https://render.com with GitHub →
   *New → Blueprint* → pick the repository. Render reads [render.yaml](render.yaml) and asks
   for the secret values:

   | Name | Value |
   |---|---|
   | `GEMINI_API_KEY` | your key from Google AI Studio |
   | `DATABASE_URL` | the Neon string from step 2 |
   | `CORS_ALLOW_ORIGINS` | leave empty for now (set in step 6) |

   `AUTH_SECRET_KEY` is generated by Render; `AUTH_ENABLED=true`, uploads up to 10 MB and
   600 chunks are preset. When the deploy finishes, open
   `https://<your-service>.onrender.com/health`: it should show `"status":"ok"` and
   `"database":"postgres"`.
5. **Deploy the UI on Cloudflare Pages**: https://dash.cloudflare.com → *Workers & Pages →
   Create → Pages → Connect to Git* → pick the repository, then:

   | Setting | Value |
   |---|---|
   | Framework preset | None |
   | Build command | `python3 scripts/write_frontend_config.py` |
   | Build output directory | `public` |
   | Environment variable `RAG_API_BASE` | `https://<your-service>.onrender.com` (no trailing `/api`) |
   | Environment variable `SKIP_DEPENDENCY_INSTALL` | `1` (the UI needs no Python packages) |

   The build only writes `public/config.js` with the backend address.
6. **Allow the UI to call the backend**: in Render, *your service → Environment* → set
   `CORS_ALLOW_ORIGINS` to the Pages address, e.g. `https://hybrid-rag.pages.dev` (no
   trailing slash; several addresses separated by commas) → *Save* (Render redeploys).
7. Open the `*.pages.dev` link, log in as admin and upload a PDF.

On the free plan Render puts the backend to sleep after 15 minutes without requests; the
next visit wakes it in about a minute (the UI says so). To keep it awake, point a free
uptime monitor (e.g. UptimeRobot or cron-job.org) at `https://<your-service>.onrender.com/ping`
every 10 minutes. `/ping` does not query the database, so it does not keep Neon awake too.
This is a common workaround, not a Render feature; a paid Render plan never sleeps. Without login (`AUTH_ENABLED`
unset) anyone with the link has full admin access, including uploads and deletes, and
spends your Gemini quota.

### Alternative: Vercel

The same repository also deploys to Vercel as one project (UI and API on one site, no
CORS): *Add New → Project* → pick the repository → *Deploy*; *Storage → Create Database →
Neon* (sets `DATABASE_URL`); add `GEMINI_API_KEY`, `AUTH_ENABLED=true`, `AUTH_SECRET_KEY`
(from `.\.venv\Scripts\python.exe -m backend.auth_admin generate-secret`) and
`GEMINI_THINKING_LEVEL=low`; create the admin as in step 3; redeploy. Vercel limits each
request to 300 s and 4.5 MB, so there the app caps uploads at 4 MB and 250 chunks and
skips verification or recovery when an answer would not finish in time.

## Using it

1. **Documents**: upload PDFs (text-based; scanned PDFs are reported as having no
   extractable text). *Re-process* re-chunks and re-embeds a stored PDF after settings change.
2. **Ask**: answers show each claim with its citations (document, printed page, snippet,
   *open PDF* at the page), which citation supports it, the verifier's evidence quote,
   and any removed claims with reasons.
3. **Retrieval inspector**: compare dense, BM25 and hybrid results and their component ranks.
4. **Evaluation**: dataset health, runs, metrics, and human review of claims (admins).

| Setting | Default | Notes |
|---|---|---|
| `RETRIEVAL_MODE` | `hybrid` | or `dense`, `bm25` |
| `VERIFICATION_ENABLED` | `true` | 1 extra LLM call per answer |
| `MAX_RECOVERY_ATTEMPTS` | `1` | each attempt adds 2 calls; on Vercel skipped if it would not finish in time |
| `MAX_UPLOAD_MB` / `MAX_DOCUMENT_CHUNKS` | `4` / no limit | Render blueprint: `10` / `600` |
| `CORS_ALLOW_ORIGINS` | empty | the UI's address when it is hosted on another site |
| `UNSUPPORTED_CLAIM_POLICY` | `remove` | or `flag` (keep and mark) |
| `GEMINI_MODEL` | `gemini-3.8-flash` | has a free tier; check the pricing page before changing |

All settings are documented in [.env.example](.env.example).

**Free-tier limits (measured or reported by the API).** `gemini-3.8-flash` allowed 5
requests per minute when tested, and a verified answer uses 2-4 requests, so expect 1-2
questions per minute, **shared by everyone using your deployment**. Embeddings allow 100
texts per minute (each chunk counts as one), so a 19-page paper (111 chunks) takes about a
minute to index (600 chunks: about 7 minutes, the Render limit). One question took over 4
minutes in testing while Gemini was slow; Render lets it finish, Vercel stops a request
after 300 s.
Google states that free-tier usage may be used to improve its products: do not upload
confidential documents.

## Evaluation

Runs take longer than a serverless request may last, so they run on your PC, against the
database you point them at, and are stored there (and in `evaluation/results/`):

```powershell
# Retrieval comparison (one embedding call per question, no LLM calls)
.\.venv\Scripts\python.exe -m backend.evaluation.run_retrieval_eval
# Full answer pipeline, paced to the free-tier limit (minutes per question)
.\.venv\Scripts\python.exe -m backend.evaluation.run_answer_eval --limit 3
```

To evaluate the deployed collection and see the run in the hosted Evaluation tab, set
`$env:DATABASE_URL` to the Neon connection string first (as in deployment step 5).
Dataset format, metric definitions and the review protocol: [docs/evaluation.md](docs/evaluation.md).

## Login

Login is off by default for local use and must be on for any public deployment.

```powershell
.\.venv\Scripts\python.exe -m backend.auth_admin generate-secret          # paste the line into .env
.\.venv\Scripts\python.exe -m backend.auth_admin add-user alice --role admin
.\.venv\Scripts\python.exe -m backend.auth_admin add-user recruiter --role viewer
# then set AUTH_ENABLED=true in .env and restart the backend
```

| Role | Can |
|---|---|
| `admin` | everything: upload, delete, re-process, save reviews |
| `viewer` | read-only: ask questions, browse documents, use the Retrieval inspector, view evaluation results |

Passwords are stored only as salted scrypt hashes in the database. Sessions are
HMAC-signed tokens that expire after 8 hours; five wrong passwords lock an account for 15
minutes (tracked in the database, so it holds across serverless instances). Roles are
enforced by the backend, not just hidden in the UI. With login enabled but no secret key
or no admin, every request fails with an error instead of serving an unprotected app.

### Public demo (no account needed)

With `PUBLIC_ACCESS=true` (preset in [render.yaml](render.yaml)) visitors land straight in
the app as a read-only **visitor**: they can ask, search, browse documents and view
evaluation results. Uploads, deletions and reviews still need an admin login ("Admin sign
in" in the sidebar).

Visitors spend your Gemini quota, so their use is capped per day (UTC):

| Setting | Default | Meaning |
|---|---|---|
| `PUBLIC_QUESTIONS_PER_VISITOR` | 10 | questions per visitor (by IP address) |
| `PUBLIC_QUESTIONS_PER_DAY` | 100 | questions by all visitors together |
| `PUBLIC_SEARCHES_PER_VISITOR` | 50 | Retrieval-inspector searches per visitor |
| `PUBLIC_SEARCHES_PER_DAY` | 500 | searches by all visitors together |

Signed-in users are not limited. IP addresses are stored only as keyed hashes. The visitor
IP comes from the `X-Forwarded-For` header, which a client can add to, so the per-visitor
limit can be dodged; the site-wide limit is the one that bounds cost.

## Maintenance

```powershell
.\.venv\Scripts\python.exe -m backend.maintenance status          # documents, chunks, missing embeddings
.\.venv\Scripts\python.exe -m backend.maintenance reprocess --all # after changing chunking or embedding settings
```

Like the evaluation scripts, these act on `DATABASE_URL` (local SQLite if unset). Every
API response carries an `X-Request-ID` header; server errors show it in the UI and every
log line includes it (on Render: *your service → Logs*).

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The suite uses fake embedders and LLMs and a temporary SQLite database, so it needs no
network access and no API key. It does not run against Postgres; the deployed database
path is checked by hand after deploying.

## Project structure

```
render.yaml       Render Blueprint for the backend (free web service)
public/           web UI: index.html, app.js, styles.css, config.js (API address)
scripts/          write_frontend_config.py (Cloudflare Pages build step)
app.py            Vercel entrypoint (alternative hosting)
vercel.json       Vercel function settings (alternative hosting)
backend/
  api/            FastAPI routers: auth, documents, retrieval, chat, evaluation
  ingestion/      PDF extraction, chunking (incl. table context), ingestion pipeline
  retrieval/      Gemini embeddings, index cache, BM25, RRF hybrid
  generation/     LLM client (Gemini), answer generation, pipeline factory
  verification/   citation verifier, bounded recovery
  evaluation/     dataset, metrics, CLI runners
  storage/        database schema (SQLAlchemy: SQLite or Postgres), repositories
  maintenance.py  status / reprocess
evaluation/       datasets/ (questions), results/ (runs)
docs/             architecture, evaluation methodology, demo script
tests/            pytest suite
```

## Limitations

- Text-based PDFs only (no OCR); table structure is recovered heuristically from text.
- Verification is an LLM judgment: probabilistic, checked against human reviews but not
  guaranteed. "Supported" means *supported by the cited passage*, not true in the world.
- Hosted limits: on Render's free plan uploads up to 10 MB and 600 chunks, and the backend
  sleeps when idle (about a minute to wake); the free Gemini quota is shared by all visitors.
- Search is exact (every chunk is scored), which is fast for thousands of chunks but would
  need a vector index (e.g. pgvector) for much larger collections.
- One shared document collection: login separates admins from read-only viewers, but all
  users see the same documents.
- The evaluation dataset is still small; no general claims about improvements are made yet.

More in [docs/evaluation.md](docs/evaluation.md#limitations) and
[docs/architecture.md](docs/architecture.md#trade-offs-and-known-limitations).
