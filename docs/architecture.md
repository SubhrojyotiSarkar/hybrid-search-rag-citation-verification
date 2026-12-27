# Architecture

This document explains how the system is put together and why. For setup, see the
[README](../README.md); for how it is measured, see [evaluation.md](evaluation.md).

## Deployment shape

| Piece | Where it runs |
|---|---|
| Web UI (`public/`: HTML, JS, CSS, no compile step) | Cloudflare Pages; `config.js` (written at build time) holds the API address |
| API (`backend.main:app`, FastAPI under uvicorn) | Render free web service ([render.yaml](../render.yaml)); sleeps after 15 min idle |
| Database | Neon Postgres (free plan); SQLite locally and in tests |

The UI and API are on different sites, so the API allows the UI's origin through CORS
(`CORS_ALLOW_ORIGINS`, no cookies: logins use bearer tokens). The PDF viewer link carries
a short-lived file token in the URL because a plain link cannot send a header. The same
code also runs on Vercel as one project (`app.py`, `vercel.json`); the Vercel-only limits
described below apply only there.
| Embeddings, answers, verification | Gemini API (free tier) |

Version 1 ran as a long-lived server with local models (MiniLM embeddings, a
cross-encoder reranker, PyTorch), a FAISS index file, a JSON user file and a Streamlit
UI. None of that fits a serverless function: there is no persistent disk, instances are
created and discarded at will, and PyTorch alone is far over a comfortable bundle size.
Version 2 therefore:

- keeps **all state in the database**: PDFs (`document_files`), chunks with their
  embeddings (`chunks.embedding`, float32 bytes), users, failed-login records, evaluation
  runs and human reviews;
- computes embeddings with the **Gemini embedding API** instead of a local model;
- drops the **cross-encoder reranker** (it needs PyTorch);
- serves a **static UI** that talks to the API over HTTP;
- creates services **lazily on the first request** instead of in a startup hook.

## Components

| Layer | Module | Responsibility |
|---|---|---|
| API | `backend/api/` | FastAPI routers; request validation; errors as `{"detail": {"code", "message"}}` |
| Ingestion | `backend/ingestion/` | PDF extraction, chunking, ingestion and re-processing |
| Storage | `backend/storage/` | SQLAlchemy Core schema (SQLite or Postgres); all queries in `repositories.py` |
| Retrieval | `backend/retrieval/` | Gemini embeddings, index cache, exact vector search, BM25, RRF fusion |
| Generation | `backend/generation/` | provider-agnostic LLM interface, Gemini client, answer generation |
| Verification | `backend/verification/` | claim-level citation verifier, bounded recovery and final status |
| Evaluation | `backend/evaluation/` | datasets, metrics, CLI runners |
| UI | `public/` | login, Ask, Documents, Retrieval inspector, Evaluation |

`backend/main.py` creates the database connection, auth, tokenizer, embedder, index cache
and LLM client on the first `/api` request and keeps them for the life of the instance;
`backend/api/dependencies.py` hands them to request handlers. `backend/generation/factory.py`
builds the answer pipeline from settings, so the API and the evaluation runners use exactly
the same configuration.

## Ingestion

1. **Validate**: extension, `%PDF-` signature, size limit (4 MB on Vercel: request bodies
   over 4.5 MB are rejected by the platform), SHA-256 duplicate check.
2. **Extract** each page with PyMuPDF. Text is whitespace-normalized only, so citation
   snippets match the PDF. Each page records its physical number (for `#page=N` links)
   and its **printed page label**: a journal article whose first page is printed "183"
   cites "p. 186", not "page 4". Pages with fewer than 20 visible characters are flagged
   empty (typically scanned images); a document with no text fails with a clear reason.
3. **Chunk**: 220-token windows with 40-token overlap, snapped to word starts, never
   crossing a page. Tokens are words and punctuation marks (a regex), because Gemini's
   tokenizer is not available offline; `gemini-embedding-001` accepts 2,048 tokens, far
   more than a chunk. Chunk text is sliced from the page string by character offsets, so
   it is an exact substring.
4. **Table context.** When a table is split across chunks, only the first chunk contains
   its caption and column headers; the rest would be bare numbers. Chunks that continue
   a table store the caption and header row as `context`. It is prefixed to the text that
   is embedded, BM25-indexed and shown to the LLM, but it is never part of the cited text.
5. **Embed and persist**: chunks are committed (`chunked`), embedded with task type
   `RETRIEVAL_DOCUMENT`, and their vectors stored with them in one transaction that also
   marks the document `indexed`.

**Embedding quota.** On the free tier every embedded text counts as one request, at most
100 per minute; batching saves round trips, not quota. The embedder paces itself to 90
texts per minute and, on a 429, waits for the delay Google suggests (bounded). A 19-page
paper (111 chunks) took 64 s to index in testing. Because an upload must finish within
one 300 s request, the hosted version refuses documents over 250 chunks up front.

Re-processing (`POST /api/documents/{id}/reprocess`, or `python -m backend.maintenance
reprocess`) re-chunks and re-embeds a stored PDF in place, keeping the document ID. New
chunks and vectors are computed before anything is replaced, so a failure leaves the old
chunks searchable.

## Retrieval

- **Index cache.** Each instance keeps the embedding matrix and a BM25 index in memory,
  tagged with an *index version* (count and maximum ID of indexed chunks, latest document
  update). Every search reads the version (one small query) and rebuilds the cache only if
  it changed, so an upload through one instance is visible to all others on their next
  request.
- **Dense**: Gemini `gemini-embedding-001` at 768 dimensions (the API leaves reduced
  dimensions unnormalized, so vectors are L2-normalized in code); queries use task type
  `RETRIEVAL_QUERY` and are cached. Search is exact: one matrix-vector product over all
  chunks, with document filters applied before ranking.
- **BM25**: lowercased tokens without stopwords; technical compounds are kept and split
  ("f1-score" matches "F1 score"), plain decimals stay whole ("0.06248" does not emit a
  "0" token that would match every number in every table). The IDF is Lucene's
  `log(1 + (N - n + 0.5) / (n + 0.5))`: rank-bm25's default gives a term in exactly half
  the chunks an IDF of 0, silently ignoring real query terms in small collections.
- **Hybrid**: each retriever returns 20 candidates; Reciprocal Rank Fusion
  (`score = Σ 1 / (60 + rank)`) merges them by rank, because BM25 scores and cosine
  similarities are not comparable. Results keep each component's rank and score. If the
  embedding API fails (e.g. quota), hybrid continues with BM25 alone, and the missing
  `dense` component rank makes the fallback visible.

## Answer generation and verification

1. Retrieve the top 8 passages; if none, abstain without an LLM call.
2. **Generate.** Passages are labelled `S1…Sn` inside `<source>` tags marked as untrusted
   (tag-like text inside documents is neutralized). Gemini returns, under a JSON schema,
   atomic claims with the labels that support each one, plus an answer status. Labels the
   model invents are recorded as invalid citations, never shown as sources. The answer
   text is assembled from the claims, so every sentence carries its citations.
3. **Verify.** A separate call sees each claim with only its own cited passages, not the
   question, other passages or the generator's status. It returns supported /
   contradicted / insufficient_evidence with an explanation. The output is validated:
   every claim needs exactly one verdict (otherwise `verification_failed`), supporting
   labels must be the claim's own, and a supported or contradicted verdict must quote
   text that code finds in a cited passage, otherwise it is downgraded.
4. **Recover** (at most `MAX_RECOVERY_ATTEMPTS`, default 1): retrieve 12 passages and
   regenerate with the rejected claims and reasons as feedback; verify again; keep the
   best fully verified attempt.
5. **Finalize.** Unsupported claims are removed from the answer and returned in
   `removed_claims` with reasons (policy `remove`) or kept and marked (policy `flag`).
   No supported claim left means abstention. A technical failure produces
   `verification_failed`, never a verified status.

**Time budget (Vercel only).** A request is stopped after 300 s, and one generation call
took 250 s in testing while Gemini was overloaded. With a 230 s budget: if generation
alone used more than 60% of it, the answer is returned with its claims marked
`verification_failed` ("not enough time") instead of being cut off; a recovery attempt
starts only if another attempt (estimated from the time so far) still fits. Skipping
recovery never weakens verification: unsupported claims are still removed. Locally there
is no budget, so evaluation runs stay comparable.

The LLM is behind a small interface (`generate_structured(system, user, schema)`); the
Gemini client maps every failure to a stable code (rate limit, outage, refusal,
truncation, invalid output) and checks the finish reason before parsing.

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/documents/upload`, `GET /api/documents`, `GET/DELETE /api/documents/{id}` | document management |
| `GET /api/documents/{id}/chunks`, `GET /api/documents/{id}/file`, `POST /api/documents/{id}/reprocess` | inspection, original PDF (from the database), re-processing |
| `POST /api/retrieval/search` | retrieval only, any mode |
| `POST /api/chat/ask` | full answer with claims, citations, verification |
| `GET /api/evaluation/runs`, `GET /api/evaluation/runs/{id}`, `PUT /api/evaluation/runs/{id}/reviews` | runs, metrics, human reviews |
| `GET /api/evaluation/dataset` | dataset size and question types |
| `POST /api/auth/login`, `GET /api/auth/me` | login (when enabled) and the current user |
| `GET /health`, `GET /api/health` | configuration and readiness (never secrets) |

Evaluation runs are not started through the API (version 1 had background jobs): a run
takes many minutes, longer than a serverless request may last. They run from the CLI and
write to the same database.

## Authentication

Optional (`AUTH_ENABLED`), standard library only (`backend/auth.py`):

- **Accounts** in the `users` table with salted scrypt password hashes, managed with
  `python -m backend.auth_admin` (pointed at Neon via `DATABASE_URL` for the hosted site).
  Unknown usernames cost the same time as wrong passwords and get the same message, so
  the login does not reveal which accounts exist.
- **Tokens**: `base64url(JSON) . base64url(HMAC-SHA256)` with subject, role, scope and
  expiry, signed with `AUTH_SECRET_KEY`. An `api` token authorizes API calls; a `file`
  token, embedded in "open PDF" links (browsers cannot send headers for links), can only
  download PDFs. Every request re-checks that the user still exists with the same role,
  so removing a user or changing their role ends existing sessions immediately. The UI
  keeps tokens in `sessionStorage` (cleared when the tab closes).
- **Roles** are enforced by FastAPI dependencies: every `/api` route needs a logged-in user;
  routes that change data (upload, delete, re-process, reviews) need `admin`. `/health`
  and `/api/auth/login` are public.
- **Throttling**: 5 failed logins lock a username for 15 minutes. Failures are recorded
  in the database, because serverless instances share no memory.
- **Fail closed**: login enabled with a missing or short secret key, or no admin account,
  makes every API request return a 500 (`auth_misconfigured`) instead of serving an
  unprotected app.

The UI inserts all document and model text with `textContent`, never as HTML, so a
crafted PDF cannot inject markup or scripts. Not covered: per-user document collections,
password reset by email, single sign-on.

## Operations

- Every request gets an `X-Request-ID` (accepted from the caller if safe), included on
  every log line and in server-error bodies; one access log line per request with latency.
- Unhandled exceptions become a JSON 500 with the request ID; stack traces stay in logs
  (Render: *service → Logs*).
- Without a Gemini key the app still serves documents and BM25 search; uploads, dense
  search and question answering report that the key is missing.
- Secrets (`GEMINI_API_KEY`, `AUTH_SECRET_KEY`, `DATABASE_URL`) come from the environment
  (`.env` locally, the Render service's environment when hosted) and are never logged or returned;
  the CLI tools print the database host only, never the connection string.

## Trade-offs and known limitations

- **Gemini free tier.** No cost, but 5 LLM requests per minute (when tested) shared by all
  visitors, 100 embedded texts per minute, occasional overload errors (503/504, observed
  during testing), and free-tier data may be used by Google. Verification doubles the
  calls per answer. The LLM interface makes a provider switch a single class.
- **No reranker.** Version 1's cross-encoder fixed a case where RRF ranked a decisive BM25
  match (a numeric table row) 10th. Version 2 has no reranker, and its dense retriever is
  different (Gemini instead of MiniLM), so whether that case still fails must be
  re-measured; a strict expected-failure test documents the RRF limitation in isolation.
- **RRF discards score magnitude**; score-aware fusion is an alternative to evaluate.
- **The quote check is strict**: it rejects correct verdicts whose quote is slightly off,
  which costs a recovery attempt (observed once in a real run). The rejected quote is
  recorded so this can be measured.
- **Exact vector search** reloads all embeddings into each instance when the collection
  changes (768 floats = 3 KB per chunk): fine for thousands of chunks; a larger collection
  would move search into Postgres (pgvector).
- **Cold starts**: a new instance connects to the database and loads the index cache on
  its first request (a few seconds; Neon's free plan also pauses an idle database).
- **Text PDFs only**; table structure is recovered heuristically from extracted text.
- **Tests run on SQLite**; the Postgres path is exercised only by the deployed app.
