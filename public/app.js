// Web UI for the RAG API. Plain JavaScript, no build step.
// Security: text from documents and the LLM is untrusted. It is only ever inserted with
// textContent (via el()), never as HTML, so a crafted PDF cannot inject markup or scripts.
"use strict";

const state = { auth: null, health: null, documents: [] };
const SESSION_KEY = "rag-session";
// Where the API lives. config.js sets it when the UI is hosted apart from the backend
// (e.g. UI on Cloudflare Pages, API on Render); empty means the same site as this page.
const API_BASE = String(window.RAG_API_BASE || "").replace(/\/+$/, "");
const maxUploadMb = () => state.health?.max_upload_mb ?? 4;

// ---- helpers ------------------------------------------------------------------------------

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}
const $ = (id) => document.getElementById(id);
const show = (node, visible = true) => node.classList.toggle("hidden", !visible);
const fill = (node, ...children) => { node.replaceChildren(...children.flat().filter((c) => c !== null && c !== undefined)); };
const isAdmin = () => !state.health?.auth_enabled || state.auth?.role === "admin";
const fmtPct = (x) => (x === null || x === undefined ? "–" : `${(x * 100).toFixed(1)}%`);

class ApiError extends Error {
  constructor(status, code, message, requestId) { super(message); this.status = status; this.code = code; this.requestId = requestId; }
}

async function api(path, options = {}) {
  const headers = { ...(options.headers || {}) };
  if (state.auth?.access_token) headers.Authorization = `Bearer ${state.auth.access_token}`;
  if (options.json !== undefined) { headers["Content-Type"] = "application/json"; options.body = JSON.stringify(options.json); }
  let response;
  try {
    response = await fetch(API_BASE + path, { method: options.method || "GET", headers, body: options.body });
  } catch (err) {
    throw new ApiError(0, "network_error", "Cannot reach the server. Check your connection.");
  }
  if (response.status === 204) return null;
  const text = await response.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { /* not JSON (e.g. platform error page) */ }
  if (!response.ok) {
    const detail = data && typeof data.detail === "object" && !Array.isArray(data.detail) ? data.detail : null;
    let message = detail?.message || (Array.isArray(data?.detail) ? data.detail.map((d) => d.msg).join("; ") : null);
    if (!message && response.status === 413) message = `The file is too large for the server (max ${maxUploadMb()} MB).`;
    if (!message && response.status === 504) message = "The server took too long to respond. Try again.";
    if (response.status === 401 && state.health?.auth_enabled && !path.endsWith("/login")) { logout("Your session expired. Log in again."); }
    throw new ApiError(response.status, detail?.code || "http_error", message || `Request failed (HTTP ${response.status}).`, detail?.request_id);
  }
  return data;
}

function errorBox(err) {
  const id = err.requestId ? ` (request ${err.requestId})` : "";
  return el("p", { class: "error" }, `${err.message}${id}`);
}

function banner(message) { const node = $("banner"); node.textContent = message || ""; show(node, Boolean(message)); }

function pdfUrl(documentId, page) {
  const token = state.auth?.file_token ? `?token=${encodeURIComponent(state.auth.file_token)}` : "";
  return `${API_BASE}/api/documents/${encodeURIComponent(documentId)}/file${token}${page ? `#page=${page}` : ""}`;
}

function pageText(chunk) {
  return chunk.page_label && chunk.page_label !== String(chunk.page_number)
    ? `p. ${chunk.page_label} (PDF page ${chunk.page_number})` : `p. ${chunk.page_number}`;
}

// ---- session ------------------------------------------------------------------------------

function loadSession() {
  try {
    const saved = JSON.parse(sessionStorage.getItem(SESSION_KEY) || "null");
    if (saved && new Date(saved.expires_at) > new Date()) state.auth = saved;
  } catch { /* ignore */ }
}

function logout(message) {
  state.auth = null;
  sessionStorage.removeItem(SESSION_KEY);
  show($("app"), false); show($("login"), true);
  $("login-error").textContent = message || "";
  renderSession();
}

function renderSession() {
  const node = $("session");
  if (!state.health?.auth_enabled) { fill(node, el("span", { class: "muted" }, "Login disabled (local mode)")); return; }
  if (!state.auth) { fill(node); return; }
  fill(node, `${state.auth.username} `, el("span", { class: "badge" }, state.auth.role), " ",
    el("button", { class: "link", onclick: () => logout() }, "log out"));
}

$("login-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  $("login-error").textContent = "";
  try {
    const auth = await api("/api/auth/login", { method: "POST", json: { username: $("login-username").value, password: $("login-password").value } });
    state.auth = auth;
    sessionStorage.setItem(SESSION_KEY, JSON.stringify(auth));
    $("login-password").value = "";
    enterApp();
  } catch (err) { $("login-error").textContent = err.message; }
});

// ---- tabs ---------------------------------------------------------------------------------

const loaders = { documents: loadDocuments, evaluation: loadEvaluation };
for (const button of document.querySelectorAll("#tabs button")) {
  button.addEventListener("click", () => {
    for (const b of document.querySelectorAll("#tabs button")) b.classList.toggle("active", b === button);
    for (const tab of document.querySelectorAll(".tab")) show(tab, tab.id === `tab-${button.dataset.tab}`);
    loaders[button.dataset.tab]?.();
  });
}

// ---- documents ----------------------------------------------------------------------------

const STATUS_BADGE = { indexed: "ok", failed: "bad", processing: "warn", chunked: "warn" };

async function refreshDocumentList() {
  state.documents = await api("/api/documents");
  const box = $("ask-documents");
  const indexed = state.documents.filter((d) => d.status === "indexed");
  fill(box, indexed.length ? indexed.map((d) => el("label", {}, el("input", { type: "checkbox", value: d.document_id }), ` ${d.filename}`))
    : el("p", { class: "muted small" }, "No indexed documents yet."));
}

async function loadDocuments() {
  show($("upload-card"), isAdmin());
  const list = $("documents-list");
  try { await refreshDocumentList(); } catch (err) { fill(list, errorBox(err)); return; }
  if (!state.documents.length) { fill(list, el("p", { class: "muted" }, isAdmin() ? "No documents yet: upload a PDF above." : "No documents yet.")); return; }
  const rows = state.documents.map((d) => el("tr", {},
    el("td", {}, el("a", { href: pdfUrl(d.document_id), target: "_blank", rel: "noopener" }, d.filename),
      el("div", { class: "muted small" }, d.document_id)),
    el("td", {}, el("span", { class: `badge ${STATUS_BADGE[d.status] || ""}` }, d.status),
      d.error_message ? el("div", { class: "error small" }, d.error_message) : null),
    el("td", {}, d.page_count ?? "–", d.empty_pages?.length ? el("div", { class: "muted small" }, `${d.empty_pages.length} without text`) : null),
    el("td", {}, d.chunk_count),
    el("td", {}, `${(d.size_bytes / 1024 / 1024).toFixed(2)} MB`),
    el("td", { class: "row" },
      el("button", { class: "secondary", onclick: () => showChunks(d) }, "chunks"),
      isAdmin() ? el("button", { class: "secondary", onclick: (e) => reprocess(d, e.target) }, "re-process") : null,
      isAdmin() ? el("button", { class: "danger", onclick: () => removeDocument(d) }, "delete") : null)));
  fill(list, el("table", {}, el("thead", {}, el("tr", {}, ["File", "Status", "Pages", "Chunks", "Size", ""].map((h) => el("th", {}, h)))), el("tbody", {}, rows)));
}

$("documents-refresh").addEventListener("click", loadDocuments);

$("upload-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = $("upload-file").files[0];
  const status = $("upload-status");
  if (!file) return;
  if (file.size > maxUploadMb() * 1024 * 1024) { fill(status, el("span", { class: "error" }, `The file is larger than ${maxUploadMb()} MB, the server's upload limit.`)); return; }
  const form = new FormData(); form.append("file", file);
  $("upload-submit").disabled = true;
  fill(status, `Uploading and indexing ${file.name}… (extracting, chunking and embedding: about a minute per 90 chunks on the free Gemini tier)`);
  try {
    const doc = await api("/api/documents/upload", { method: "POST", body: form });
    fill(status, el("span", { class: "badge ok" }, doc.status), ` ${doc.filename}: ${doc.page_count} pages, ${doc.chunk_count} chunks.`);
    $("upload-file").value = "";
  } catch (err) { fill(status, errorBox(err)); }
  $("upload-submit").disabled = false;
  loadDocuments();
});

async function reprocess(doc, button) {
  button.disabled = true; button.textContent = "working…";
  try { const after = await api(`/api/documents/${encodeURIComponent(doc.document_id)}/reprocess`, { method: "POST" });
    banner(`Re-processed ${after.filename}: ${doc.chunk_count} → ${after.chunk_count} chunks.`);
  } catch (err) { banner(`Re-processing failed: ${err.message}`); }
  loadDocuments();
}

async function removeDocument(doc) {
  if (!confirm(`Delete ${doc.filename} and all its chunks? This cannot be undone.`)) return;
  try { await api(`/api/documents/${encodeURIComponent(doc.document_id)}`, { method: "DELETE" }); banner(""); }
  catch (err) { banner(`Delete failed: ${err.message}`); }
  fill($("chunks-view"));
  loadDocuments();
}

async function showChunks(doc) {
  const view = $("chunks-view");
  fill(view, el("div", { class: "card" }, "Loading chunks…"));
  try {
    const chunks = await api(`/api/documents/${encodeURIComponent(doc.document_id)}/chunks`);
    fill(view, el("div", { class: "card" }, el("h2", {}, `Chunks of ${doc.filename} (${chunks.length})`),
      chunks.map((c) => el("details", {}, el("summary", {}, `#${c.chunk_index} · ${pageText(c)} · ${c.token_count} tokens`),
        c.context ? el("div", { class: "quote" }, `Table context: ${c.context}`) : null,
        el("div", { class: "passage" }, c.text)))));
  } catch (err) { fill(view, el("div", { class: "card" }, errorBox(err))); }
}

// ---- ask ----------------------------------------------------------------------------------

const OVERALL = {
  verified_within_provided_evidence: ["ok", "Verified within the provided evidence"],
  contains_unresolved_claims: ["warn", "Contains unresolved claims"],
  verification_failed: ["warn", "Verification failed (claims not checked)"],
  insufficient_evidence: ["bad", "Insufficient evidence: the documents do not answer this"],
  unverified: ["", "Unverified"],
};
const CLAIM_CLASS = { supported: "supported", contradicted: "unsupported", insufficient_evidence: "unsupported", verification_failed: "failed" };

function selectedDocumentIds() {
  const ids = [...document.querySelectorAll("#ask-documents input:checked")].map((i) => i.value);
  return ids.length ? ids : null;
}

function renderCitation(c) {
  const mark = c.supports_claim === true ? "✓ " : c.supports_claim === false ? "✗ " : "";
  return el("a", { class: "cite badge", href: pdfUrl(c.document_id, c.page_number), target: "_blank", rel: "noopener",
    title: c.snippet }, `${mark}[${c.source_label}] ${c.filename}, ${pageText(c)}`);
}

function renderClaim(claim) {
  return el("div", { class: `claim ${CLAIM_CLASS[claim.verification_status] || ""}` },
    el("div", {}, claim.text),
    el("div", {}, claim.citations.map(renderCitation),
      claim.invalid_source_labels.length ? el("span", { class: "error small" }, ` invalid citations: ${claim.invalid_source_labels.join(", ")}`) : null),
    el("div", { class: "small muted" }, `verifier: ${claim.verification_status}`, claim.attempt > 1 ? ` · recovery attempt ${claim.attempt}` : "",
      claim.quote_check_failed ? " · verifier quote not found in passage (downgraded)" : "",
      claim.verification_reason ? ` · ${claim.verification_reason}` : ""),
    claim.evidence_quote ? el("div", { class: "quote" }, `“${claim.evidence_quote}”`) : null);
}

function renderAnswer(r) {
  const [cls, label] = OVERALL[r.overall_status] || ["", r.overall_status];
  const m = r.metadata, v = r.verification;
  return el("div", {},
    el("div", { class: "card" },
      el("div", { class: "row" }, el("span", { class: `badge ${cls}` }, label), el("span", { class: "muted small" }, `answer status: ${r.answer_status}`)),
      r.claims.length ? el("h3", {}, "Answer") : null,
      r.claims.map(renderClaim),
      r.missing_information ? el("p", { class: "muted" }, el("strong", {}, "Not covered by the documents: "), r.missing_information) : null,
      r.removed_claims.length ? el("details", {}, el("summary", {}, `${r.removed_claims.length} claim(s) removed by verification`), r.removed_claims.map(renderClaim)) : null,
      el("p", { class: "small muted" },
        `${m.retriever} retrieval, top ${m.top_k} · ${m.llm_calls} LLM call(s) · ${(m.total_ms / 1000).toFixed(1)} s total` +
        (v.enabled ? ` · verification: ${v.supported} supported, ${v.removed} removed, ${v.unresolved} flagged, ${v.failed} failed, ${v.attempts} attempt(s)` : " · verification off") +
        (v.error ? ` · ${v.error}` : ""))),
    el("div", { class: "card" }, el("h3", {}, `Sources given to the model (${r.sources.length})`),
      r.sources.map((s) => el("details", {}, el("summary", {}, `[${s.source_label}] ${s.chunk.filename}, ${pageText(s.chunk)} · rank ${s.retrieval_rank}`),
        s.chunk.context ? el("div", { class: "quote" }, `Table context: ${s.chunk.context}`) : null,
        el("div", { class: "passage" }, s.chunk.text),
        el("a", { href: pdfUrl(s.chunk.document_id, s.chunk.page_number), target: "_blank", rel: "noopener", class: "small" }, "open PDF at this page")))));
}

$("ask-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const result = $("ask-result");
  $("ask-submit").disabled = true;
  fill(result, el("div", { class: "card muted" }, "Retrieving, generating and verifying…"));
  try {
    const answer = await api("/api/chat/ask", { method: "POST", json: { question: $("ask-question").value, document_ids: selectedDocumentIds() } });
    fill(result, renderAnswer(answer));
  } catch (err) {
    const hint = err.status === 429 ? el("p", { class: "muted small" }, "The free Gemini quota is shared by all visitors; wait a minute and try again.") : null;
    fill(result, el("div", { class: "card" }, errorBox(err), hint));
  }
  $("ask-submit").disabled = false;
});

// ---- retrieval inspector ------------------------------------------------------------------

$("search-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const out = $("search-result");
  fill(out, el("div", { class: "card muted" }, "Searching…"));
  try {
    const r = await api("/api/retrieval/search", { method: "POST", json: {
      query: $("search-query").value, retriever: $("search-mode").value, top_k: Number($("search-topk").value) || 8 } });
    fill(out, el("div", { class: "card" }, el("p", { class: "small muted" }, `${r.retriever}: ${r.results.length} result(s) in ${r.latency_ms.toFixed(0)} ms`),
      r.results.map((x) => el("details", {},
        el("summary", {}, `#${x.rank} · score ${x.score.toFixed(4)} · ${x.chunk.filename}, ${pageText(x.chunk)}`,
          Object.keys(x.component_ranks).length ? el("span", { class: "muted small" }, ` · ranks ${Object.entries(x.component_ranks).map(([k, v]) => `${k} #${v}`).join(", ")}`) : null),
        x.chunk.context ? el("div", { class: "quote" }, `Table context: ${x.chunk.context}`) : null,
        el("div", { class: "passage" }, x.chunk.text)))));
  } catch (err) { fill(out, el("div", { class: "card" }, errorBox(err))); }
});

// ---- evaluation ---------------------------------------------------------------------------

function table(rows) {
  if (!rows.length) return el("p", { class: "muted" }, "No rows.");
  const cols = Object.keys(rows[0]);
  return el("table", {}, el("thead", {}, el("tr", {}, cols.map((c) => el("th", {}, c)))),
    el("tbody", {}, rows.map((row) => el("tr", {}, cols.map((c) => el("td", {}, row[c] ?? "–"))))));
}

function kv(obj) {
  // Nested metrics as key/value tables; numbers in 0..1 under rate-like keys shown as %.
  return el("table", { class: "kv" }, el("tbody", {}, Object.entries(obj).map(([key, value]) => el("tr", {},
    el("td", {}, key.replaceAll("_", " ")),
    el("td", {}, value && typeof value === "object" ? kv(value)
      : typeof value === "number" && /rate|precision|recall|accuracy/.test(key) ? fmtPct(value) : value ?? "–")))));
}

async function loadEvaluation() {
  const list = $("runs-list");
  try {
    const ds = await api("/api/evaluation/dataset");
    fill($("dataset-summary"), `Dataset ${ds.path}: ${ds.questions} questions (${ds.reviewed} human-reviewed)`,
      Object.keys(ds.by_type).length ? ` · ${Object.entries(ds.by_type).map(([k, v]) => `${k} ${v}`).join(", ")}` : "",
      ds.error ? el("span", { class: "error" }, ` · ${ds.error}`) : "");
    const runs = await api("/api/evaluation/runs");
    if (!runs.length) { fill(list, el("p", { class: "muted" }, "No evaluation runs in the database yet. Run backend.evaluation.run_retrieval_eval or run_answer_eval (see README).")); return; }
    fill(list, el("table", {}, el("thead", {}, el("tr", {}, ["Run", "Kind", "Questions", "Reviewed claims", "Git"].map((h) => el("th", {}, h)))),
      el("tbody", {}, runs.map((r) => el("tr", {},
        el("td", {}, el("button", { class: "link", onclick: () => showRun(r.run_id) }, r.run_id)),
        el("td", {}, r.kind), el("td", {}, r.questions ?? "–"), el("td", {}, r.reviewed_claims ?? "–"), el("td", {}, r.git || "–"))))));
  } catch (err) { fill(list, errorBox(err)); }
}

async function showRun(runId) {
  const view = $("run-view");
  fill(view, el("div", { class: "card muted" }, "Loading run…"));
  try {
    const run = await api(`/api/evaluation/runs/${encodeURIComponent(runId)}`);
    if (run.kind === "retrieval") {
      fill(view, el("div", { class: "card" }, el("h2", {}, run.run_id),
        el("p", { class: "small muted" }, `${run.dataset.evaluated} of ${run.dataset.questions} questions evaluated · embedding ${run.settings.embedding_model}`),
        table(run.summary),
        run.dataset.excluded?.length ? el("details", {}, el("summary", {}, `${run.dataset.excluded.length} question(s) excluded`), run.dataset.excluded.map((p) => el("div", { class: "small" }, p))) : null,
        run.dataset.evaluated < 20 ? el("p", { class: "small muted" }, "Fewer than 20 questions: differences between configurations are anecdotal.") : null));
      return;
    }
    const metricsBox = el("div", {}, kv(run.metrics));
    fill(view, el("div", { class: "card" }, el("h2", {}, run.run_id),
      el("p", { class: "small muted" }, `${run.settings.llm_model} · ${run.settings.retrieval_mode} retrieval · verification ${run.settings.verification_enabled ? "on" : "off"}`),
      metricsBox),
      el("div", { class: "card" }, el("h2", {}, `Claims to review (${run.claim_rows.length})`),
        el("p", { class: "small muted" }, "Judge whether the cited passages support each claim (not whether it is true in the world)."),
        run.claim_rows.map((row) => reviewRow(run, row, metricsBox))));
  } catch (err) { fill(view, el("div", { class: "card" }, errorBox(err))); }
}

function reviewRow(run, row, metricsBox) {
  const review = run.reviews[row.key];
  const status = el("span", { class: "small muted" }, review ? `reviewed: ${review.human_verdict}` : "not reviewed");
  const select = el("select", { disabled: !isAdmin() }, el("option", { value: "" }, "— no review —"),
    ["supported", "contradicted", "insufficient_evidence"].map((v) => el("option", { value: v, selected: review?.human_verdict === v }, v)));
  const notes = el("input", { placeholder: "notes (optional)", value: review?.notes || "", disabled: !isAdmin(), maxlength: 2000 });
  const save = el("button", { class: "secondary", disabled: !isAdmin(), onclick: async () => {
    try {
      const result = await api(`/api/evaluation/runs/${encodeURIComponent(run.run_id)}/reviews`, { method: "PUT",
        json: { key: row.key, human_verdict: select.value || null, notes: notes.value } });
      status.textContent = select.value ? `saved: ${select.value}` : "review removed";
      fill(metricsBox, kv(result.metrics));
    } catch (err) { status.textContent = err.message; }
  } }, "save");
  return el("details", {}, el("summary", {}, `${row.key} · ${row.state} · verifier: ${row.claim.verification_status} · `, status),
    el("div", { class: "claim" }, row.claim.text),
    row.passages.map((p) => el("div", {}, el("div", { class: "small muted" }, `[${p.source_label}] ${p.filename}, ${pageText(p)}`),
      el("div", { class: "passage" }, p.text))),
    el("div", { class: "row" }, select, notes, save));
}

// ---- startup ------------------------------------------------------------------------------

async function enterApp() {
  show($("login"), false); show($("app"), true);
  renderSession();
  try { await refreshDocumentList(); } catch { /* shown in the Documents tab */ }
}

async function start() {
  // Free hosting (e.g. Render) puts an idle server to sleep; the first request wakes it,
  // which can take about a minute. Say so instead of looking frozen.
  const waking = setTimeout(() => banner("Waking up the server (free hosting sleeps when idle). This can take up to a minute…"), 3000);
  try {
    state.health = await api("/api/health");
  } catch (err) {
    banner(`The server is not working: ${err.message}`);
    return;
  } finally {
    clearTimeout(waking);
  }
  banner("");
  const h = state.health;
  $("upload-limit").textContent = `Max ${h.max_upload_mb} MB.`;
  $("health").textContent = ` · v${h.app_version} · ${h.llm_model} · ${h.embedding_model} · ${h.indexed_documents} document(s) indexed`;
  if (!h.llm_configured) banner("No Gemini API key is configured on the server: question answering, uploads and dense search are unavailable.");
  if (h.auth_enabled) {
    loadSession();
    if (!state.auth) { logout(); return; }
  }
  enterApp();
}

start();
