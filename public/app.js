// Web UI for the RAG API. Plain JavaScript, no build step.
// Security: text from documents and the LLM is untrusted. It is only ever inserted with
// textContent (via el()), never as HTML, so a crafted PDF cannot inject markup or scripts.
"use strict";

const state = { auth: null, health: null, documents: [], scope: new Set() };
const SESSION_KEY = "rag-session";
const THEME_KEY = "rag-theme";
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
    else if (key === "style") node.style.cssText = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}
function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
  use.setAttribute("href", `#i-${name}`);
  svg.append(use);
  return svg;
}
const $ = (id) => document.getElementById(id);
const show = (node, visible = true) => node.classList.toggle("hidden", !visible);
const fill = (node, ...children) => { node.replaceChildren(...children.flat().filter((c) => c !== null && c !== undefined && c !== false)); };
const isAdmin = () => !state.health?.auth_enabled || state.auth?.role === "admin";
// Public demo: visitors use the site without an account (read-only, with daily limits).
const isPublic = () => Boolean(state.health?.public_access);
const isVisitor = () => isPublic() && !state.auth;
const fmtPct = (x) => (x === null || x === undefined ? "–" : `${(x * 100).toFixed(1)}%`);
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const pill = (text, kind = "") => el("span", { class: `pill ${kind}` }, text);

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
    if (!message && (response.status === 502 || response.status === 503)) message = "The server is starting or restarting. Try again in a minute.";
    if (!message && response.status === 504) message = "The server took too long to respond. Try again.";
    if (response.status === 401 && state.health?.auth_enabled && !path.endsWith("/login")) { logout("Your session expired. Sign in again."); }
    throw new ApiError(response.status, detail?.code || "http_error", message || `Request failed (HTTP ${response.status}).`, detail?.request_id);
  }
  return data;
}

function errorCard(err, hint) {
  const id = err.requestId ? el("div", { class: "tiny muted" }, `Request ID: ${err.requestId}`) : null;
  return el("div", { class: "verdict bad" }, el("div", { class: "verdict-icon" }, "!"),
    el("div", {}, el("h2", {}, "Something went wrong"), el("p", {}, err.message), hint ? el("p", { class: "small" }, hint) : null, id));
}

function banner(message) { const node = $("banner"); node.textContent = message || ""; show(node, Boolean(message)); }

function toast(message, kind = "") {
  const node = el("div", { class: `toast ${kind}` }, message);
  $("toasts").append(node);
  setTimeout(() => node.remove(), kind === "bad" ? 7000 : 4000);
}

function pdfUrl(documentId, page) {
  const token = state.auth?.file_token ? `?token=${encodeURIComponent(state.auth.file_token)}` : "";
  return `${API_BASE}/api/documents/${encodeURIComponent(documentId)}/file${token}${page ? `#page=${page}` : ""}`;
}

function pageText(chunk) {
  return chunk.page_label && chunk.page_label !== String(chunk.page_number)
    ? `p. ${chunk.page_label} (PDF ${chunk.page_number})` : `p. ${chunk.page_number}`;
}

function contextLine(chunk) {
  return chunk.context ? el("div", { class: "context" }, el("b", {}, "Table context: "), chunk.context) : null;
}

function fold(summaryChildren, bodyChildren, open = false) {
  return el("details", { class: "fold", open }, el("summary", {}, summaryChildren), el("div", { class: "fold-body" }, bodyChildren));
}

function spinnerButton(button, busy, label) {
  button.disabled = busy;
  if (busy) { button.dataset.label = button.textContent; fill(button, el("span", { class: "spinner" }), label || "Working…"); }
  else fill(button, button.dataset.label || label || "");
}

// ---- theme --------------------------------------------------------------------------------

function applyTheme(theme) {
  if (theme) document.documentElement.dataset.theme = theme; else delete document.documentElement.dataset.theme;
  const dark = theme ? theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  fill($("theme-toggle"), icon(dark ? "sun" : "moon"));
}
(() => {
  let saved = null;
  try { saved = localStorage.getItem(THEME_KEY); } catch { /* storage unavailable */ }
  applyTheme(saved);
  $("theme-toggle").addEventListener("click", () => {
    const dark = document.documentElement.dataset.theme
      ? document.documentElement.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    const next = dark ? "light" : "dark";
    try { localStorage.setItem(THEME_KEY, next); } catch { /* ignore */ }
    applyTheme(next);
  });
})();

// ---- session ------------------------------------------------------------------------------

function loadSession() {
  try {
    const saved = JSON.parse(sessionStorage.getItem(SESSION_KEY) || "null");
    if (saved && new Date(saved.expires_at) > new Date()) state.auth = saved;
  } catch { /* ignore */ }
}

function showLogin(message) {
  show($("app"), false); show($("boot"), false); show($("login"), true);
  show($("login-back"), isPublic());
  $("login-error").textContent = message || "";
  $("login-username").focus();
}

function logout(message) {
  state.auth = null;
  try { sessionStorage.removeItem(SESSION_KEY); } catch { /* ignore */ }
  renderSession();
  if (isPublic()) {
    // Back to the public demo as a visitor rather than to a login wall.
    enterApp();
    if (message) toast(message);
    return;
  }
  showLogin(message);
}

function renderSession() {
  const node = $("session");
  if (!state.health?.auth_enabled) {
    fill(node, el("div", { class: "avatar" }, "L"), el("div", { class: "session-who" }, el("strong", {}, "Local mode"), el("span", { class: "tiny muted" }, "login disabled")));
    return;
  }
  if (!state.auth && isPublic()) {
    fill(node,
      el("div", { class: "avatar" }, "V"),
      el("div", { class: "session-who" }, el("strong", {}, "Visitor"), el("span", { class: "tiny muted" }, "public demo")),
      el("button", { class: "link-btn admin-signin", onclick: () => showLogin() }, "Admin sign in"));
    return;
  }
  if (!state.auth) { fill(node); return; }
  fill(node,
    el("div", { class: "avatar" }, state.auth.username.slice(0, 1)),
    el("div", { class: "session-who" }, el("strong", {}, state.auth.username), el("span", { class: "tiny muted" }, state.auth.role)),
    el("button", { class: "icon-btn", title: "Sign out", "aria-label": "Sign out", onclick: () => logout() }, icon("out")));
}

$("login-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  $("login-error").textContent = "";
  const button = $("login-submit");
  spinnerButton(button, true, "Signing in…");
  try {
    const auth = await api("/api/auth/login", { method: "POST", json: { username: $("login-username").value, password: $("login-password").value } });
    state.auth = auth;
    try { sessionStorage.setItem(SESSION_KEY, JSON.stringify(auth)); } catch { /* session-only */ }
    $("login-password").value = "";
    enterApp();
  } catch (err) { $("login-error").textContent = err.message; }
  spinnerButton(button, false);
});
$("login-back").addEventListener("click", () => { $("login-password").value = ""; enterApp(); });

// ---- tabs ---------------------------------------------------------------------------------

const loaders = { documents: loadDocuments, evaluation: loadEvaluation };
function openTab(name) {
  for (const b of document.querySelectorAll("#tabs button")) b.classList.toggle("active", b.dataset.tab === name);
  for (const tab of document.querySelectorAll(".tab")) show(tab, tab.id === `tab-${name}`);
  loaders[name]?.();
  window.scrollTo({ top: 0 });
}
for (const button of document.querySelectorAll("#tabs button")) button.addEventListener("click", () => openTab(button.dataset.tab));

// ---- documents ----------------------------------------------------------------------------

const STATUS_PILL = { indexed: "ok", failed: "bad", processing: "warn", chunked: "warn" };

async function refreshDocumentList() {
  state.documents = await api("/api/documents");
  const indexed = state.documents.filter((d) => d.status === "indexed");
  $("doc-count").textContent = state.documents.length || "";
  for (const id of [...state.scope]) if (!indexed.some((d) => d.document_id === id)) state.scope.delete(id);
  renderScope(indexed);
  renderExamples(indexed);
}

function renderScope(indexed) {
  const box = $("ask-documents");
  if (!indexed.length) {
    fill(box, el("span", { class: "muted small" }, isAdmin() ? "No indexed documents yet. " : "No documents yet."),
      isAdmin() ? el("button", { class: "link-btn small", onclick: () => openTab("documents") }, "Upload a PDF") : null);
    return;
  }
  const all = el("button", { type: "button", class: `chip ${state.scope.size ? "" : "active"}`, onclick: () => { state.scope.clear(); renderScope(indexed); } }, "All documents");
  fill(box, all, indexed.map((d) => el("button", {
    type: "button", class: `chip ${state.scope.has(d.document_id) ? "active" : ""}`, title: d.filename,
    onclick: () => { state.scope.has(d.document_id) ? state.scope.delete(d.document_id) : state.scope.add(d.document_id); renderScope(indexed); },
  }, d.filename)));
}

const EXAMPLES = [
  "What is the main contribution of this document?",
  "Which methods were compared, and which performed best?",
  "What data was used, and what are its limitations?",
];
function renderExamples(indexed) {
  const box = $("ask-examples");
  if (!indexed.length || $("ask-result").childElementCount) { fill(box); return; }
  fill(box, EXAMPLES.map((q) => el("button", { type: "button", class: "example", onclick: () => { $("ask-question").value = q; $("ask-question").focus(); } }, q)));
}

async function loadDocuments() {
  show($("upload-form"), isAdmin());
  const list = $("documents-list");
  if (!state.documents.length) fill(list, el("div", { class: "card" }, el("div", { class: "progress" })));
  try { await refreshDocumentList(); } catch (err) { fill(list, errorCard(err)); return; }
  if (!state.documents.length) {
    fill(list, el("div", { class: "empty" }, el("strong", {}, "No documents yet"),
      isAdmin() ? "Upload a PDF above to start asking questions." : "An admin needs to upload documents first."));
    return;
  }
  fill(list, state.documents.map((d) => el("div", { class: "doc" },
    el("div", { class: "doc-icon" }, "PDF"),
    el("div", { class: "doc-main" },
      el("div", { class: "doc-title" }, el("a", { href: pdfUrl(d.document_id), target: "_blank", rel: "noopener", title: d.filename }, d.filename),
        pill(d.status, STATUS_PILL[d.status] || "")),
      el("div", { class: "doc-meta" }, [
        d.page_count != null ? plural(d.page_count, "page") : null,
        plural(d.chunk_count, "chunk"),
        `${(d.size_bytes / 1024 / 1024).toFixed(2)} MB`,
        d.empty_pages?.length ? `${d.empty_pages.length} page(s) without text` : null,
      ].filter(Boolean).join(" · ")),
      d.error_message ? el("div", { class: "small error" }, d.error_message) : null),
    el("div", { class: "doc-actions" },
      el("button", { class: "btn sm ghost", onclick: () => showChunks(d) }, "View chunks"),
      isAdmin() ? el("button", { class: "btn sm ghost", onclick: (e) => reprocess(d, e.currentTarget) }, "Re-process") : null,
      isAdmin() ? el("button", { class: "btn sm danger", onclick: () => removeDocument(d) }, "Delete") : null))));
}

$("documents-refresh").addEventListener("click", loadDocuments);

function chooseFile(file) {
  if (!file) { show($("upload-chosen"), false); return; }
  $("upload-name").textContent = `${file.name} · ${(file.size / 1024 / 1024).toFixed(2)} MB`;
  show($("upload-chosen"), true);
  fill($("upload-status"));
}
$("upload-file").addEventListener("change", () => chooseFile($("upload-file").files[0]));
const dropzone = $("upload-form");
for (const type of ["dragenter", "dragover"]) dropzone.addEventListener(type, (e) => { e.preventDefault(); dropzone.classList.add("drag"); });
for (const type of ["dragleave", "drop"]) dropzone.addEventListener(type, (e) => { e.preventDefault(); dropzone.classList.remove("drag"); });
dropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer?.files?.[0];
  if (!file) return;
  const transfer = new DataTransfer(); transfer.items.add(file);
  $("upload-file").files = transfer.files;
  chooseFile(file);
});

$("upload-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = $("upload-file").files[0];
  const status = $("upload-status");
  if (!file) return;
  if (file.size > maxUploadMb() * 1024 * 1024) { fill(status, el("span", { class: "error" }, `This file is larger than ${maxUploadMb()} MB, the server's upload limit.`)); return; }
  const form = new FormData(); form.append("file", file);
  const button = $("upload-submit");
  spinnerButton(button, true, "Indexing…");
  const started = Date.now();
  const elapsed = el("span", { class: "elapsed" }, "0 s");
  const timer = setInterval(() => { elapsed.textContent = `${Math.round((Date.now() - started) / 1000)} s`; }, 1000);
  fill(status, el("div", { class: "progress" }),
    el("div", { class: "row-between" }, el("span", { class: "muted" }, "Extracting text, chunking and embedding. Embedding takes about a minute per 90 chunks on the free Gemini tier."), elapsed));
  try {
    const doc = await api("/api/documents/upload", { method: "POST", body: form });
    fill(status, el("div", {}, pill("indexed", "ok"), ` ${doc.filename}: ${plural(doc.page_count, "page")}, ${plural(doc.chunk_count, "chunk")}.`));
    $("upload-file").value = ""; show($("upload-chosen"), false);
    toast(`${doc.filename} is ready to ask about.`);
  } catch (err) { fill(status, el("span", { class: "error" }, err.message)); }
  clearInterval(timer);
  spinnerButton(button, false);
  loadDocuments();
});

async function reprocess(doc, button) {
  spinnerButton(button, true, "Re-processing…");
  try {
    const after = await api(`/api/documents/${encodeURIComponent(doc.document_id)}/reprocess`, { method: "POST" });
    toast(`Re-processed ${after.filename}: ${doc.chunk_count} → ${after.chunk_count} chunks.`);
  } catch (err) { toast(`Re-processing failed: ${err.message}`, "bad"); }
  loadDocuments();
}

async function removeDocument(doc) {
  if (!confirm(`Delete ${doc.filename} and all its chunks? This cannot be undone.`)) return;
  try { await api(`/api/documents/${encodeURIComponent(doc.document_id)}`, { method: "DELETE" }); toast(`Deleted ${doc.filename}.`); }
  catch (err) { toast(`Delete failed: ${err.message}`, "bad"); }
  fill($("chunks-view"));
  loadDocuments();
}

async function showChunks(doc) {
  const view = $("chunks-view");
  fill(view, el("div", { class: "card" }, el("div", { class: "progress" })));
  try {
    const chunks = await api(`/api/documents/${encodeURIComponent(doc.document_id)}/chunks`);
    const list = el("div", {});
    const render = (q) => fill(list, chunks.filter((c) => !q || c.text.toLowerCase().includes(q)).map((c) => fold(
      [el("span", { class: "rank" }, `#${c.chunk_index}`), el("span", { class: "summary-main" }, c.text.slice(0, 120)),
        el("span", { class: "tiny muted" }, `${pageText(c)} · ${c.token_count} tok`)],
      [contextLine(c), el("div", { class: "passage" }, c.text)])));
    const filter = el("input", { placeholder: "Filter chunks by text…", oninput: (e) => render(e.target.value.trim().toLowerCase()) });
    render("");
    fill(view, el("div", { class: "card" },
      el("div", { class: "row-between" }, el("h2", { class: "card-title" }, `Chunks of ${doc.filename}`), pill(`${chunks.length} chunks`, "plain")),
      el("div", { class: "chunk-tools" }, filter), list));
    view.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) { fill(view, errorCard(err)); }
}

// ---- ask ----------------------------------------------------------------------------------

const OVERALL = {
  verified_within_provided_evidence: ["ok", "✓", "Verified against the cited sources", "Every claim below was checked by an independent verifier against the passage it cites."],
  contains_unresolved_claims: ["warn", "!", "Some claims could not be confirmed", "Claims the verifier could not confirm are marked below. Treat them with care."],
  verification_failed: ["warn", "?", "Verification did not complete", "The answer was generated, but the verifier failed (often a busy free-tier API). The claims are not checked."],
  insufficient_evidence: ["bad", "∅", "The documents don't answer this", "No supported answer could be built from the retrieved passages, so the system abstained."],
  unverified: ["neutral", "–", "Not verified", "Verification is turned off on the server."],
};
const CLAIM_CLASS = { supported: "supported", contradicted: "unsupported", insufficient_evidence: "unsupported", verification_failed: "failed" };
const CLAIM_PILL = {
  supported: ["ok", "Supported"], contradicted: ["bad", "Contradicted"],
  insufficient_evidence: ["bad", "Not supported by citation"], verification_failed: ["warn", "Not checked"], unverified: ["", "Not verified"],
};

function renderCitation(c) {
  const mark = c.supports_claim === true ? "yes" : c.supports_claim === false ? "no" : "";
  return el("a", { class: `cite ${mark}`, href: pdfUrl(c.document_id, c.page_number), target: "_blank", rel: "noopener",
    title: c.snippet || "" }, el("b", {}, c.source_label), el("span", { class: "cite-name" }, c.filename), el("span", {}, pageText(c)));
}

function renderClaim(claim) {
  const [kind, label] = CLAIM_PILL[claim.verification_status] || ["", claim.verification_status];
  const notes = [
    claim.attempt > 1 ? `found on recovery attempt ${claim.attempt}` : null,
    claim.quote_check_failed ? "the verifier's quote was not found in the passage, so the claim was downgraded" : null,
    claim.verification_reason || null,
  ].filter(Boolean);
  return el("li", { class: `claim ${CLAIM_CLASS[claim.verification_status] || ""}` },
    el("div", { class: "claim-text" }, claim.text),
    el("div", { class: "claim-meta" }, pill(label, kind), claim.citations.map(renderCitation),
      claim.invalid_source_labels.length ? pill(`invalid citation ${claim.invalid_source_labels.join(", ")}`, "bad") : null),
    claim.evidence_quote ? el("div", { class: `evidence ${claim.verification_status === "supported" ? "" : "dim"}` }, `“${claim.evidence_quote}”`) : null,
    notes.length ? el("div", { class: "claim-note" }, notes.join(" · ")) : null);
}

function renderAnswer(question, r) {
  const [kind, glyph, title, explain] = OVERALL[r.overall_status] || ["neutral", "–", r.overall_status, ""];
  const m = r.metadata, v = r.verification;
  const stats = [
    v.enabled ? pill(`${v.supported} supported`, "ok") : null,
    v.enabled && v.removed ? pill(`${v.removed} removed`, "bad") : null,
    v.enabled && v.unresolved ? pill(`${v.unresolved} flagged`, "warn") : null,
    v.enabled && v.failed ? pill(`${v.failed} not checked`, "warn") : null,
    pill(`${m.retriever} retrieval · top ${m.top_k}`, "plain"),
    pill(`${plural(m.llm_calls, "LLM call")}`, "plain"),
    pill(`${(m.total_ms / 1000).toFixed(1)} s`, "plain"),
  ];
  return el("div", {},
    el("div", { class: "question-echo" }, question),
    el("div", { class: `verdict ${kind}` }, el("div", { class: "verdict-icon" }, glyph),
      el("div", {}, el("h2", {}, title), el("p", {}, explain), v.error ? el("p", { class: "small" }, `Detail: ${v.error}`) : null,
        el("div", { class: "stat-row" }, stats))),
    r.claims.length ? el("ol", { class: "claims" }, r.claims.map(renderClaim)) : null,
    r.missing_information ? el("div", { class: "callout" }, el("strong", {}, "Not covered by the documents: "), r.missing_information) : null,
    r.removed_claims.length ? [el("div", { class: "section-label" }, `Removed by verification (${r.removed_claims.length})`),
      fold(el("span", { class: "summary-main" }, "Claims the cited passages did not support"), el("ol", { class: "claims" }, r.removed_claims.map(renderClaim)))] : null,
    el("div", { class: "section-label" }, `Sources given to the model (${r.sources.length})`),
    r.sources.map((s) => fold(
      [el("span", { class: "rank" }, s.source_label), el("span", { class: "summary-main" }, s.chunk.filename),
        el("span", { class: "tiny muted" }, `${pageText(s.chunk)} · rank ${s.retrieval_rank}`)],
      [contextLine(s.chunk), el("div", { class: "passage" }, s.chunk.text),
        el("a", { href: pdfUrl(s.chunk.document_id, s.chunk.page_number), target: "_blank", rel: "noopener", class: "small" }, "Open the PDF at this page →")])));
}

async function ask() {
  const question = $("ask-question").value.trim();
  if (!question) return;
  const result = $("ask-result");
  const button = $("ask-submit");
  spinnerButton(button, true, "Working…");
  fill($("ask-examples"));
  const started = Date.now();
  const elapsed = el("span", { class: "elapsed" }, "0 s");
  const timer = setInterval(() => { elapsed.textContent = `${Math.round((Date.now() - started) / 1000)} s`; }, 1000);
  fill(result, el("div", { class: "card working" },
    el("div", { class: "working-head" }, el("strong", {}, "Working on your question"), elapsed),
    el("div", { class: "progress" }),
    el("div", { class: "steps" }, el("span", {}, "Retrieve passages"), el("span", {}, "Draft a cited answer"), el("span", {}, "Verify each claim")),
    el("p", { class: "tiny muted" }, "Usually 20–90 seconds on the free Gemini tier; longer when the API is busy.")));
  try {
    const answer = await api("/api/chat/ask", { method: "POST", json: { question, document_ids: state.scope.size ? [...state.scope] : null } });
    fill(result, renderAnswer(question, answer));
  } catch (err) {
    const demoLimit = err.code?.startsWith("public_limit");
    const hint = err.status === 429 && !demoLimit ? "The free Gemini quota is shared by everyone using this site. Wait a minute and try again." : null;
    fill(result, errorCard(err, hint));
  }
  clearInterval(timer);
  spinnerButton(button, false);
  refreshQuota();
}

async function refreshQuota() {
  const node = $("ask-quota");
  if (!isVisitor()) { show(node, false); return; }
  try {
    const u = await api("/api/chat/usage");
    if (!u.limited) { show(node, false); return; }
    node.textContent = u.questions_remaining ? `${u.questions_remaining} of ${u.questions_limit} free questions left today` : "No free questions left today";
    node.classList.toggle("empty-quota", !u.questions_remaining);
    show(node, true);
  } catch { show(node, false); }
}

$("ask-form").addEventListener("submit", (event) => { event.preventDefault(); ask(); });
$("ask-question").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) { event.preventDefault(); if (!$("ask-submit").disabled) ask(); }
});

// ---- retrieval inspector ------------------------------------------------------------------

const MODE_HELP = {
  hybrid: "Dense and BM25 rankings fused with Reciprocal Rank Fusion.",
  dense: "Semantic similarity of Gemini embeddings.",
  bm25: "Keyword matching with BM25.",
};
const searchMode = () => document.querySelector('input[name="search-mode"]:checked').value;
for (const radio of document.querySelectorAll('input[name="search-mode"]')) radio.addEventListener("change", () => { $("search-mode-help").textContent = MODE_HELP[searchMode()]; });
$("search-mode-help").textContent = MODE_HELP.hybrid;

$("search-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const out = $("search-result");
  fill(out, el("div", { class: "card" }, el("div", { class: "progress" })));
  try {
    const r = await api("/api/retrieval/search", { method: "POST", json: {
      query: $("search-query").value, retriever: searchMode(), top_k: Number($("search-topk").value) || 8 } });
    const top = Math.max(...r.results.map((x) => x.score), 1e-9);
    fill(out,
      el("div", { class: "section-label" }, `${r.results.length} result(s) · ${r.retriever} · ${r.latency_ms.toFixed(0)} ms`),
      r.results.length ? r.results.map((x) => fold(
        el("div", { class: "hit-summary" },
          el("span", { class: "rank" }, `#${x.rank}`),
          el("div", { class: "hit-main" }, el("span", { class: "hit-title" }, `${x.chunk.filename} · ${pageText(x.chunk)}`),
            el("div", { class: "bar" }, el("i", { style: `width:${Math.max(4, (x.score / top) * 100).toFixed(1)}%` }))),
          el("div", { class: "hit-side" }, Object.entries(x.component_ranks).map(([k, v]) => pill(`${k} #${v}`, "accent")),
            el("span", { class: "score" }, x.score.toFixed(4)))),
        [contextLine(x.chunk), el("div", { class: "passage" }, x.chunk.text)]))
        : el("div", { class: "empty" }, el("strong", {}, "No results"), "Try other words, or another retriever."));
  } catch (err) { fill(out, errorCard(err)); }
});

// ---- evaluation ---------------------------------------------------------------------------

function table(rows) {
  if (!rows.length) return el("p", { class: "muted" }, "No rows.");
  const cols = Object.keys(rows[0]);
  const cell = (v) => (typeof v === "number" ? el("td", { class: "num" }, Number.isInteger(v) ? v : v.toFixed(3)) : el("td", {}, v ?? "–"));
  return el("div", { class: "table-wrap" }, el("table", {}, el("thead", {}, el("tr", {}, cols.map((c) => el("th", {}, c.replaceAll("_", " "))))),
    el("tbody", {}, rows.map((row) => el("tr", {}, cols.map((c) => cell(row[c])))))));
}

function kv(obj) {
  // Nested metrics as key/value tables; numbers in 0..1 under rate-like keys shown as %.
  return el("table", { class: "kv" }, el("tbody", {}, Object.entries(obj).map(([key, value]) => el("tr", {},
    el("td", {}, key.replaceAll("_", " ")),
    el("td", {}, value && typeof value === "object" ? kv(value)
      : typeof value === "number" && /rate|precision|recall|accuracy/.test(key) ? fmtPct(value) : value ?? "–")))));
}

const stat = (label, value, sub) => el("div", { class: "stat" }, el("div", { class: "stat-label" }, label), el("div", { class: "stat-value" }, value), sub ? el("div", { class: "stat-sub" }, sub) : null);

async function loadEvaluation() {
  const list = $("runs-list");
  fill(list, el("div", { class: "progress" }));
  try {
    const [ds, runs] = await Promise.all([api("/api/evaluation/dataset"), api("/api/evaluation/runs")]);
    fill($("dataset-summary"),
      stat("Questions", ds.questions, ds.path),
      stat("Human-reviewed", ds.reviewed, "questions with a reviewed answer"),
      stat("Evaluation runs", runs.length, runs.length ? `latest: ${runs[0].kind}` : "none yet"),
      Object.keys(ds.by_type).length ? stat("Question types", Object.keys(ds.by_type).length, Object.entries(ds.by_type).map(([k, v]) => `${k} ${v}`).join(", ")) : null);
    if (ds.error) toast(`Dataset problem: ${ds.error}`, "bad");
    if (!runs.length) { fill(list, el("div", { class: "empty" }, el("strong", {}, "No runs yet"), "Run backend.evaluation.run_retrieval_eval or run_answer_eval (see the README).")); return; }
    fill(list, el("div", { class: "table-wrap" }, el("table", {}, el("thead", {}, el("tr", {}, ["Run", "Kind", "Questions", "Reviewed claims", "Git"].map((h) => el("th", {}, h)))),
      el("tbody", {}, runs.map((r) => el("tr", {},
        el("td", {}, el("button", { class: "link-btn", onclick: () => showRun(r.run_id) }, r.run_id)),
        el("td", {}, pill(r.kind, "accent")), el("td", { class: "num" }, r.questions ?? "–"), el("td", { class: "num" }, r.reviewed_claims ?? "–"),
        el("td", { class: "tiny muted" }, r.git || "–")))))));
  } catch (err) { fill(list, errorCard(err)); }
}

async function showRun(runId) {
  const view = $("run-view");
  fill(view, el("div", { class: "card" }, el("div", { class: "progress" })));
  try {
    const run = await api(`/api/evaluation/runs/${encodeURIComponent(runId)}`);
    if (run.kind === "retrieval") {
      fill(view, el("div", { class: "card" }, el("h2", { class: "card-title" }, run.run_id),
        el("p", { class: "small muted" }, `${run.dataset.evaluated} of ${run.dataset.questions} questions evaluated · embedding ${run.settings.embedding_model}`),
        el("div", { style: "margin-top:12px" }, table(run.summary)),
        run.dataset.excluded?.length ? fold(`${run.dataset.excluded.length} question(s) excluded`, run.dataset.excluded.map((p) => el("div", { class: "small" }, p))) : null,
        run.dataset.evaluated < 20 ? el("div", { class: "callout" }, "Fewer than 20 questions: differences between configurations are anecdotal.") : null));
    } else {
      const metricsBox = el("div", {}, kv(run.metrics));
      fill(view, el("div", { class: "card" }, el("h2", { class: "card-title" }, run.run_id),
        el("p", { class: "small muted" }, `${run.settings.llm_model} · ${run.settings.retrieval_mode} retrieval · verification ${run.settings.verification_enabled ? "on" : "off"}`),
        el("div", { style: "margin-top:12px" }, metricsBox)),
        el("div", { class: "section-label" }, `Claims to review (${run.claim_rows.length})`),
        el("p", { class: "small muted", style: "margin-bottom:10px" }, "Judge whether the cited passages support each claim, not whether it is true in the world."),
        run.claim_rows.map((row) => reviewRow(run, row, metricsBox)));
    }
    view.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) { fill(view, errorCard(err)); }
}

function reviewRow(run, row, metricsBox) {
  const review = run.reviews[row.key];
  const status = review ? pill(`reviewed: ${review.human_verdict}`, "ok") : pill("not reviewed", "plain");
  const select = el("select", { disabled: !isAdmin() }, el("option", { value: "" }, "— no review —"),
    ["supported", "contradicted", "insufficient_evidence"].map((v) => el("option", { value: v, selected: review?.human_verdict === v }, v.replaceAll("_", " "))));
  const notes = el("input", { placeholder: "Notes (optional)", value: review?.notes || "", disabled: !isAdmin(), maxlength: 2000 });
  const save = el("button", { class: "btn sm primary", disabled: !isAdmin(), onclick: async () => {
    try {
      const result = await api(`/api/evaluation/runs/${encodeURIComponent(run.run_id)}/reviews`, { method: "PUT",
        json: { key: row.key, human_verdict: select.value || null, notes: notes.value } });
      fill(status, select.value ? `saved: ${select.value}` : "review removed");
      status.className = `pill ${select.value ? "ok" : "plain"}`;
      fill(metricsBox, kv(result.metrics));
      toast("Review saved.");
    } catch (err) { toast(err.message, "bad"); }
  } }, "Save");
  return fold(
    [el("span", { class: "summary-main" }, row.claim.text), pill(`verifier: ${row.claim.verification_status}`, "plain"), status],
    [el("div", { class: "tiny muted" }, `${row.key} · ${row.state}`),
      row.passages.map((p) => el("div", {}, el("div", { class: "tiny muted" }, `[${p.source_label}] ${p.filename}, ${pageText(p)}`), el("div", { class: "passage" }, p.text))),
      el("div", { class: "review-row" }, select, notes, save)]);
}

// ---- startup ------------------------------------------------------------------------------

async function enterApp() {
  show($("boot"), false); show($("login"), false); show($("app"), true);
  renderSession();
  show($("visitor-intro"), isVisitor());
  openTab("ask");  // re-renders role-dependent controls after signing in or out
  refreshQuota();
  try { await refreshDocumentList(); } catch { /* shown in the Documents tab */ }
  $("ask-question").focus();
}

async function start() {
  show($("boot"), true); show($("boot-retry"), false); show($("boot-spinner"), true);
  $("boot-message").textContent = "Connecting to the server…";
  $("boot-detail").textContent = "";
  // Free hosting (e.g. Render) puts an idle server to sleep; the first request wakes it,
  // which can take about a minute. Say so instead of looking frozen.
  const waking = setTimeout(() => {
    $("boot-message").textContent = "Waking up the server…";
    $("boot-detail").textContent = "Free hosting puts the server to sleep when nobody is using it. Starting it again can take up to a minute.";
  }, 3000);
  try {
    state.health = await api("/api/health");
  } catch (err) {
    clearTimeout(waking);
    show($("boot-spinner"), false);
    $("boot-message").textContent = "The server is not responding.";
    $("boot-detail").textContent = err.message;
    show($("boot-retry"), true);
    return;
  }
  clearTimeout(waking);
  const h = state.health;
  $("upload-limit").textContent = `Up to ${h.max_upload_mb} MB.`;
  $("health").textContent = `v${h.app_version} · ${h.llm_model}`;
  $("health").title = `${h.embedding_model} embeddings · ${h.indexed_documents} document(s), ${h.indexed_chunks} chunks indexed · ${h.database}`;
  if (!h.llm_configured) banner("No Gemini API key is configured on the server: question answering, uploads and dense search are unavailable.");
  if (h.auth_enabled) {
    loadSession();
    if (!state.auth && !h.public_access) { showLogin(); return; }
  }
  enterApp();
}

$("boot-retry").addEventListener("click", start);
start();
