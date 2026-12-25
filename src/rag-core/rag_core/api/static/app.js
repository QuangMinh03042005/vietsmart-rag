const $ = (id) => document.getElementById(id);

const state = {
  docs: [],
  tags: [],
  tagMap: new Map(),
  selectedTags: new Set(),
  selectedDocIds: new Set(),
  chatHistory: [],
  tagMode: "any",
  controller: null,
  modalDoc: null,
  modalOffset: 0,
  modalTotal: 0,
  modalLimit: 30,
};

function getApiKey() {
  return sessionStorage.getItem("ragcore_api_key") || "";
}

function authHeaders(extra = {}) {
  const headers = { ...extra };
  const key = getApiKey();
  if (key) headers["X-API-Key"] = key;
  return headers;
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, {
    ...options,
    headers: authHeaders(options.headers || {}),
  });
  if (res.status === 401) {
    $("key-modal").showModal();
    throw new Error("Cần nhập X-API-Key hợp lệ.");
  }
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      if (data.detail) detail = String(data.detail);
    } catch {
      /* bỏ qua nếu không phải JSON */
    }
    throw new Error(detail);
  }
  return res.status === 204 ? null : res.json();
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

/* ---------- Theme & API key ---------- */
function initTheme() {
  const saved = localStorage.getItem("ragcore_theme");
  if (saved) document.documentElement.dataset.theme = saved;
  $("btn-theme").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("ragcore_theme", next);
  });
}

function initApiKeyModal() {
  $("btn-api-key").addEventListener("click", () => {
    $("api-key-input").value = getApiKey();
    $("key-modal").showModal();
  });
  $("btn-close-key").addEventListener("click", () => $("key-modal").close());
  $("btn-clear-key").addEventListener("click", () => {
    sessionStorage.removeItem("ragcore_api_key");
    $("api-key-input").value = "";
    $("key-modal").close();
    refreshAll();
  });
  $("key-form").addEventListener("submit", () => {
    const val = $("api-key-input").value.trim();
    if (val) sessionStorage.setItem("ragcore_api_key", val);
    else sessionStorage.removeItem("ragcore_api_key");
    refreshAll();
  });
}

/* ---------- Stats & Documents ---------- */
async function loadStats() {
  try {
    const data = await apiFetch("/v1/stats");
    $("stat-docs").textContent = String(data.documents);
    $("stat-chunks").textContent = String(data.chunks);
    $("stat-models").textContent = `${data.embedding_model || "-"} · ${data.llm_model}`;
    const stale = $("stat-stale");
    if (data.stale_documents > 0) {
      stale.textContent = `Cảnh báo: ${data.stale_documents} tài liệu cần re-ingest.`;
      stale.classList.remove("hidden");
    } else {
      stale.classList.add("hidden");
    }
  } catch (err) {
    $("stat-models").textContent = err.message;
  }
}

function updateDocFilterUi() {
  const count = state.selectedDocIds.size;
  $("active-doc-filter").classList.toggle("hidden", count === 0);
  $("active-doc-count").textContent = `Tài liệu: ${count}`;
}

function renderDocs() {
  const q = $("doc-filter").value.trim().toLowerCase();
  const list = $("doc-list");
  list.replaceChildren();
  const filtered = state.docs.filter(
    (d) => !q || d.title.toLowerCase().includes(q) || d.filename.toLowerCase().includes(q),
  );
  if (!filtered.length) {
    list.append(el("li", "subtitle", "Chưa có tài liệu nào khớp."));
    return;
  }
  for (const doc of filtered) {
    const li = el("li", "doc-item");
    const check = document.createElement("input");
    check.type = "checkbox";
    check.className = "doc-check";
    check.title = "Chỉ tìm kiếm/hỏi đáp trong tài liệu này";
    check.checked = state.selectedDocIds.has(doc.id);
    check.addEventListener("click", (e) => e.stopPropagation());
    check.addEventListener("change", () => {
      if (check.checked) state.selectedDocIds.add(doc.id);
      else state.selectedDocIds.delete(doc.id);
      updateDocFilterUi();
    });

    const info = el("div", "doc-info");
    info.append(el("div", "doc-title", doc.title));
    const meta = el("div", "doc-meta");
    meta.append(el("span", "badge", doc.kind));
    meta.append(el("span", "", `${doc.chunk_count} chunk · ${doc.page_count} tr.`));
    info.append(meta);
    info.addEventListener("click", () => openChunksModal(doc));

    const del = el("button", "doc-del", "🗑");
    del.type = "button";
    del.title = "Xoá tài liệu";
    del.addEventListener("click", () => deleteDocument(doc));

    li.append(check, info, del);
    list.append(li);
  }
  updateDocFilterUi();
}

async function loadDocuments() {
  try {
    const data = await apiFetch("/v1/documents?limit=200&offset=0");
    state.docs = data.items || [];
    renderDocs();
  } catch {
    /* lỗi đã hiện ở stats */
  }
}

async function deleteDocument(doc) {
  if (!confirm(`Xoá tài liệu "${doc.title}"?`)) return;
  try {
    await apiFetch(`/v1/documents/${encodeURIComponent(doc.id)}`, { method: "DELETE" });
    state.selectedDocIds.delete(doc.id);
    await refreshAll();
  } catch (err) {
    alert(`Không xoá được: ${err.message}`);
  }
}

async function refreshAll() {
  await Promise.all([loadStats(), loadDocuments(), loadTags()]);
}

/* ---------- Tags ---------- */
function tagBadgeNode(tagId) {
  const spec = state.tagMap.get(tagId);
  const label = spec ? spec.name_vi : tagId;
  const cls = spec && spec.group === "function" ? "badge tag-func" : "badge tag-domain";
  return el("span", cls, label);
}

function appendTagBadges(parent, tagIds) {
  if (!tagIds || !tagIds.length) return;
  const row = el("div", "tag-badges");
  for (const tagId of tagIds) row.append(tagBadgeNode(tagId));
  parent.append(row);
}

function updateTagSelectionUi() {
  const count = state.selectedTags.size;
  const badge = $("active-tag-count");
  badge.textContent = String(count);
  badge.classList.toggle("hidden", count === 0);
  $("btn-tag-mode").textContent = `Chế độ: ${state.tagMode === "all" ? "AND" : "OR"}`;
  document.querySelectorAll(".tag-chip").forEach((chip) => {
    chip.classList.toggle("selected", state.selectedTags.has(chip.dataset.tagId));
  });
}

function renderTagChips() {
  const domainBox = $("tag-chips-domain");
  const funcBox = $("tag-chips-function");
  domainBox.replaceChildren();
  funcBox.replaceChildren();
  for (const tag of state.tags) {
    const chip = el("button", "tag-chip", `${tag.name_vi} (${tag.count})`);
    chip.type = "button";
    chip.dataset.tagId = tag.id;
    chip.addEventListener("click", () => {
      if (state.selectedTags.has(tag.id)) state.selectedTags.delete(tag.id);
      else state.selectedTags.add(tag.id);
      updateTagSelectionUi();
    });
    if (tag.group === "function") funcBox.append(chip);
    else domainBox.append(chip);
  }
  updateTagSelectionUi();
}

async function loadTags() {
  try {
    const data = await apiFetch("/v1/tags");
    state.tags = data.tags || [];
    state.tagMap = new Map(state.tags.map((t) => [t.id, t]));
    $("tag-bar-summary").textContent =
      `Đã gán nhãn ${data.tagged_chunks}/${data.total_chunks} chunk` +
      (data.tagger_enabled ? " · tagger bật" : " · tagger tắt");
    renderTagChips();
  } catch {
    /* bỏ qua nếu chưa xác thực */
  }
}

function initTagBar() {
  $("btn-toggle-tags").addEventListener("click", () => {
    $("tag-bar").classList.toggle("hidden");
  });
  $("btn-tag-mode").addEventListener("click", () => {
    state.tagMode = state.tagMode === "any" ? "all" : "any";
    updateTagSelectionUi();
  });
  $("btn-clear-tags").addEventListener("click", () => {
    state.selectedTags.clear();
    updateTagSelectionUi();
  });
}

/* ---------- Chunks Modal ---------- */
async function openChunksModal(doc) {
  state.modalDoc = doc;
  state.modalOffset = 0;
  $("modal-title").textContent = doc.title;
  $("chunks-modal").showModal();
  await loadModalChunks();
}

async function loadModalChunks() {
  const doc = state.modalDoc;
  if (!doc) return;
  const body = $("modal-body");
  body.replaceChildren(el("p", "subtitle", "Đang tải chunks..."));
  try {
    const url = `/v1/documents/${encodeURIComponent(doc.id)}/chunks?limit=${state.modalLimit}&offset=${state.modalOffset}`;
    const data = await apiFetch(url);
    state.modalTotal = data.total;
    $("modal-meta").textContent = `${doc.filename} · ${doc.kind} · tổng ${data.total} chunk`;
    const from = data.total ? state.modalOffset + 1 : 0;
    const to = Math.min(state.modalOffset + data.items.length, data.total);
    $("modal-page").textContent = `${from}–${to} / ${data.total}`;
    $("btn-prev-chunks").disabled = state.modalOffset === 0;
    $("btn-next-chunks").disabled = state.modalOffset + state.modalLimit >= data.total;

    body.replaceChildren();
    for (const chunk of data.items) {
      const card = el("div", "chunk-item");
      const head = el("div", "cite-head");
      head.append(el("span", "badge", `#${chunk.ordinal}`));
      head.append(el("span", "", chunk.section_path || "(không có mục)"));
      head.append(el("span", "badge", `tr.${chunk.page_from}-${chunk.page_to}`));
      if (!chunk.verified) head.append(el("span", "badge warn", "scan"));
      card.append(head, el("p", "chunk-text", chunk.text));
      appendTagBadges(card, chunk.tags);
      body.append(card);
    }
  } catch (err) {
    body.replaceChildren(el("p", "status-banner", err.message));
  }
}

function initChunksModal() {
  $("btn-close-modal").addEventListener("click", () => $("chunks-modal").close());
  $("btn-prev-chunks").addEventListener("click", () => {
    state.modalOffset = Math.max(0, state.modalOffset - state.modalLimit);
    loadModalChunks();
  });
  $("btn-next-chunks").addEventListener("click", () => {
    state.modalOffset += state.modalLimit;
    loadModalChunks();
  });
}

/* ---------- Upload & Background Job ---------- */
function setJobStatus(text, kind = "") {
  const box = $("job-status");
  box.textContent = text;
  box.className = `job-status ${kind}`.trim();
}

async function uploadFile(file) {
  setJobStatus(`Đang tải lên "${file.name}"...`);
  const form = new FormData();
  form.append("file", file);
  try {
    const data = await apiFetch("/v1/documents?background=true", {
      method: "POST",
      body: form,
    });
    if (data.job) {
      setJobStatus(`Đang nạp nền "${file.name}" (job ${data.job.id.slice(0, 8)})...`);
      await pollJob(data.job.id, file.name);
    } else if (data.document) {
      setJobStatus(`Đã nạp "${data.document.title}" (${data.document.chunk_count} chunk).`, "ok");
      await refreshAll();
    }
  } catch (err) {
    setJobStatus(`Lỗi upload: ${err.message}`, "err");
  }
}

async function pollJob(jobId, filename) {
  for (;;) {
    await new Promise((r) => setTimeout(r, 1500));
    try {
      const job = await apiFetch(`/v1/jobs/${encodeURIComponent(jobId)}`);
      if (job.status === "done") {
        setJobStatus(`Hoàn tất nạp "${filename}".`, "ok");
        await refreshAll();
        return;
      }
      if (job.status === "failed") {
        setJobStatus(`Nạp lỗi "${filename}": ${job.error || "không rõ"}`, "err");
        return;
      }
    } catch (err) {
      setJobStatus(`Lỗi kiểm tra job: ${err.message}`, "err");
      return;
    }
  }
}

function initUpload() {
  const zone = $("drop-zone");
  const input = $("file-input");
  $("btn-pick-file").addEventListener("click", () => input.click());
  input.addEventListener("change", () => {
    if (input.files[0]) uploadFile(input.files[0]);
    input.value = "";
  });
  zone.addEventListener("dragover", (e) => {
    e.preventDefault();
    zone.classList.add("drag-over");
  });
  zone.addEventListener("dragleave", () => zone.classList.remove("drag-over"));
  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("drag-over");
    if (e.dataTransfer.files[0]) uploadFile(e.dataTransfer.files[0]);
  });
}

/* ---------- Chat SSE & Citations ---------- */
function renderAnswerWithCitations(container, text, citations, cardMap) {
  container.replaceChildren();
  const re = /\[(\d+)\]/g;
  let last = 0;
  for (const match of text.matchAll(re)) {
    const start = match.index ?? 0;
    if (start > last) container.append(document.createTextNode(text.slice(last, start)));
    const idx = Number(match[1]);
    if (idx >= 1 && idx <= citations.length) {
      const btn = el("button", "cite-ref", `[${idx}]`);
      btn.type = "button";
      btn.addEventListener("click", () => {
        const card = cardMap.get(idx);
        if (!card) return;
        card.scrollIntoView({ behavior: "smooth", block: "nearest" });
        card.classList.add("highlight");
        setTimeout(() => card.classList.remove("highlight"), 1600);
      });
      container.append(btn);
    } else {
      container.append(document.createTextNode(match[0]));
    }
    last = start + match[0].length;
  }
  if (last < text.length) container.append(document.createTextNode(text.slice(last)));
}

function renderCitations(container, citations) {
  container.replaceChildren();
  const cardMap = new Map();
  if (!citations.length) return cardMap;
  for (const c of citations) {
    const card = el("div", "cite-card");
    const head = el("div", "cite-head");
    head.append(el("span", "badge", `[${c.index}]`));
    head.append(el("span", "", c.document));
    if (c.section_path) head.append(el("span", "subtitle", `· ${c.section_path}`));
    head.append(el("span", "badge", `tr.${c.page_from}-${c.page_to}`));
    if (c.verified === false) head.append(el("span", "badge warn", "scan"));
    card.append(head, el("p", "cite-snippet", c.snippet));
    appendTagBadges(card, c.tags);
    container.append(card);
    cardMap.set(c.index, card);
  }
  return cardMap;
}

async function handleChatSubmit(e) {
  e.preventDefault();
  const input = $("chat-input");
  const question = input.value.trim();
  if (!question || state.controller) return;
  input.value = "";

  const feed = $("chat-feed");
  const empty = feed.querySelector(".empty-state");
  if (empty) empty.remove();

  const msg = el("article", "msg");
  const qEl = el("div", "msg-q", question);
  const aEl = el("div", "msg-a");
  const rewrittenEl = el("div", "rewritten-note hidden");
  const bodyEl = el("div", "answer-body streaming");
  const statusEl = el("div", "status-banner hidden");
  const citesEl = el("div", "citations-list hidden");
  aEl.append(rewrittenEl, bodyEl, statusEl, citesEl);
  msg.append(qEl, aEl);
  feed.append(msg);
  feed.scrollTop = feed.scrollHeight;

  const controller = new AbortController();
  state.controller = controller;
  $("btn-send").disabled = true;
  $("btn-stop").classList.remove("hidden");

  let fullText = "";
  let citations = [];
  let cardMap = new Map();

  try {
    const res = await fetch("/v1/chat", {
      method: "POST",
      headers: authHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({
        question,
        top_k: Number($("top-k").value),
        stream: true,
        tags: Array.from(state.selectedTags),
        tag_mode: state.tagMode,
        document_ids: Array.from(state.selectedDocIds),
        history: state.chatHistory.slice(-6),
      }),
      signal: controller.signal,
    });
    if (res.status === 401) {
      $("key-modal").showModal();
      throw new Error("Cần nhập X-API-Key hợp lệ.");
    }
    if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";

      for (const frame of frames) {
        for (const line of frame.split("\n")) {
          if (!line.startsWith("data:")) continue;
          const payload = line.slice(5).trim();
          if (!payload || payload === "[DONE]") continue;
          const ev = JSON.parse(payload);
          if (ev.type === "citations") {
            if (ev.rewritten_question) {
              rewrittenEl.textContent = `Truy vấn theo ngữ cảnh: ${ev.rewritten_question}`;
              rewrittenEl.classList.remove("hidden");
            }
            citations = ev.citations || [];
            if (citations.length) {
              cardMap = renderCitations(citesEl, citations);
              citesEl.classList.remove("hidden");
            }
          } else if (ev.type === "delta") {
            fullText += ev.text || "";
            renderAnswerWithCitations(bodyEl, fullText, citations, cardMap);
            feed.scrollTop = feed.scrollHeight;
          } else if (ev.type === "error") {
            statusEl.textContent = ev.message || "Lỗi gọi LLM.";
            statusEl.classList.remove("hidden");
          } else if (ev.type === "done") {
            if (ev.refused) {
              citesEl.classList.add("hidden");
              statusEl.textContent = `Từ chối trả lời (${ev.reason || "refused"}).`;
              statusEl.classList.remove("hidden");
            } else {
              if (fullText.trim()) {
                state.chatHistory.push(
                  { role: "user", content: question },
                  { role: "assistant", content: fullText.trim() },
                );
                state.chatHistory = state.chatHistory.slice(-6);
              }
              if (ev.reason) {
                statusEl.textContent = `Cảnh báo trích dẫn: ${ev.reason}`;
                statusEl.classList.remove("hidden");
              }
            }
          }
        }
      }
    }
  } catch (err) {
    if (err.name === "AbortError") {
      statusEl.textContent = "Đã dừng nhận câu trả lời.";
      statusEl.classList.remove("hidden");
    } else {
      statusEl.textContent = `Lỗi: ${err.message}`;
      statusEl.classList.remove("hidden");
    }
  } finally {
    bodyEl.classList.remove("streaming");
    state.controller = null;
    $("btn-send").disabled = false;
    $("btn-stop").classList.add("hidden");
  }
}

/* ---------- Hybrid Search ---------- */
async function handleSearchSubmit(e) {
  e.preventDefault();
  const query = $("search-input").value.trim();
  if (!query) return;
  const out = $("search-results");
  out.replaceChildren(el("p", "subtitle", "Đang tìm kiếm..."));
  try {
    const data = await apiFetch("/v1/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        top_k: Number($("top-k").value),
        tags: Array.from(state.selectedTags),
        tag_mode: state.tagMode,
        document_ids: Array.from(state.selectedDocIds),
      }),
    });
    out.replaceChildren();
    if (!data.hits.length) {
      out.append(el("p", "subtitle", "Không tìm thấy đoạn văn bản nào phù hợp."));
      return;
    }
    for (const hit of data.hits) {
      const card = el("article", "hit-card");
      const scores = el("div", "hit-scores");
      scores.append(el("span", "badge", `#${hit.rank}`));
      scores.append(el("span", "badge", `fused ${hit.score_fused.toFixed(4)}`));
      scores.append(el("span", "badge", `dense ${hit.score_dense.toFixed(3)}`));
      scores.append(el("span", "badge", `bm25 ${hit.score_bm25.toFixed(2)}`));
      if (hit.score_rerank !== null && hit.score_rerank !== undefined) {
        scores.append(el("span", "badge", `rerank ${hit.score_rerank.toFixed(3)}`));
      }
      if (hit.weak_match) scores.append(el("span", "badge warn", "weak_match"));
      if (hit.verified === false) scores.append(el("span", "badge warn", "scan"));

      const title = `${hit.document} · ${hit.section_path || "(không có mục)"} · tr.${hit.page_from}-${hit.page_to}`;
      card.append(scores, el("div", "hit-title", title), el("p", "hit-snippet", hit.snippet));
      appendTagBadges(card, hit.tags);
      out.append(card);
    }
  } catch (err) {
    out.replaceChildren(el("p", "status-banner", `Lỗi tìm kiếm: ${err.message}`));
  }
}

/* ---------- Tabs & Bootstrap ---------- */
function initTabs() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => {
        const active = t === btn;
        t.classList.toggle("active", active);
        t.setAttribute("aria-selected", String(active));
      });
      document.querySelectorAll(".panel").forEach((p) => {
        p.classList.toggle("active", p.id === `panel-${btn.dataset.tab}`);
      });
    });
  });
}

function init() {
  initTheme();
  initApiKeyModal();
  initChunksModal();
  initUpload();
  initTagBar();
  initTabs();

  $("btn-refresh").addEventListener("click", refreshAll);
  $("btn-clear-docs").addEventListener("click", () => {
    state.selectedDocIds.clear();
    renderDocs();
  });
  $("btn-new-chat").addEventListener("click", () => {
    state.controller?.abort();
    state.chatHistory = [];
    const feed = $("chat-feed");
    const empty = el("div", "empty-state");
    empty.append(
      el("h3", "", "Hỏi đáp trực tiếp trên kho tài liệu"),
      el(
        "p",
        "",
        "Câu trả lời được stream theo thời gian thực. Bấm vào các số trích dẫn [1], [2] để xem ngay đoạn văn bản gốc.",
      ),
    );
    feed.replaceChildren(empty);
  });
  $("doc-filter").addEventListener("input", renderDocs);
  $("chat-form").addEventListener("submit", handleChatSubmit);
  $("chat-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("chat-form").requestSubmit();
    }
  });
  $("btn-stop").addEventListener("click", () => state.controller?.abort());
  $("search-form").addEventListener("submit", handleSearchSubmit);

  refreshAll();
}

init();
