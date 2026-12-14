/*
 * Agent Bricks chat client.
 *
 * A zero-build browser app served from /ui-assets/. Load order (index.html): vendored markdown-it, Vega,
 * Vega-Lite and vega-embed, then genie-viz.js (window.GenieViz), then this file.
 *
 * The networking layer (invocation POST and SSE, background polling, routing keys, managed sessions,
 * memory and tools fetches) keeps the request shapes that runtime/ui.py and runtime/adapter.py expect.
 * Change those requests only together with the backend.
 */

const elements = {
  app: document.querySelector("#app"),
  sidebar: document.querySelector("#sidebar"),
  collapseSidebar: document.querySelector("#collapse-sidebar"),
  newSession: document.querySelector("#new-session"),
  sessionSearch: document.querySelector("#session-search-input"),
  sessionList: document.querySelector("#session-list"),
  tabs: [...document.querySelectorAll(".sidebar-tab")],
  panels: {
    chats: document.querySelector("#panel-chats"),
    memory: document.querySelector("#panel-memory"),
    tools: document.querySelector("#panel-tools"),
  },
  memoryActor: document.querySelector("#memory-actor-input"),
  memorySearch: document.querySelector("#memory-search-input"),
  memoryCount: document.querySelector("#memory-count"),
  memoryEntries: document.querySelector("#memory-entries"),
  memoryRefresh: document.querySelector("#memory-refresh"),
  memoryStoreName: document.querySelector("#memory-store-name"),
  memoryStoreResource: document.querySelector("#memory-store-resource"),
  memoryModal: document.querySelector("#memory-modal"),
  memoryModalTitle: document.querySelector("#memory-modal-title"),
  memoryModalBody: document.querySelector("#memory-modal-body"),
  memoryModalFoot: document.querySelector("#memory-modal-foot"),
  memoryModalClose: document.querySelector("#memory-modal-close"),
  toolsBody: document.querySelector("#tools-body"),
  toolsRefresh: document.querySelector("#tools-refresh"),
  statusDetail: document.querySelector("#status-detail"),
  statusChips: [...document.querySelectorAll(".status-chip")],
  refreshConfig: document.querySelector("#refresh-config"),
  sessionMode: document.querySelector("#session-mode-value"),
  sessionStatus: document.querySelector("#session-status"),
  memoryMode: document.querySelector("#memory-mode-value"),
  memoryStatus: document.querySelector("#memory-status"),
  tracingMode: document.querySelector("#tracing-mode-value"),
  tracingStatus: document.querySelector("#tracing-status"),
  toolsMode: document.querySelector("#tools-mode-value"),
  toolsStatus: document.querySelector("#tools-status"),
  viewerValue: document.querySelector("#viewer-value"),
  viewerAvatar: document.querySelector("#viewer-avatar"),
  brandSub: document.querySelector("#brand-sub"),
  conversationTitle: document.querySelector("#conversation-title"),
  runStatus: document.querySelector("#run-status"),
  copySession: document.querySelector("#copy-session"),
  sessionId: document.querySelector("#session-id"),
  toggleActivity: document.querySelector("#toggle-activity"),
  chatScroll: document.querySelector("#chat-scroll"),
  chatLog: document.querySelector("#chat-log"),
  emptyState: document.querySelector("#empty-state"),
  approvalPanel: document.querySelector("#approval-panel"),
  approvalSummary: document.querySelector("#approval-summary"),
  approveAction: document.querySelector("#approve-action"),
  rejectAction: document.querySelector("#reject-action"),
  composer: document.querySelector("#composer"),
  composerDock: document.querySelector(".composer-dock"),
  attachDocument: document.querySelector("#attach-document"),
  documentInput: document.querySelector("#document-input"),
  documentList: document.querySelector("#document-list"),
  promptInput: document.querySelector("#prompt-input"),
  sendButton: document.querySelector("#send-button"),
  modelSelect: document.querySelector("#model-select"),
  activity: document.querySelector("#activity"),
  clearEvents: document.querySelector("#clear-events"),
  closeActivity: document.querySelector("#close-activity"),
  eventFilters: document.querySelector("#event-filters"),
  eventLog: document.querySelector("#event-log"),
  eventDetail: document.querySelector("#event-detail"),
  eventDetailJson: document.querySelector("#event-detail-json"),
  copyEventDetail: document.querySelector("#copy-event-detail"),
};

// Until genie-viz.js loads, render messages as plain markdown rather than breaking the chat.
const GenieViz = window.GenieViz || {
  extract: (content) => ({ text: String(content ?? ""), payloads: [] }),
  render: () => null,
  hydrate: () => {},
  dispose: () => {},
};

// The framework label shown in the header subtitle, next to the host.
const AGENT_FRAMEWORK = "LangGraph";

const SESSION_STORAGE_KEY = "databricks-agentbricks-session-id";
const SIDEBAR_STORAGE_KEY = "agentbricks-sidebar-collapsed";
const SESSION_SEARCH_DEBOUNCE_MS = 250;
const EVENT_LIMIT = 80;
const SESSION_GROUPS = ["Today", "Previous 7 days", "Older"];
const CAPABILITY_SUMMARY = { enabled: "Available", degraded: "Limited", disabled: "Unavailable" };
const CAPABILITY_LABELS = { sessions: "Sessions", memory: "Memory", tracing: "Traces", tools: "Tools" };

function newSessionId() {
  return crypto.randomUUID();
}

const state = {
  busy: false,
  // Documents uploaded to the current chat: { id, name, pages, characters, status, error }.
  documents: [],
  config: null,
  capability: null,
  capabilities: {},
  conversationTitle: "",
  draft: null,
  draftText: "",
  events: [],
  eventSeq: 0,
  eventFilter: "all",
  selectedEventId: null,
  instanceId: null,
  lastAssistantBubble: null,
  lastAssistantText: "",
  managedSessionId: "",
  model: "",
  mode: "streaming",
  pendingInterrupt: null,
  sessionFilter: "",
  sessionIndex: [],
  sessionResults: new Map(),
  sessionResultsQuery: null,
  sessionsLoaded: false,
  sessionsManaged: false,
  sessionSearchTimer: null,
  // Every page load starts a new chat; earlier chats remain in the sidebar history.
  sessionId: newSessionId(),
  tab: "chats",
};

function ensureSessionId() {
  if (!state.sessionId) throw new Error("The routing session is not initialized yet.");
  return state.sessionId;
}

function setSessionId(value) {
  const nextSessionId = String(value || "");
  if (!nextSessionId) return;
  if (state.sessionId !== nextSessionId) state.managedSessionId = "";
  state.sessionId = nextSessionId;
  localStorage.setItem(SESSION_STORAGE_KEY, state.sessionId);
  elements.sessionId.textContent = state.sessionId;
}

setSessionId(state.sessionId);

function demoUrl(path) {
  const url = new URL(path, window.location.origin);
  url.searchParams.set("session_id", ensureSessionId());
  return `${url.pathname}${url.search}`;
}

// ---- Small DOM helpers -------------------------------------------------------

function el(tag, className = "", text = "") {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

function icon(id, className = "icon") {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", className);
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
  use.setAttribute("href", `#${id}`);
  svg.append(use);
  return svg;
}

function stateMessage(container, message, kind = "empty") {
  container.replaceChildren(el("div", `state-${kind}`, message));
}

// A CLI command with a copy button, used by status details and the Tools pane.
function commandRow(command) {
  const row = el("div", "cap-command");
  const code = el("code", "", command);
  const copy = el("button", "icon-button");
  copy.type = "button";
  copy.setAttribute("aria-label", `Copy command: ${command}`);
  copy.title = "Copy command";
  copy.append(icon("i-copy"));
  copy.addEventListener("click", (event) => {
    event.stopPropagation();
    void navigator.clipboard.writeText(command).catch(() => {});
  });
  row.append(code, copy);
  return row;
}

function formatJson(value) {
  try {
    return JSON.stringify(value, null, 2);
  } catch {
    return String(value);
  }
}

function escapeHtml(text) {
  return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

// Basic JSON syntax highlighting: wraps tokens in <span> classes for coloring.
// The payload is HTML-escaped first, so runtime data can't inject markup.
function highlightJson(value) {
  const json = escapeHtml(formatJson(value));
  return json.replace(
    /("(?:\\.|[^"\\])*"(\s*:)?|\b(?:true|false)\b|\bnull\b|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)/g,
    (match) => {
      let cls = "json-num";
      if (match.startsWith("&quot;") || match.startsWith('"')) {
        cls = /:\s*$/.test(match) ? "json-key" : "json-str";
      } else if (match === "true" || match === "false") {
        cls = "json-bool";
      } else if (match === "null") {
        cls = "json-null";
      }
      return `<span class="${cls}">${match}</span>`;
    },
  );
}

function errorMessage(error) {
  return typeof error === "string" ? error : error?.message;
}

// ---- Run status and busy state --------------------------------------------------

function setStatus(label, type = "ready") {
  elements.runStatus.textContent = label;
  elements.runStatus.className = `run-status ${type === "ready" ? "" : type}`.trim();
}

// The send button is enabled only when there is text to send and no run is in flight.
function updateSendState() {
  elements.sendButton.disabled = state.busy || !elements.promptInput.value.trim();
}

function setBusy(busy, label = "Working") {
  state.busy = busy;
  if (!busy) {
    cancelFinishingUp();
    clearProgress();
  }
  elements.chatLog.setAttribute("aria-busy", String(busy));
  updateSendState();
  elements.promptInput.disabled = busy;
  elements.approveAction.disabled = busy;
  elements.rejectAction.disabled = busy;
  elements.newSession.disabled = busy;
  elements.modelSelect.disabled = busy || elements.modelSelect.options.length <= 1;
  document.querySelectorAll(".session-open-button").forEach((button) => {
    button.disabled = busy;
  });
  if (busy) setStatus(label, "busy");
  else if (!elements.runStatus.classList.contains("error")) setStatus("Ready");
  // Disabling the prompt during a run drops its focus. Hand it back so the next message can be typed
  // right away, but only if focus wasn't moved somewhere else (e.g. the session search) meanwhile.
  if (!busy) {
    const active = document.activeElement;
    if (!active || active === document.body) elements.promptInput.focus();
  }
}

// ---- Capability status (sidebar footer) -----------------------------------------

// Set a status dot and remember its detail for the status panel. `value` is true (available),
// "degraded" (limited) or false (unavailable).
function setCapability(key, value, detail, command, link) {
  const level = value === true ? "enabled" : value === "degraded" ? "degraded" : "disabled";
  const dots = {
    sessions: elements.sessionStatus,
    memory: elements.memoryStatus,
    tracing: elements.tracingStatus,
    tools: elements.toolsStatus,
  };
  dots[key].className = `status-dot ${level}`;
  dots[key].setAttribute("aria-label", `${CAPABILITY_LABELS[key]}: ${CAPABILITY_SUMMARY[level]}`);
  state.capabilities[key] = { level, detail, command, link };
  if (state.capability === key) renderStatusDetail();
}

function renderStatusDetail() {
  const key = state.capability;
  const item = key ? state.capabilities[key] : null;
  elements.statusChips.forEach((chip) => {
    chip.classList.toggle("selected", chip.dataset.cap === key);
    chip.setAttribute("aria-pressed", String(chip.dataset.cap === key));
  });
  elements.statusDetail.hidden = !item;
  elements.statusDetail.replaceChildren();
  if (!item) return;
  const heading = el("strong", "", `${CAPABILITY_LABELS[key]} · ${CAPABILITY_SUMMARY[item.level]}`);
  elements.statusDetail.append(heading, el("p", "", item.detail || ""));
  if (item.command) {
    elements.statusDetail.append(el("span", "cap-command-label", "Connect by running:"), commandRow(item.command));
  }
  if (item.link) {
    const anchor = el("a", "cap-link");
    anchor.href = item.link.href;
    anchor.target = "_blank";
    anchor.rel = "noopener noreferrer";
    anchor.append(icon("i-external"), el("span", "", item.link.label));
    elements.statusDetail.append(anchor);
  }
}

// ---- Activity (runtime evidence) ----------------------------------------------

// Bucket an event type into one of the filter categories.
function eventCategory(type) {
  const value = String(type || "").toLowerCase();
  if (value === "error" || value.endsWith(".error")) return "error";
  if (value.startsWith("session")) return "sessions";
  if (value.startsWith("memory")) return "memory";
  if (
    value.startsWith("background") ||
    value.startsWith("model") ||
    value.startsWith("run") ||
    ["response", "delta", "message", "interrupt", "runtime.config"].includes(value)
  ) {
    return "invocation";
  }
  return "system";
}

// A short one-line summary for the list, derived from the payload.
function eventSummary(type, payload) {
  if (payload && typeof payload === "object") {
    for (const key of ["message", "summary", "detail", "status", "error"]) {
      if (typeof payload[key] === "string" && payload[key]) return payload[key];
    }
  }
  return String(type || "event");
}

function addEvent(type, payload) {
  state.events.unshift({
    id: `evt-${(state.eventSeq += 1)}`,
    type,
    category: eventCategory(type),
    summary: eventSummary(type, payload),
    payload,
    at: new Date(),
  });
  state.events = state.events.slice(0, EVENT_LIMIT);
  renderEvents();
}

function renderEventDetail() {
  const event = state.events.find((item) => item.id === state.selectedEventId);
  elements.eventDetail.hidden = !event;
  if (event) elements.eventDetailJson.innerHTML = highlightJson(event.payload);
}

function renderEvents() {
  const events = state.events.filter((event) => state.eventFilter === "all" || event.category === state.eventFilter);
  elements.eventLog.replaceChildren();
  if (!events.length) {
    const empty = el("div", "event-empty");
    empty.append(icon("i-list", "icon"), el("strong", "", "No activity yet"), el("span", "", "Runs and tool calls appear here."));
    elements.eventLog.append(empty);
    renderEventDetail();
    return;
  }
  for (const event of events) {
    const row = el("button", `event-row${event.id === state.selectedEventId ? " selected" : ""}`);
    row.type = "button";
    const top = el("div", "event-row-top");
    top.append(
      el("span", `event-row-type cat-${event.category}`, event.type),
      el("span", "event-row-time", event.at.toLocaleTimeString()),
    );
    row.append(top, el("div", "event-row-summary", event.summary));
    row.addEventListener("click", () => {
      state.selectedEventId = event.id;
      renderEvents();
    });
    elements.eventLog.append(row);
  }
  renderEventDetail();
}

// ---- Messages --------------------------------------------------------------------

function normalizeRole(message) {
  const value = String(message?.role || message?.type || "assistant").toLowerCase();
  if (["human", "user"].includes(value)) return "user";
  if (["tool", "function"].includes(value)) return "tool";
  if (["system", "developer"].includes(value)) return "system";
  return "assistant";
}

function extractText(content) {
  if (content == null) return "";
  if (typeof content === "string") return content;
  if (content?.type) return extractText([content]);
  if (Array.isArray(content)) {
    return content
      .map((part) => {
        if (typeof part === "string") return part;
        // Reasoning is displayed separately; metadata never belongs in the answer.
        if (!["text", "input_text", "output_text", "refusal"].includes(part?.type)) return "";
        if (typeof part.text === "string") return part.text;
        if (typeof part.refusal === "string") return part.refusal;
        return "";
      })
      .filter(Boolean)
      .join("\n");
  }
  // Structured payloads (reasoning, signatures, tool args, metadata) are never chat text.
  return typeof content === "object" ? "" : String(content);
}

function extractReasoning(content) {
  return (Array.isArray(content) ? content : [content])
    .filter((part) => ["reasoning", "thinking"].includes(part?.type))
    .map((part) => {
      // Read only public text fields, never signature/encrypted_content or extras.
      const text = part.reasoning ?? part.thinking ?? part.text;
      if (typeof text === "string") return text;
      const parts = part.summary?.length ? part.summary : part.content;
      return (Array.isArray(parts) ? parts : [])
        .filter((item) => ["summary_text", "reasoning_text", "text"].includes(item?.type))
        .map((item) => (typeof item.text === "string" ? item.text : ""))
        .join("\n");
    })
    .filter(Boolean)
    .join("\n");
}

function renderReasoning(answer, reasoning, append = false) {
  if (!reasoning) return;
  let details = answer.parentElement.querySelector(".message-reasoning");
  if (!details) {
    details = document.createElement("details");
    details.className = "message-reasoning";
    details.innerHTML = '<summary>Reasoning</summary><div class="message-reasoning-body"></div>';
    answer.before(details);
  }
  const body = details.lastElementChild;
  renderMessageText(body, (append ? body.dataset.source || "" : "") + reasoning);
}

function hideEmptyState() {
  elements.emptyState.hidden = true;
}

function initials(name) {
  const parts = String(name || "")
    .replace(/@.*/, "")
    .split(/[.\s_-]+/)
    .filter(Boolean);
  if (!parts.length) return "•";
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
}

function setViewer(name) {
  const label = name || "Local developer";
  elements.viewerValue.textContent = label;
  elements.viewerAvatar.textContent = initials(label);
}

function formatClock(date = new Date()) {
  return date.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
}

function messageName(role, label) {
  if (label) return label;
  if (role === "tool") return "Tool";
  if (role === "system") return "System";
  if (role === "error") return "Error";
  return "Agent";
}

// Hover actions under an agent message.
function buildMessageActions(textEl) {
  const actions = el("div", "message-actions");
  const copy = el("button", "message-action");
  copy.type = "button";
  copy.append(icon("i-copy"), el("span", "", "Copy"));
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(textEl.dataset.source ?? textEl.textContent ?? "");
    } catch {
      /* clipboard may be unavailable */
    }
    const span = copy.querySelector("span");
    span.textContent = "Copied";
    window.setTimeout(() => {
      span.textContent = "Copy";
    }, 1200);
  });
  actions.append(copy);
  return actions;
}

const markdown = window.markdownit({ html: false }).disable("image");

// Attach Genie result cards after a message's text. `replace` swaps the cards; otherwise they accumulate.
function attachGenie(textEl, payloads, { replace = false } = {}) {
  let stack = textEl.nextElementSibling;
  if (!stack || !stack.classList.contains("genie-stack")) {
    stack = el("div", "genie-stack");
    textEl.after(stack);
  }
  const next = replace ? payloads : [...(stack.__payloads || []), ...payloads];
  const key = JSON.stringify(next);
  if (stack.__key === key) return;
  GenieViz.dispose(stack);
  stack.__payloads = next;
  stack.__key = key;
  const rendered = next.map((payload) => GenieViz.render(payload)).filter(Boolean);
  stack.replaceChildren(...rendered);
  GenieViz.hydrate(stack);
}

function renderMessageText(element, content) {
  const parsed = GenieViz.extract(content);
  element.dataset.source = parsed.text;
  element.innerHTML = markdown.render(parsed.text);
  if (parsed.payloads.length) attachGenie(element, parsed.payloads, { replace: true });
}

function appendMessage(role, content, label, { time } = {}) {
  hideEmptyState();
  const wrapper = el("article", `message ${role}`);
  const text = el("div", "message-content");
  if (role === "user") {
    text.textContent = content;
    wrapper.append(text);
    elements.chatLog.append(wrapper);
  } else {
    const head = el("div", "message-head");
    head.append(el("span", "message-name", messageName(role, label)), el("span", "message-time", time || formatClock()));
    wrapper.append(head, text);
    // Attach to the document before rendering: Genie charts need a measurable container to mount.
    elements.chatLog.append(wrapper);
    if (role === "assistant") renderMessageText(text, content);
    else text.textContent = content;
    if (role === "assistant") wrapper.append(buildMessageActions(text));
  }
  elements.chatScroll.scrollTop = elements.chatScroll.scrollHeight;
  const bubble = role === "assistant" ? { wrapper, text } : null;
  if (bubble) state.lastAssistantBubble = bubble;
  return bubble || { wrapper, text };
}

function appendError(error) {
  const message = error instanceof Error ? error.message : String(error);
  appendMessage("error", message, "Request failed");
  setStatus("Error", "error");
  addEvent("error", { message });
}

function startDraft() {
  if (state.draft) return state.draft;
  const draft = appendMessage("assistant", "", "Agent");
  draft.wrapper.classList.add("streaming");
  state.draft = draft;
  state.draftText = "";
  return draft;
}

function appendDelta(content) {
  const text = extractText(content);
  const reasoning = extractReasoning(content);
  if (!text && !reasoning) return;
  const draft = startDraft();
  renderReasoning(draft.text, reasoning, true);
  state.draftText += text;
  state.lastAssistantText = state.draftText;
  renderMessageText(draft.text, state.draftText);
  elements.chatScroll.scrollTop = elements.chatScroll.scrollHeight;
}

function finishDraft(finalText = "") {
  if (!state.draft) return false;
  if (finalText) {
    state.draftText = finalText;
    state.lastAssistantText = finalText;
    renderMessageText(state.draft.text, finalText);
  }
  state.draft.wrapper.classList.remove("streaming");
  state.draft = null;
  return true;
}

function toolSummary(message) {
  if (message?.name) return `${message.name}\n${extractText(message.content)}`.trim();
  if (Array.isArray(message?.tool_calls) && message.tool_calls.length) {
    return message.tool_calls.map((call) => `${call.name || "tool"}(${formatJson(call.args || {})})`).join("\n");
  }
  // Only visible text is shown. A message with no text (reasoning-only, metadata-only) yields "".
  return extractText(message?.content);
}

// ---- Tool steps and background progress ---------------------------------------
// Tool calls show as one compact line each ("Calling X", then "Used X" or "Failed X"). The arguments and
// results are not shown in the chat; they remain available in the Activity drawer.

const toolSteps = new Map(); // tool_call_id -> step element
let progressLine = null;

function toolStepLabel(name, status) {
  const verb = status === "running" ? "Calling" : status === "failed" ? "Failed" : "Used";
  return `${verb} ${name || "tool"}`;
}

function setToolStep(step, name, status) {
  step.className = `message tool tool-step ${status}`;
  step.querySelector(".tool-step-label").textContent = toolStepLabel(name, status);
}

function appendToolStep(name, status, callId) {
  hideEmptyState();
  const step = el("article", "message tool tool-step");
  step.append(icon("i-wrench", "icon tool-step-icon"), el("span", "tool-step-label"));
  setToolStep(step, name, status);
  elements.chatLog.append(step);
  if (callId) toolSteps.set(callId, step);
  elements.chatScroll.scrollTop = elements.chatScroll.scrollHeight;
  return step;
}

function appendToolCalls(calls, status = "running") {
  for (const call of calls) appendToolStep(call?.name, status, call?.id);
}

// A tool result closes the step its tool_call_id opened; a result without one gets its own step.
function completeToolStep(message) {
  const name = message?.name;
  const status = message?.status === "error" ? "failed" : "done";
  const step = toolSteps.get(message?.tool_call_id);
  if (step) {
    setToolStep(step, name || step.querySelector(".tool-step-label").textContent.replace(/^\S+ /, ""), status);
    toolSteps.delete(message.tool_call_id);
  } else {
    appendToolStep(name, status);
  }
}

function showProgress(text) {
  if (!progressLine) {
    progressLine = el("div", "progress-line");
    progressLine.append(el("span", "progress-dot"), el("span", "progress-text"));
    elements.chatLog.append(progressLine);
  }
  progressLine.querySelector(".progress-text").textContent = text;
  elements.chatScroll.scrollTop = elements.chatScroll.scrollHeight;
}

function clearProgress() {
  window.clearTimeout(thinkingTimer);
  progressLine?.remove();
  progressLine = null;
}

// Most of the wait before the first token is the model reasoning silently (its thinking isn't
// streamed), not connecting. Once the run has started, or after a short wait, say so instead.
const THINKING_DELAY_MS = 1000;
let thinkingTimer = null;

function showThinking() {
  window.clearTimeout(thinkingTimer);
  if (progressLine?.querySelector(".progress-text").textContent === "Connecting to agent…") {
    showProgress("Thinking…");
  }
}

function scheduleThinking() {
  window.clearTimeout(thinkingTimer);
  thinkingTimer = window.setTimeout(showThinking, THINKING_DELAY_MS);
}

// After the last text delta the server can still be busy for a while (final model message, Genie
// result fetches, checkpoint writes) before the "message" event arrives and the turn ends. If the
// stream goes quiet after a delta, say so inline so it's clear why a new message can't be sent yet.
const FINISHING_UP_DELAY_MS = 1200;
let finishingUpTimer = null;
let finishingUpShown = false;

function cancelFinishingUp() {
  window.clearTimeout(finishingUpTimer);
  finishingUpTimer = null;
  // More output arrived after all (e.g. another tool round): put the header status back.
  if (finishingUpShown && state.busy) setStatus("Streaming", "busy");
  finishingUpShown = false;
}

// The final answer: an assistant message that asks for no further tool calls.
function isFinalAnswer(message) {
  return normalizeRole(message) === "assistant" && !message?.tool_calls?.length;
}

function scheduleFinishingUp() {
  cancelFinishingUp();
  finishingUpTimer = window.setTimeout(() => {
    finishingUpTimer = null;
    if (!state.busy) return;
    finishingUpShown = true;
    showProgress("Finishing up…");
    setStatus("Finishing up", "busy");
  }, FINISHING_UP_DELAY_MS);
}

function handleAgentMessage(message) {
  const role = normalizeRole(message);
  if (role === "user") return;
  if (role === "assistant") {
    const text = extractText(message?.content);
    const reasoning = extractReasoning(message) || extractReasoning(message?.content);
    if (reasoning) renderReasoning(startDraft().text, reasoning);
    if (!text && !message?.tool_calls?.length) return;
    // Genie results arrive as their own message after the explanation; attach them to that reply.
    const parsed = GenieViz.extract(text);
    if (!parsed.text && parsed.payloads.length && state.lastAssistantBubble) {
      attachGenie(state.lastAssistantBubble.text, parsed.payloads);
      return;
    }
    const finished = finishDraft(text);
    if (text && !finished) {
      state.lastAssistantText = text;
      appendMessage("assistant", text, "Agent");
    }
    if (message?.tool_calls?.length) appendToolCalls(message.tool_calls);
    return;
  }
  if (role === "tool") {
    completeToolStep(message);
    return;
  }
  const summary = toolSummary(message);
  if (summary) appendMessage(role, summary, "System");
}

function interruptSummary(interrupt) {
  const requests = interrupt?.value?.action_requests || [];
  if (!requests.length) return "The agent paused and needs a decision.";
  return requests.map((request) => `${request.name || "tool"} ${formatJson(request.args || {})}`).join(" · ");
}

function handleInterrupt(interrupt) {
  finishDraft();
  state.pendingInterrupt = interrupt;
  elements.approvalSummary.textContent = interruptSummary(interrupt);
  elements.approvalPanel.hidden = false;
  appendMessage("system", interruptSummary(interrupt), "Approval required");
}

function handleEvent(event) {
  addEvent(event?.type || "event", event);
  // The connecting placeholder yields to the real output as soon as the agent starts producing it.
  if (["delta", "message", "interrupt"].includes(event?.type)) {
    cancelFinishingUp();
    clearProgress();
  }
  if (event?.type === "run.started") showThinking();
  if (event?.type === "delta") {
    appendDelta(event.content);
    scheduleFinishingUp();
  }
  if (event?.type === "message") {
    handleAgentMessage(event.message);
    // The run can still take a moment to close after the answer (Genie results, checkpointing).
    if (isFinalAnswer(event.message)) scheduleFinishingUp();
  }
  if (event?.type === "interrupt") handleInterrupt(event);
  if (event?.type === "run.failed") return;
  if (event?.error) throw new Error(errorMessage(event.error) || "Agent error");
}

function handleOutput(output) {
  if (output?.length) clearProgress();
  for (const item of output || []) {
    if (item?.type === "interrupt") handleInterrupt(item);
    else handleAgentMessage(item);
  }
  finishDraft();
}

// ---- Invocation transport --------------------------------------------------------

function routingHeaders() {
  const headers = {};
  // The UI reuses its stable session value for routing affinity, but the header is routing-only.
  if (state.sessionId) headers["X-Routing-Key"] = state.sessionId;
  return headers;
}

function invocationHeaders() {
  return { "Content-Type": "application/json", ...routingHeaders() };
}

function invocationPayload(payload, transport = {}) {
  const sessionId = ensureSessionId();
  const input = {
    actor: state.config?.session.actor || sessionId,
    ...payload,
  };
  if (state.model) input.model = state.model;
  return { id: newSessionId(), session_id: sessionId, input, ...transport };
}

function agentResult(result) {
  return result?.output && !Array.isArray(result.output) ? result.output : result;
}

async function jsonResponse(response) {
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const message = errorMessage(body.error) || body.detail || `Request failed with ${response.status}`;
    throw new Error(body.status === "failed" ? `Agent invocation failed: ${message}` : message);
  }
  return body;
}

function sessionItems(payload) {
  return payload?.session_items || [];
}

function sessions(payload) {
  return payload?.sessions || [];
}

async function invokeSync(payload) {
  const response = await fetch("/api/invocations", {
    method: "POST",
    credentials: "same-origin",
    headers: invocationHeaders(),
    body: JSON.stringify(invocationPayload(payload)),
  });
  const result = await jsonResponse(response);
  const output = agentResult(result);
  addEvent("response", result);
  handleOutput(output.output);
  return output;
}

function parseSseFrame(frame) {
  const data = frame
    .split("\n")
    .filter((line) => line.startsWith("data:"))
    .map((line) => line.slice(5).trimStart())
    .join("\n");
  if (!data || data === "[DONE]") return null;
  return JSON.parse(data);
}

async function invokeStreaming(payload) {
  const invocation = invocationPayload(payload, { stream: true });
  const response = await fetch("/api/invocations", {
    method: "POST",
    credentials: "same-origin",
    headers: invocationHeaders(),
    body: JSON.stringify(invocation),
  });
  if (!response.ok || !response.body) await jsonResponse(response);
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let terminal = null;
  while (true) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
    const frames = buffer.split("\n\n");
    buffer = frames.pop() || "";
    for (const frame of frames) {
      const event = parseSseFrame(frame);
      if (["run.failed", "run.completed"].includes(event?.type)) terminal = event;
      if (event) handleEvent(event);
    }
    if (done) break;
  }
  if (buffer.trim()) {
    const event = parseSseFrame(buffer);
    if (["run.failed", "run.completed"].includes(event?.type)) terminal = event;
    if (event) handleEvent(event);
  }
  if (terminal?.type === "run.failed") {
    const message = errorMessage(terminal.error);
    throw new Error(
      message
        ? `Agent invocation failed: ${message}`
        : `Agent invocation ${invocation.id} failed. Check server logs for details.`,
    );
  }
  if (terminal?.type !== "run.completed") {
    throw new Error(`Stream disconnected before invocation ${invocation.id} completed. Check its status before retrying.`);
  }
  finishDraft();
  return { status: state.pendingInterrupt ? "interrupted" : "completed" };
}

function backgroundProgressText(status) {
  if (status === "queued" || status === "pending") return "Queued on the server";
  return "Working on the server…";
}

async function pollBackground(invocationId) {
  let delay = 850;
  while (true) {
    await new Promise((resolve) => setTimeout(resolve, delay));
    const response = await fetch(`/api/invocations/${encodeURIComponent(invocationId)}`, {
      cache: "no-store",
      credentials: "same-origin",
      headers: routingHeaders(),
    });
    if (response.status === 404) {
      throw new Error(
        `Background invocation ${invocationId} is no longer available. Check server logs and tool side effects before retrying.`,
      );
    }
    const result = await jsonResponse(response);
    addEvent("background.poll", result);
    if (result.status === "completed") {
      const output = agentResult(result);
      handleOutput(output.output);
      return output;
    }
    if (result.status === "failed") {
      throw new Error(
        `Background invocation ${invocationId} failed. ${errorMessage(result.error) || "Check server logs for details."}`,
      );
    }
    setStatus(`Background · ${result.status}`, "busy");
    showProgress(backgroundProgressText(result.status));
    // Reduce polling load for long runs without imposing an execution deadline.
    delay = Math.min(delay * 1.5, 5000);
  }
}

async function invokeBackground(payload) {
  const response = await fetch("/api/invocations", {
    method: "POST",
    credentials: "same-origin",
    headers: invocationHeaders(),
    body: JSON.stringify(invocationPayload(payload, { background: true })),
  });
  const started = await jsonResponse(response);
  addEvent("background.started", started);
  setStatus(`Background · ${started.id}`, "busy");
  return pollBackground(started.id);
}

async function dispatch(payload, mode = state.mode) {
  state.lastAssistantText = "";
  state.pendingInterrupt = null;
  elements.approvalPanel.hidden = true;
  if (mode === "streaming") return invokeStreaming(payload);
  if (mode === "background") return invokeBackground(payload);
  return invokeSync(payload);
}

// ---- Managed session state ---------------------------------------------------------

async function ensureManagedSession() {
  if (!state.config?.session.managed) return null;
  const sessionId = ensureSessionId();
  if (state.managedSessionId === sessionId) return sessionId;
  const response = await fetch(demoUrl("/api/demo/sessions"), {
    method: "POST",
    headers: { "Content-Type": "application/json", ...routingHeaders() },
    body: "{}",
  });
  const result = await jsonResponse(response);
  state.managedSessionId = sessionId;
  addEvent("session.managed", result);
  return sessionId;
}

async function refreshSession({ hydrateChat = false } = {}) {
  if (!state.config?.session.history) return;
  try {
    // A chat is created in the store on its first question (see sendText), not when it is opened.
    if (!hydrateChat) return;
    const response = await fetch(demoUrl("/api/demo/session/items"), { cache: "no-store", headers: routingHeaders() });
    const result = await jsonResponse(response);
    const items = sessionItems(result);
    renderSessionTranscript(items);
    for (const interrupt of result.interrupts || []) handleInterrupt(interrupt);
    addEvent("session.items.list", { count: items.length });
  } catch (error) {
    appendMessage("error", error instanceof Error ? error.message : String(error), "Session");
    addEvent("session.error", { message: String(error) });
  }
}

// Sidebar chat list: the session index (fast, untitled) first, then titles and matches from search.
async function refreshSessions() {
  const query = state.sessionFilter.trim();
  if (!state.sessionsLoaded) stateMessage(elements.sessionList, "Loading chats…", "loading");
  try {
    const response = await fetch(demoUrl("/api/demo/sessions"), { cache: "no-store", headers: routingHeaders() });
    const listing = await jsonResponse(response);
    state.sessionIndex = sessions(listing);
    state.sessionsManaged = Boolean(listing.managed);
    renderSessionList();

    const searchUrl = demoUrl(`/api/demo/sessions/search?q=${encodeURIComponent(query)}`);
    const found = await jsonResponse(await fetch(searchUrl, { cache: "no-store", headers: routingHeaders() }));
    // A newer query has started since this request; its results will render instead.
    if (query !== state.sessionFilter.trim()) return;
    state.sessionResults = new Map(sessions(found).map((item) => [item.session_id, item]));
    state.sessionResultsQuery = query;
    state.sessionsLoaded = true;
    renderSessionList();
    addEvent("sessions.list", { count: state.sessionIndex.length, matches: state.sessionResults.size, query: query || undefined });
  } catch (error) {
    state.sessionsLoaded = true;
    stateMessage(elements.sessionList, error instanceof Error ? error.message : String(error), "error");
    addEvent("session.error", { message: String(error) });
  }
}

async function refreshSessionView({ hydrateChat = false } = {}) {
  await refreshSession({ hydrateChat });
  // The sidebar refreshes in the background: the chat stays usable while history and digests load.
  void refreshSessions();
}

// ---- Chat history (sidebar) ----------------------------------------------------------

function relativeTime(value) {
  if (!value) return "";
  const then = new Date(value).getTime();
  if (Number.isNaN(then)) return "";
  const minutes = Math.round((Date.now() - then) / 60000);
  if (minutes < 1) return "Just now";
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours} hr ago`;
  const days = Math.round(hours / 24);
  return days === 1 ? "Yesterday" : `${days} days ago`;
}

function sessionGroup(value) {
  const time = new Date(value || 0).getTime();
  if (!time) return "Older";
  const now = new Date();
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  if (time >= startOfToday) return "Today";
  if (time >= startOfToday - 6 * 86400000) return "Previous 7 days";
  return "Older";
}

function setConversationTitle(text) {
  const title = String(text || "").replace(/\s+/g, " ").trim().slice(0, 80);
  state.conversationTitle = title;
  elements.conversationTitle.textContent = title || "New chat";
  elements.conversationTitle.title = title;
}

function renderSessionList() {
  const query = state.sessionFilter.trim();
  const lowered = query.toLowerCase();
  const results = state.sessionResultsQuery === query ? state.sessionResults : null;
  let items;
  if (query) {
    // While a new query is in flight, filter the last results locally instead of blanking the list.
    items = results
      ? [...results.values()]
      : [...state.sessionResults.values()].filter((item) =>
          `${item.title || ""} ${item.preview || ""} ${item.session_id || ""}`.toLowerCase().includes(lowered),
        );
  } else {
    items = state.sessionIndex.map((item) => ({ ...item, ...(results?.get(item.session_id) || {}) }));
  }
  // Records with no question yet (a New Chat that was never used, or an empty shell from an earlier
  // version) are not history. Hide them once the search has said they have no title or preview.
  if (results) {
    items = items.filter(
      (item) =>
        item.session_id === state.sessionId ||
        !results.has(item.session_id) ||
        item.title ||
        item.preview ||
        results.get(item.session_id)?.title,
    );
  }
  // The open chat is listed once it has a question, even before the store has seen it or in local mode.
  if (state.conversationTitle && !items.some((item) => item.session_id === state.sessionId)) {
    const matchesTitle = !query || state.conversationTitle.toLowerCase().includes(lowered);
    if (matchesTitle) {
      items.unshift({ session_id: state.sessionId, title: state.conversationTitle, last_activity_time: new Date().toISOString() });
    }
  }
  const timeOf = (item) =>
    item.last_activity_time || item.create_time || (item.session_id === state.sessionId ? new Date().toISOString() : "");
  items.sort((a, b) => new Date(timeOf(b) || 0) - new Date(timeOf(a) || 0));

  elements.sessionList.replaceChildren();
  if (!items.length) {
    if (query && !results) stateMessage(elements.sessionList, "Searching…", "loading");
    else if (!state.sessionsLoaded && !query) stateMessage(elements.sessionList, "Loading chats…", "loading");
    else stateMessage(elements.sessionList, query ? "No chats match your search." : "No chats yet. Send a message to start one.");
    return;
  }

  const groups = new Map(SESSION_GROUPS.map((name) => [name, []]));
  for (const item of items) groups.get(sessionGroup(timeOf(item))).push(item);
  for (const [name, group] of groups) {
    if (!group.length) continue;
    elements.sessionList.append(el("div", "session-group-label", name));
    for (const item of group) elements.sessionList.append(sessionRow(item));
  }
}

function sessionRow(item) {
  const current = item.session_id === state.sessionId;
  const canOpen = !current && state.sessionsManaged;
  const row = document.createElement(canOpen ? "button" : "div");
  row.className = `session-item${current ? " current" : ""}${canOpen ? " session-open-button" : ""}`;
  if (canOpen) {
    row.type = "button";
    row.disabled = state.busy;
    row.addEventListener("click", () => openSession(item.session_id));
  }
  if (current) row.setAttribute("aria-current", "true");
  const titleText = String(item.title || "").trim() || (current ? state.conversationTitle || "New chat" : "Untitled chat");
  const title = el("span", "session-item-title", titleText);
  // Second line: the matching transcript excerpt while searching, otherwise a short preview of the
  // latest reply. The open chat previews the reply on screen, since the server may not have it yet.
  const livePreview = current ? state.lastAssistantText.replace(/\s+/g, " ").trim().slice(0, 140) : "";
  const preview = state.sessionFilter.trim() && item.snippet ? item.snippet : item.preview || livePreview;
  const meta = el(
    "span",
    "session-item-meta",
    preview || relativeTime(item.last_activity_time || item.create_time) || "No replies yet",
  );
  row.append(title, meta);
  row.title = titleText;
  return row;
}

function renderSessionTranscript(items) {
  state.draft = null;
  state.draftText = "";
  state.lastAssistantText = "";
  state.lastAssistantBubble = null;
  elements.chatLog.replaceChildren(elements.emptyState);
  elements.emptyState.hidden = false;
  let titled = false;

  for (const item of items) {
    const data = item?.data || {};
    const storedRole = String(data.role || data.type || "").toLowerCase();
    const content = extractText(data.content ?? (Array.isArray(data) ? data : ""));
    const reasoning = extractReasoning(data) || extractReasoning(data.content);
    if (Array.isArray(data.tool_calls) && data.tool_calls.length) appendToolCalls(data.tool_calls, "done");
    if (normalizeRole(data) === "tool") {
      completeToolStep(data);
      continue;
    }
    if (!content && !reasoning) continue;
    if (storedRole === "human_decision") {
      appendMessage("system", content, "Human decision");
      continue;
    }
    const role = normalizeRole(data);
    if (role === "user" && !titled) {
      setConversationTitle(content);
      titled = true;
    }
    if (role === "assistant") state.lastAssistantText = content;
    const message = appendMessage(
      role,
      content,
      role === "user" ? "You" : role === "assistant" ? "Agent" : "System",
    );
    if (role === "assistant") renderReasoning(message.text, reasoning);
  }
  if (!titled) setConversationTitle("");
}

// ---- Memory tab ----------------------------------------------------------------------

const memoryState = { query: "", searchTimer: null };

function prettyDate(value) {
  if (!value) return "";
  const d = new Date(value);
  if (Number.isNaN(d.getTime())) return "";
  return d.toLocaleDateString([], { year: "numeric", month: "short", day: "numeric" });
}

function prettyDateTime(value) {
  if (!value) return "";
  const d = new Date(value);
  if (Number.isNaN(d.getTime())) return "";
  return d.toLocaleString([], { year: "numeric", month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
}

// Store name = the trailing segment of "memory-stores/<name>"; resource = the full path.
function memoryStoreName() {
  const store = state.config?.memory.store || "";
  const parts = store.split("/").filter(Boolean);
  return parts.length ? parts[parts.length - 1] : "Memory store";
}

// Memory is always the signed-in viewer's; the server ignores any other actor.
function currentMemoryActor() {
  return state.config?.memory.actor || "";
}

function memoryMessage(text, kind = "empty") {
  elements.memoryEntries.replaceChildren(el("div", `memory-${kind}`, text));
  elements.memoryCount.textContent = "";
}

function memoryEntriesFrom(payload) {
  return payload?.managed_memory_entries || [];
}

function renderMemoryCards(entries, query) {
  elements.memoryEntries.replaceChildren();
  elements.memoryCount.textContent = entries.length
    ? query
      ? `${entries.length} matching`
      : `${entries.length} ${entries.length === 1 ? "entry" : "entries"}`
    : "";
  if (!entries.length) {
    memoryMessage(query ? "No entries match your search." : "No memory entries for this actor yet.");
    return;
  }
  for (const entry of entries) {
    const card = el("button", "memory-entry");
    card.type = "button";
    const top = el("div", "memory-entry-top");
    top.append(el("span", "memory-entry-path", entry.path || entry.name || "Memory entry"), icon("i-external", "memory-entry-expand icon"));
    const preview = el("p", "memory-entry-preview", extractText(entry.content) || entry.description || "");
    const foot = el("div", "memory-entry-foot");
    foot.append(el("span", "", entry.actor_id || ""), el("span", "", prettyDate(entry.update_time || entry.create_time)));
    card.append(top, preview, foot);
    card.addEventListener("click", () => openMemoryModal(entry));
    elements.memoryEntries.append(card);
  }
}

async function loadMemory() {
  if (!state.config?.memory.enabled) {
    memoryMessage("Connect a Memory Store to browse entries: agentbricks memory bind <store-name>");
    return;
  }
  const query = memoryState.query.trim();
  const actor = currentMemoryActor();
  memoryMessage(query ? "Searching…" : "Loading memory…", "loading");
  try {
    let entries;
    if (query) {
      const response = await fetch(demoUrl("/api/demo/memory/search"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, limit: 50 }),
      });
      entries = memoryEntriesFrom(await jsonResponse(response));
    } else {
      const response = await fetch(demoUrl("/api/demo/memory/entries"), { cache: "no-store" });
      entries = memoryEntriesFrom(await jsonResponse(response));
    }
    renderMemoryCards(entries, query);
    addEvent(query ? "memory.entries.search" : "memory.entries.list", {
      count: entries.length,
      actor,
      query: query || undefined,
    });
  } catch (error) {
    memoryMessage(error instanceof Error ? error.message : String(error), "error");
    addEvent("memory.error", { message: String(error) });
  }
}

function openMemoryModal(entry) {
  elements.memoryModalTitle.textContent = entry.path || entry.name || "Memory entry";
  elements.memoryModalBody.textContent = extractText(entry.content) || entry.description || "(no content)";
  elements.memoryModalFoot.textContent = [entry.actor_id, prettyDateTime(entry.update_time || entry.create_time)]
    .filter(Boolean)
    .join(" · ");
  elements.memoryModal.hidden = false;
}

function closeMemoryModal() {
  elements.memoryModal.hidden = true;
}

// ---- Tools tab -----------------------------------------------------------------------

function toolsSection(title) {
  elements.toolsBody.append(el("h3", "tools-heading", title));
}

function toolRow(badge, name, detail) {
  const row = el("div", "tool-row");
  if (badge) row.append(el("span", "tool-badge", badge));
  row.append(el("span", "tool-name", name));
  if (detail) row.append(el("span", "tool-detail", detail));
  return row;
}

// Render /api/demo/tools into the Tools pane and the sidebar status. MCP servers from agent/mcps.py
// turn the status green; the sample Python tools do not count.
function renderTools(payload) {
  const connected = payload?.connected || [];
  const local = payload?.local || [];
  const errors = payload?.errors || [];
  elements.toolsMode.textContent = `${connected.length ? `${connected.length} connected` : "None connected"} · ${local.length} in code`;
  setCapability(
    "tools",
    connected.length ? true : "degraded",
    connected.length
      ? `${connected.length} MCP server${connected.length === 1 ? "" : "s"} configured in agent/mcps.py.`
      : "No MCP servers are configured in agent/mcps.py.",
  );

  elements.toolsBody.replaceChildren();
  for (const error of errors) elements.toolsBody.append(el("div", "state-error", error.message));

  toolsSection("MCP servers");
  if (!connected.length) elements.toolsBody.append(el("div", "tools-empty", "No MCP servers configured in agent/mcps.py."));
  for (const tool of connected) elements.toolsBody.append(toolRow(tool.label, tool.id, tool.source));

  toolsSection("Defined in code");
  if (!local.length) elements.toolsBody.append(el("div", "tools-empty", "No Python tools in CODE_TOOLS (agent/agent.py)."));
  for (const tool of local) elements.toolsBody.append(toolRow(null, tool.name, tool.description));

}

async function loadTools() {
  try {
    const response = await fetch(demoUrl("/api/demo/tools"), { cache: "no-store" });
    const payload = await jsonResponse(response);
    renderTools(payload);
    addEvent("tools.list", {
      connected: payload.connected.length,
      local: payload.local.length,
      errors: payload.errors,
    });
  } catch (error) {
    elements.toolsMode.textContent = "Unavailable";
    setCapability("tools", false, "The tools list could not be loaded.");
    stateMessage(elements.toolsBody, error instanceof Error ? error.message : String(error), "error");
    addEvent("tools.error", { message: String(error) });
  }
}

// ---- Sidebar and layout ----------------------------------------------------------------

function selectTab(tab) {
  state.tab = tab;
  for (const button of elements.tabs) {
    const active = button.dataset.tab === tab;
    button.classList.toggle("active", active);
    button.setAttribute("aria-selected", String(active));
  }
  for (const [name, panel] of Object.entries(elements.panels)) panel.hidden = name !== tab;
  if (tab === "memory") {
    elements.memoryActor.value = currentMemoryActor();
    void loadMemory();
  }
  if (tab === "tools") void loadTools();
}

function setSidebarCollapsed(collapsed) {
  elements.app.classList.toggle("sidebar-collapsed", collapsed);
  const label = collapsed ? "Expand sidebar" : "Collapse sidebar";
  elements.collapseSidebar.setAttribute("aria-label", label);
  elements.collapseSidebar.title = label;
  elements.collapseSidebar.setAttribute("aria-expanded", String(!collapsed));
  localStorage.setItem(SIDEBAR_STORAGE_KEY, String(collapsed));
}

function setActivityOpen(open) {
  elements.activity.hidden = !open;
  elements.app.classList.toggle("activity-open", open);
  elements.toggleActivity.setAttribute("aria-pressed", String(open));
}

// ---- Models -----------------------------------------------------------------------------

function renderModels(models) {
  const available = models?.available?.length ? models.available : [models?.default].filter(Boolean);
  state.model = available.includes(state.model) ? state.model : models?.default || available[0] || "";
  elements.modelSelect.replaceChildren();
  for (const name of available) {
    const option = document.createElement("option");
    option.value = name;
    option.textContent = name === models?.default ? `${name} (project default)` : name;
    option.selected = name === state.model;
    elements.modelSelect.append(option);
  }
  // A single choice is informational, not a decision to make.
  elements.modelSelect.disabled = state.busy || available.length <= 1;
}

async function loadModels() {
  const response = await fetch(demoUrl("/api/demo/models"), { cache: "no-store" });
  renderModels(await jsonResponse(response));
}

// ---- Config and sending ----------------------------------------------------------------

async function loadConfig() {
  const response = await fetch(demoUrl("/api/ui/config"), { cache: "no-store" });
  const config = await jsonResponse(response);
  state.config = config;
  state.instanceId = config.instance_id;
  renderModels(config.models);
  void loadModels().catch((error) => addEvent("models.error", { message: String(error) }));
  setViewer(config.viewer);
  elements.memoryActor.value = currentMemoryActor();
  elements.sessionMode.textContent = config.session.mode;
  elements.memoryMode.textContent = config.memory.enabled ? `Managed · ${config.memory.actor}` : "Not connected";
  setCapability(
    "sessions",
    config.session.managed ? true : config.session.history ? "degraded" : false,
    config.session.managed
      ? `Connected to Session Store "${config.session.store}" for actor ${config.session.actor}. Chats are durable and shared across this user's browser sessions.`
      : "Chats are kept in this process and reset when the app restarts.",
    config.session.managed ? null : "agentbricks sessions bind <store-name>",
  );
  setCapability(
    "memory",
    config.memory.enabled,
    config.memory.enabled
      ? `Connected to ${config.memory.store} for actor ${config.memory.actor}.`
      : "No long-term memory is connected.",
    config.memory.enabled ? null : "agentbricks memory bind <store-name>",
  );
  elements.tracingMode.textContent = config.tracing?.enabled ? "Connected" : "Not configured";
  setCapability(
    "tracing",
    config.tracing?.enabled ? true : "degraded",
    config.tracing?.enabled
      ? "Every run is traced to an MLflow experiment."
      : "Tracing is off. Set an MLflow destination and experiment to record traces.",
    config.tracing?.enabled ? null : "agentbricks tracing bind --experiment-name <path>",
    config.tracing?.enabled && config.tracing?.url ? { href: config.tracing.url, label: "View traces in MLflow" } : null,
  );
  elements.newSession.disabled = state.busy;
  addEvent("runtime.config", config);
  void refreshSessionView({ hydrateChat: true });
  // The memory pane refreshes on open; refresh it now if it is showing.
  if (state.tab === "memory") {
    elements.memoryActor.value = currentMemoryActor();
    void loadMemory();
  }
  // Reload the Tools pane (MCP servers from agent/mcps.py plus the Python tools in agent/tools).
  void loadTools();
  return config;
}

async function sendText(text, mode = state.mode) {
  const content = text.trim();
  if (!content || state.busy) return "";
  if (!state.conversationTitle) setConversationTitle(content);
  state.lastAssistantBubble = null;
  appendMessage("user", content, "You");
  setBusy(true, mode === "background" ? "Starting background run" : mode === "streaming" ? "Streaming" : "Running");
  // The agent can take a while to produce its first output (graph setup, tool discovery, first model call).
  // Say so in the transcript until the first delta, message or interrupt arrives.
  if (mode !== "background") {
    showProgress("Connecting to agent…");
    scheduleThinking();
  }
  try {
    // The chat enters the history with its first question, not when the page or chat is opened.
    if (state.config?.session.managed) await ensureManagedSession();
    await dispatch({ messages: [{ role: "user", content }] }, mode);
    await refreshSessionView();
    return state.lastAssistantText;
  } catch (error) {
    finishDraft();
    appendError(error);
    throw error;
  } finally {
    setBusy(false);
  }
}

async function resume(decision) {
  if (state.busy) return;
  if (!state.pendingInterrupt && !state.config?.session.durable) {
    appendError(new Error("No paused run is loaded for the current routing session."));
    return;
  }
  const payload =
    decision === "approve"
      ? { resume: { decisions: [{ type: "approve" }] } }
      : { resume: { decisions: [{ type: "reject", message: "Rejected from the Agent Bricks demo UI." }] } };
  appendMessage("system", decision === "approve" ? "Approved pending tool call." : "Rejected pending tool call.", "Human decision");
  setBusy(true, "Resuming");
  try {
    await dispatch(payload, "streaming");
    await refreshSessionView();
  } catch (error) {
    appendError(error);
  } finally {
    setBusy(false);
  }
}

function clearChat({ recordEvent = true } = {}) {
  state.pendingInterrupt = null;
  state.draft = null;
  state.draftText = "";
  state.lastAssistantText = "";
  state.lastAssistantBubble = null;
  elements.approvalPanel.hidden = true;
  elements.chatLog.replaceChildren(elements.emptyState);
  elements.emptyState.hidden = false;
  setConversationTitle("");
  elements.promptInput.focus();
  if (recordEvent) addEvent("chat.cleared", { session_id: state.sessionId });
}

async function createNewSession() {
  if (state.busy) return;
  setBusy(true, "Creating chat");
  try {
    const previousSessionId = ensureSessionId();
    setSessionId(newSessionId());
    clearChat({ recordEvent: false });
    state.documents = [];
    renderDocuments();
    addEvent("session.new", { session_id: state.sessionId, previous_session_id: previousSessionId });
    await refreshSessionView({ hydrateChat: true });
  } catch (error) {
    appendError(error);
  } finally {
    setBusy(false);
  }
}

async function openSession(sessionId) {
  if (state.busy || !sessionId || sessionId === state.sessionId) return;
  setBusy(true, "Opening chat");
  try {
    const response = await fetch(demoUrl(`/api/demo/sessions/${encodeURIComponent(sessionId)}/open`), {
      method: "POST",
      credentials: "same-origin",
      headers: routingHeaders(),
    });
    const result = await jsonResponse(response);
    setSessionId(sessionId);
    clearChat({ recordEvent: false });
    state.documents = [];
    renderDocuments();
    addEvent("session.open", result);
    void refreshDocuments();
    await refreshSessionView({ hydrateChat: true });
  } catch (error) {
    appendError(error);
  } finally {
    setBusy(false);
  }
}

async function loadConfigSafely() {
  try {
    await loadConfig();
  } catch (error) {
    appendError(error);
    elements.sessionMode.textContent = "Unavailable";
    elements.memoryMode.textContent = "Unavailable";
    elements.tracingMode.textContent = "Unavailable";
    // The Tools status doesn't depend on the runtime config, so load it even when config fails.
    void loadTools();
  }
}

// ---- Chat documents -------------------------------------------------------------------

// Parsed text stays on the server, in the chat's memory. The browser only tracks chips: name, size,
// and whether the parse is still running.

function documentDetail(doc) {
  if (doc.status === "parsing") return "Reading…";
  if (doc.status === "error") return doc.error || "Could not read this file.";
  const parts = [];
  if (doc.pages) parts.push(`${doc.pages} page${doc.pages === 1 ? "" : "s"}`);
  if (typeof doc.characters === "number") parts.push(`${doc.characters.toLocaleString()} characters`);
  return parts.join(" · ") || "Ready";
}

function documentChip(doc) {
  const chip = el("div", `document-chip${doc.status === "error" ? " is-error" : ""}`);
  chip.title = doc.status === "error" ? documentDetail(doc) : doc.name;
  chip.append(el("span", "document-chip-name", doc.name), el("span", "document-chip-detail", documentDetail(doc)));
  const remove = el("button", "document-chip-remove", "×");
  remove.type = "button";
  remove.disabled = doc.status === "parsing";
  remove.setAttribute("aria-label", `Remove ${doc.name}`);
  remove.addEventListener("click", () => removeDocument(doc.id));
  chip.append(remove);
  return chip;
}

function renderDocuments() {
  elements.documentList.replaceChildren(...state.documents.map(documentChip));
  elements.documentList.hidden = state.documents.length === 0;
}

function replaceDocument(id, next) {
  state.documents = state.documents.map((doc) => (doc.id === id ? next : doc));
  renderDocuments();
}

async function refreshDocuments() {
  const sessionId = ensureSessionId();
  try {
    const payload = await jsonResponse(
      await fetch(demoUrl("/api/demo/documents"), { cache: "no-store", headers: routingHeaders() }),
    );
    if (sessionId !== state.sessionId) return;
    // Keep chips whose upload is still running; the server does not know about them yet.
    const parsing = state.documents.filter((doc) => doc.status === "parsing");
    state.documents = [...(payload.documents || []).map((doc) => ({ ...doc, status: "ready" })), ...parsing];
    renderDocuments();
  } catch (error) {
    appendError(error);
  }
}

async function uploadOne(file, pending, sessionId) {
  const form = new FormData();
  form.append("file", file, file.name);
  try {
    const response = await fetch(demoUrl("/api/demo/documents"), {
      method: "POST",
      headers: routingHeaders(),
      body: form,
    });
    const doc = await jsonResponse(response);
    if (sessionId === state.sessionId) replaceDocument(pending.id, { ...doc, status: "ready" });
  } catch (error) {
    if (sessionId === state.sessionId) {
      replaceDocument(pending.id, { ...pending, status: "error", error: errorMessage(error) });
    }
  }
}

async function uploadDocuments(files) {
  const sessionId = ensureSessionId();
  const pending = files.map((file) => ({ id: `pending-${newSessionId()}`, name: file.name, status: "parsing" }));
  state.documents = [...state.documents, ...pending];
  renderDocuments();
  await Promise.all(files.map((file, index) => uploadOne(file, pending[index], sessionId)));
}

async function removeDocument(id) {
  const doc = state.documents.find((item) => item.id === id);
  if (!doc || doc.status === "parsing") return;
  // Failed uploads only exist in the browser; ready documents also need to leave the server's memory.
  if (doc.status === "ready") {
    try {
      const response = await fetch(demoUrl(`/api/demo/documents/${encodeURIComponent(id)}`), {
        method: "DELETE",
        headers: routingHeaders(),
      });
      // 404 means the server already dropped it (for example after a restart), so the chip can go.
      if (response.status !== 404) await jsonResponse(response);
    } catch (error) {
      appendError(error);
      return;
    }
  }
  state.documents = state.documents.filter((item) => item.id !== id);
  renderDocuments();
}

// ---- Event wiring --------------------------------------------------------------------

elements.composer.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = elements.promptInput.value;
  if (!text.trim()) return;
  elements.promptInput.value = "";
  elements.promptInput.style.height = "auto";
  updateSendState();
  try {
    await sendText(text);
  } catch {
    elements.promptInput.value = text;
    updateSendState();
  }
});

elements.promptInput.addEventListener("input", () => {
  elements.promptInput.style.height = "auto";
  elements.promptInput.style.height = `${Math.min(elements.promptInput.scrollHeight, 180)}px`;
  updateSendState();
});

elements.promptInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    elements.composer.requestSubmit();
  }
});

elements.modelSelect.addEventListener("change", () => {
  state.model = elements.modelSelect.value;
  addEvent("model.selected", { model: state.model });
});

document.querySelectorAll("[data-prompt]").forEach((button) => {
  button.addEventListener("click", () => {
    elements.promptInput.value = button.dataset.prompt;
    elements.promptInput.dispatchEvent(new Event("input"));
    elements.promptInput.focus();
  });
});

elements.copySession.addEventListener("click", async () => {
  await navigator.clipboard.writeText(ensureSessionId());
  const label = elements.copySession.querySelector("span");
  label.textContent = "Copied";
  setTimeout(() => {
    label.textContent = "Copy";
  }, 1200);
});

elements.newSession.addEventListener("click", createNewSession);
elements.refreshConfig.addEventListener("click", () => loadConfigSafely());

elements.collapseSidebar.addEventListener("click", () =>
  setSidebarCollapsed(!elements.app.classList.contains("sidebar-collapsed")),
);

// In the compact rail, choosing a section opens the full sidebar on it.
elements.tabs.forEach((button) => {
  button.addEventListener("click", () => {
    if (elements.app.classList.contains("sidebar-collapsed")) setSidebarCollapsed(false);
    selectTab(button.dataset.tab);
  });
});

elements.statusChips.forEach((chip) => {
  chip.addEventListener("click", () => {
    state.capability = state.capability === chip.dataset.cap ? null : chip.dataset.cap;
    renderStatusDetail();
  });
});

elements.sessionSearch.addEventListener("input", () => {
  state.sessionFilter = elements.sessionSearch.value;
  renderSessionList();
  window.clearTimeout(state.sessionSearchTimer);
  state.sessionSearchTimer = window.setTimeout(() => void refreshSessions(), SESSION_SEARCH_DEBOUNCE_MS);
});

// Memory tab controls.
elements.memoryRefresh.addEventListener("click", () => loadMemory());
elements.memorySearch.addEventListener("input", () => {
  memoryState.query = elements.memorySearch.value;
  window.clearTimeout(memoryState.searchTimer);
  memoryState.searchTimer = window.setTimeout(() => void loadMemory(), 300);
});

// Tools tab controls.
elements.toolsRefresh.addEventListener("click", () => loadTools());

// Memory modal: close on ×, backdrop click, or Escape.
elements.memoryModalClose.addEventListener("click", closeMemoryModal);
elements.memoryModal.addEventListener("click", (event) => {
  if (event.target === elements.memoryModal) closeMemoryModal();
});

// Activity drawer.
elements.toggleActivity.addEventListener("click", () => setActivityOpen(elements.activity.hidden));
elements.closeActivity.addEventListener("click", () => setActivityOpen(false));
elements.clearEvents.addEventListener("click", () => {
  state.events = [];
  state.selectedEventId = null;
  renderEvents();
});
elements.eventFilters.querySelectorAll(".event-filter").forEach((pill) => {
  pill.addEventListener("click", () => {
    state.eventFilter = pill.dataset.filter;
    elements.eventFilters
      .querySelectorAll(".event-filter")
      .forEach((item) => item.classList.toggle("active", item === pill));
    renderEvents();
  });
});
elements.copyEventDetail.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(elements.eventDetailJson.textContent || "");
  } catch {
    /* clipboard may be unavailable */
  }
});

document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  if (!elements.memoryModal.hidden) closeMemoryModal();
  else if (!elements.activity.hidden && window.matchMedia("(max-width: 1180px)").matches) setActivityOpen(false);
});

elements.attachDocument.addEventListener("click", () => elements.documentInput.click());
elements.documentInput.addEventListener("change", () => {
  const files = [...elements.documentInput.files];
  elements.documentInput.value = "";
  if (files.length) void uploadDocuments(files);
});

function carriesFiles(event) {
  return [...(event.dataTransfer?.types || [])].includes("Files");
}

elements.composerDock.addEventListener("dragenter", (event) => {
  if (!carriesFiles(event)) return;
  event.preventDefault();
  elements.composerDock.classList.add("is-dragging");
});
elements.composerDock.addEventListener("dragover", (event) => {
  if (!carriesFiles(event)) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = "copy";
});
elements.composerDock.addEventListener("dragleave", (event) => {
  if (!elements.composerDock.contains(event.relatedTarget)) elements.composerDock.classList.remove("is-dragging");
});
elements.composerDock.addEventListener("drop", (event) => {
  if (!carriesFiles(event)) return;
  event.preventDefault();
  elements.composerDock.classList.remove("is-dragging");
  void uploadDocuments([...event.dataTransfer.files]);
});
// A file dropped anywhere else on the page would make the browser open it and leave the chat.
window.addEventListener("dragover", (event) => {
  if (carriesFiles(event)) event.preventDefault();
});
window.addEventListener("drop", (event) => {
  if (carriesFiles(event)) event.preventDefault();
});

elements.approveAction.addEventListener("click", () => resume("approve"));
elements.rejectAction.addEventListener("click", () => resume("reject"));

// Header subtitle: framework · host (host is only known client-side).
elements.brandSub.textContent = `${AGENT_FRAMEWORK} · ${window.location.host}`;

// Sidebar starts collapsed on narrow screens unless the user chose otherwise.
const storedCollapsed = localStorage.getItem(SIDEBAR_STORAGE_KEY);
setSidebarCollapsed(storedCollapsed === null ? window.matchMedia("(max-width: 900px)").matches : storedCollapsed === "true");
renderEvents();
loadConfigSafely();
void refreshDocuments();
