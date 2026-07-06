const CONFIG_KEY = "jobAgent.llmConfig";
const API_KEY = "jobAgent.llmApiKey";
const SESSION_KEY = "jobAgent.sessionId";

const state = {
  busy: false,
  selectedJobs: new Set(),
  selectedSessions: new Set(),
  sessions: [],
  sessionId: localStorage.getItem(SESSION_KEY) || "",
  sessionSelectMode: false,
  sessionsExpanded: false,
  progressTimer: null,
  globalLlmConfig: {},
  preflight: {
    ready: false,
    has_resume: false,
    zhilian_logged_in: false,
    missing: [],
    message: "",
  },
  loginPollTimer: null,
  applicationPollTimer: null,
  automationSettingsDirty: false,
  pausingRun: false,
  workflow: {
    resume: false,
    requirements: false,
    screening: false,
    application: false,
  },
};

const els = {
  apiDot: document.querySelector("#apiDot"),
  apiStatus: document.querySelector("#apiStatus"),
  modelBadge: document.querySelector("#modelBadge"),
  messageList: document.querySelector("#messageList"),
  chatForm: document.querySelector("#chatForm"),
  agentMessage: document.querySelector("#agentMessage"),
  agentChat: document.querySelector("#agentChat"),
  pauseRun: document.querySelector("#pauseRun"),
  resumePdf: document.querySelector("#resumePdf"),
  resumeStatus: document.querySelector("#resumeStatus"),
  resumeSkills: document.querySelector("#resumeSkills"),
  applicationTotal: document.querySelector("#applicationTotal"),
  applicationHistory: document.querySelector("#applicationHistory"),
  automationDot: document.querySelector("#automationDot"),
  automationStatus: document.querySelector("#automationStatus"),
  automationMeta: document.querySelector("#automationMeta"),
  applicationAttempted: document.querySelector("#applicationAttempted"),
  applicationQueued: document.querySelector("#applicationQueued"),
  applicationSalaryRange: document.querySelector("#applicationSalaryRange"),
  applicationBreakdown: document.querySelector("#applicationBreakdown"),
  automationSettingsForm: document.querySelector("#automationSettingsForm"),
  automationBatchSize: document.querySelector("#automationBatchSize"),
  automationCooldownMinutes: document.querySelector("#automationCooldownMinutes"),
  automationSettingsSave: document.querySelector("#automationSettingsSave"),
  automationSettingsStatus: document.querySelector("#automationSettingsStatus"),
  newSession: document.querySelector("#newSession"),
  sessionList: document.querySelector("#sessionList"),
  toggleSessionSelect: document.querySelector("#toggleSessionSelect"),
  toggleSelectAllSessions: document.querySelector("#toggleSelectAllSessions"),
  deleteSelectedSessions: document.querySelector("#deleteSelectedSessions"),
  toggleSessionsExpanded: document.querySelector("#toggleSessionsExpanded"),
  zhilianLoginButton: document.querySelector("#zhilianLoginButton"),
  zhilianLoginDot: document.querySelector("#zhilianLoginDot"),
  zhilianLoginText: document.querySelector("#zhilianLoginText"),
  composerGate: document.querySelector("#composerGate"),
  workflowItems: [...document.querySelectorAll("[data-workflow-step]")],
  workflowProgress: document.querySelector(".workflow-heading > span"),
};

function getLlmConfig() {
  let saved = {};
  try {
    saved = JSON.parse(localStorage.getItem(CONFIG_KEY) || "{}");
  } catch {
    saved = {};
  }
  return {
    enabled: Boolean(saved.enabled),
    provider: saved.provider || "offline",
    base_url: saved.base_url || "",
    model: saved.model || "",
    api_key: sessionStorage.getItem(API_KEY) || "",
  };
}

function refreshModelBadge() {
  const config = getLlmConfig();
  const runtime = effectiveLlmConfig(config);
  els.modelBadge.textContent = isLlmConfigured(config) ? runtime.model : "需要配置";
  els.modelBadge.title = isLlmConfigured(config) ? `${runtime.provider} / ${runtime.model}` : "请先配置可用的 LLM";
}

function isLlmConfigured(config = getLlmConfig()) {
  const runtime = effectiveLlmConfig(config);
  return Boolean(
    runtime.enabled && runtime.base_url && runtime.model &&
    (runtime.provider === "ollama" || runtime.api_key || runtime.api_key_set)
  );
}

function effectiveLlmConfig(config = getLlmConfig()) {
  return {
    enabled: config.enabled || state.globalLlmConfig.enabled,
    provider: config.provider !== "offline" ? config.provider : state.globalLlmConfig.provider,
    base_url: config.base_url || state.globalLlmConfig.base_url,
    model: config.model || state.globalLlmConfig.model,
    api_key: config.api_key || "",
    api_key_set: Boolean(state.globalLlmConfig.api_key_set),
  };
}

function requestLlmConfig() {
  const config = getLlmConfig();
  const runtime = effectiveLlmConfig(config);
  if (runtime.provider !== "ollama" && !runtime.api_key && runtime.api_key_set) return null;
  return runtime;
}

function setBusy(busy) {
  state.busy = busy;
  els.agentChat.disabled = busy;
  els.resumePdf.disabled = busy;
  els.newSession.disabled = busy;
  els.zhilianLoginButton.disabled = busy;
  els.toggleSessionSelect.disabled = busy;
  els.toggleSelectAllSessions.disabled = busy || !state.sessionSelectMode || !state.sessions.length;
  els.deleteSelectedSessions.disabled = busy || !state.selectedSessions.size;
  els.agentChat.textContent = busy ? "处理中" : "发送";
  updatePauseButton();
}

function updatePauseButton(applicationStatus = null) {
  if (!els.pauseRun) return;
  const status = applicationStatus || state.lastApplicationStatus || {};
  const automation = status.automation || {};
  const activeAutomation = ["queued", "running", "cooling"].includes(automation.status || "");
  const show = state.busy || activeAutomation || state.pausingRun;
  els.pauseRun.hidden = !show;
  els.pauseRun.disabled = state.pausingRun;
  els.pauseRun.textContent = state.pausingRun ? "暂停中" : "暂停当前操作";
}

async function postJson(url, data, options = {}) {
  const controller = new AbortController();
  const timeoutMs = options.timeoutMs || 45000;
  const timeoutId = window.setTimeout(() => controller.abort(), timeoutMs);
  let response;
  try {
    response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
      signal: controller.signal,
    });
  } catch (error) {
    if (error.name === "AbortError") {
      throw new Error("请求超时：模型或招聘平台筛选没有及时返回，请检查 LLM 配置或稍后重试。");
    }
    throw error;
  } finally {
    window.clearTimeout(timeoutId);
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail || `请求失败：${response.status}`);
  }
  return response.json();
}

async function postForm(url, formData, options = {}) {
  const controller = new AbortController();
  const timeoutMs = options.timeoutMs || 45000;
  const timeoutId = window.setTimeout(() => controller.abort(), timeoutMs);
  let response;
  try {
    response = await fetch(url, {
      method: "POST",
      body: formData,
      signal: controller.signal,
    });
  } catch (error) {
    if (error.name === "AbortError") {
      throw new Error("请求超时：文件解析没有及时返回，请稍后重试。");
    }
    throw error;
  } finally {
    window.clearTimeout(timeoutId);
  }
  if (!response.ok) throw new Error(await response.text() || `请求失败：${response.status}`);
  return response.json();
}

async function loadGlobalLlmConfig() {
  try {
    const response = await fetch("/llm/config");
    if (!response.ok) return;
    state.globalLlmConfig = await response.json();
    refreshModelBadge();
  } catch {
    state.globalLlmConfig = {};
  }
}

async function loadSessions() {
  try {
    const response = await fetch("/agent/sessions");
    if (!response.ok) throw new Error("无法读取会话列表。");
    const data = await response.json();
    state.sessions = data.sessions || [];
    if (!state.sessions.length) {
      await createSession({ silent: true });
      return;
    }
    if (!state.sessionId || !state.sessions.some((session) => session.session_id === state.sessionId)) {
      state.sessionId = state.sessions[0].session_id;
      localStorage.setItem(SESSION_KEY, state.sessionId);
    }
    renderSessions();
  } catch (error) {
    appendNotice(error.message || "无法读取会话列表。", "error");
  }
}

async function refreshSessions() {
  try {
    const response = await fetch("/agent/sessions");
    if (!response.ok) return;
    const data = await response.json();
    state.sessions = data.sessions || [];
    renderSessions();
  } catch {
    // Session list can be refreshed on the next interaction.
  }
}

async function createSession({ silent = false } = {}) {
  const response = await fetch("/agent/sessions", { method: "POST" });
  if (!response.ok) throw new Error("新建会话失败。");
  const session = await response.json();
  state.sessionId = session.session_id;
  state.automationSettingsDirty = false;
  localStorage.setItem(SESSION_KEY, state.sessionId);
  await refreshSessions();
  await loadSession();
  await loadPreflight();
}

function renderSessions() {
  if (!els.sessionList) return;
  const sessionIds = new Set(state.sessions.map((session) => session.session_id));
  state.selectedSessions = new Set([...state.selectedSessions].filter((sessionId) => sessionIds.has(sessionId)));
  if (!state.sessions.length) {
    els.sessionList.innerHTML = `<p class="session-empty">暂无会话</p>`;
    els.toggleSessionsExpanded.hidden = true;
    els.toggleSelectAllSessions.hidden = true;
    els.deleteSelectedSessions.disabled = true;
    return;
  }
  const visibleSessions = state.sessionsExpanded ? state.sessions : state.sessions.slice(0, 5);
  els.sessionList.innerHTML = visibleSessions.map((session) => {
    const active = session.session_id === state.sessionId;
    const title = session.alias || session.title || "未命名会话";
    const meta = session.resume_name || session.last_message || "新会话";
    const loggedIn = Boolean(session.zhilian_login?.logged_in);
    const selected = state.selectedSessions.has(session.session_id);
    return `
      <div class="session-row ${active ? "active" : ""} ${state.sessionSelectMode ? "selecting" : ""}" data-session-id="${escapeHtml(session.session_id)}">
        ${state.sessionSelectMode ? `
          <label class="session-check" title="选择会话">
            <input type="checkbox" data-session-check="${escapeHtml(session.session_id)}" ${selected ? "checked" : ""} aria-label="选择 ${escapeHtml(title)}" />
          </label>
        ` : ""}
        <button class="session-open" type="button" data-session-open="${escapeHtml(session.session_id)}" title="${escapeHtml(title)}">
          <span class="login-dot ${loggedIn ? "online" : "offline"}" aria-hidden="true"></span>
          <span><strong>${escapeHtml(title)}</strong><small>${escapeHtml(meta)}</small></span>
        </button>
        <button class="session-action" type="button" data-session-rename="${escapeHtml(session.session_id)}" title="设置别名" aria-label="设置会话别名">✎</button>
        <button class="session-action danger" type="button" data-session-delete="${escapeHtml(session.session_id)}" title="删除会话" aria-label="删除会话">×</button>
      </div>
    `;
  }).join("");
  const hiddenCount = Math.max(0, state.sessions.length - 5);
  els.toggleSessionsExpanded.hidden = hiddenCount <= 0;
  els.toggleSessionsExpanded.textContent = state.sessionsExpanded ? "收起会话" : `展开其余 ${hiddenCount} 个`;
  els.toggleSessionSelect.textContent = state.sessionSelectMode ? "取消" : "选择";
  const allSelected = state.sessions.length > 0 && state.selectedSessions.size === state.sessions.length;
  els.toggleSelectAllSessions.hidden = !state.sessionSelectMode;
  els.toggleSelectAllSessions.textContent = allSelected ? "全不选" : "全选";
  els.toggleSelectAllSessions.disabled = state.busy || !state.sessions.length;
  els.deleteSelectedSessions.textContent = state.selectedSessions.size ? `删除 ${state.selectedSessions.size}` : "删除";
  els.deleteSelectedSessions.disabled = state.busy || !state.selectedSessions.size;
}

async function switchSession(sessionId) {
  if (!sessionId || sessionId === state.sessionId || state.busy) return;
  state.sessionId = sessionId;
  state.automationSettingsDirty = false;
  localStorage.setItem(SESSION_KEY, sessionId);
  renderSessions();
  await loadSession();
  await loadPreflight();
}

function toggleSessionSelected(sessionId, selected) {
  if (selected) state.selectedSessions.add(sessionId);
  else state.selectedSessions.delete(sessionId);
  renderSessions();
}

function toggleAllSessionsSelected() {
  if (!state.sessionSelectMode) return;
  const allSelected = state.sessions.length > 0 && state.selectedSessions.size === state.sessions.length;
  state.selectedSessions = allSelected
    ? new Set()
    : new Set(state.sessions.map((session) => session.session_id));
  renderSessions();
}

async function renameSession(sessionId) {
  const current = state.sessions.find((session) => session.session_id === sessionId);
  const alias = window.prompt("设置会话别名", current?.alias || current?.title || "");
  if (alias === null) return;
  const response = await fetch(`/agent/session/${encodeURIComponent(sessionId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ alias }),
  });
  if (!response.ok) {
    appendNotice("设置会话别名失败。", "error");
    return;
  }
  await refreshSessions();
}

async function deleteSession(sessionId) {
  const current = state.sessions.find((session) => session.session_id === sessionId);
  const title = current?.alias || current?.title || "这个会话";
  if (!window.confirm(`删除「${title}」？此操作会删除该会话的历史记录。`)) return;
  const response = await fetch(`/agent/session/${encodeURIComponent(sessionId)}`, { method: "DELETE" });
  if (!response.ok) {
    appendNotice("删除会话失败。", "error");
    return;
  }
  state.sessions = state.sessions.filter((session) => session.session_id !== sessionId);
  if (state.sessionId === sessionId) {
    const nextSession = state.sessions[0];
    if (nextSession) {
      state.sessionId = nextSession.session_id;
      localStorage.setItem(SESSION_KEY, state.sessionId);
      await loadSession();
      await loadPreflight();
    } else {
      await createSession({ silent: true });
      return;
    }
  }
  renderSessions();
}

async function deleteSelectedSessions() {
  if (!state.selectedSessions.size || state.busy) return;
  const count = state.selectedSessions.size;
  if (!window.confirm(`删除选中的 ${count} 个会话？此操作会删除这些会话的历史记录。`)) return;
  const sessionIds = [...state.selectedSessions];
  const response = await fetch("/agent/sessions/delete", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_ids: sessionIds }),
  });
  if (!response.ok) {
    appendNotice("批量删除会话失败。", "error");
    return;
  }
  state.selectedSessions.clear();
  state.sessionSelectMode = false;
  await refreshSessions();
  if (!state.sessions.some((session) => session.session_id === state.sessionId)) {
    const nextSession = state.sessions[0];
    if (nextSession) {
      state.sessionId = nextSession.session_id;
      localStorage.setItem(SESSION_KEY, state.sessionId);
      await loadSession();
      await loadPreflight();
    } else {
      await createSession({ silent: true });
    }
  }
  renderSessions();
}

function appendUserMessage(text) {
  els.messageList.insertAdjacentHTML("beforeend", `
    <article class="message user-message">
      <div class="message-content"><div class="message-bubble"><p>${escapeHtml(text)}</p></div></div>
      <div class="avatar" aria-hidden="true">我</div>
    </article>
  `);
  scrollToLatest();
}

function currentSession() {
  return state.sessions.find((session) => session.session_id === state.sessionId) || {};
}

function appendAssistantMessageStatic(text, result = {}) {
  const runtime = result.llm_runtime || {};
  const source = runtime.provider && runtime.model ? `${runtime.provider} · ${runtime.model}` : "历史消息";
  const preferences = result.preferences || {};
  const tags = [...(preferences.keywords || []), ...(preferences.cities || [])].slice(0, 8);

  els.messageList.insertAdjacentHTML("beforeend", `
    <article class="message assistant-message">
      <div class="avatar" aria-hidden="true">AI</div>
      <div class="message-content">
        <p class="message-author">智能求职助手 <span>${escapeHtml(source)}</span></p>
        <div class="message-bubble response-copy"><p>${formatMessageHtml(text)}</p></div>
        ${tags.length ? `<div class="preference-tags">${tags.map((tag) => `<span>${escapeHtml(tag)}</span>`).join("")}</div>` : ""}
      </div>
    </article>
  `);
  scrollToLatest();
}

async function appendAssistantMessage(result) {
  removeTyping();
  const runtime = result.llm_runtime || {};
  if (!runtime.active || !result.assistant_message) {
    appendConfigRequired(runtime.fallback ? "模型调用失败，请检查 API Key、地址和模型名称。" : "请先配置可用的 LLM。", true);
    return;
  }
  const source = `${runtime.provider} · ${runtime.model}`;
  const preferences = result.preferences || {};
  const tags = [...(preferences.keywords || []), ...(preferences.cities || [])].slice(0, 8);
  const streamId = `response-${Date.now()}`;

  els.messageList.insertAdjacentHTML("beforeend", `
    <article class="message assistant-message">
      <div class="avatar" aria-hidden="true">AI</div>
      <div class="message-content">
        <p class="message-author">智能求职助手 <span>${escapeHtml(source)}</span></p>
        <div class="message-bubble response-copy"><p id="${streamId}" class="streaming-text" aria-label="Agent 回复"></p><span class="stream-caret" aria-hidden="true"></span></div>
      </div>
    </article>
  `);
  const textNode = document.querySelector(`#${streamId}`);
  await streamText(textNode, result.assistant_message);
  textNode.parentElement.querySelector(".stream-caret")?.remove();
  const messageContent = textNode.closest(".message-content");
  messageContent.insertAdjacentHTML("beforeend", `
    ${tags.length ? `<div class="preference-tags">${tags.map((tag) => `<span>${escapeHtml(tag)}</span>`).join("")}</div>` : ""}
  `);
  updateWorkflow(result);
  renderApplicationStatus(result.application_status || {});
  scrollToLatest();
}

function hydrateSession(result) {
  resetSessionUi();
  const messages = result.messages || [];
  messages.forEach((message, index) => {
    if (message.role === "user") appendUserMessage(message.content || "");
    if (message.role === "assistant") {
      const isLastAssistant = index === messages.length - 1;
      appendAssistantMessageStatic(message.content || "", isLastAssistant ? result : {});
    }
  });
  hydrateResume(result.resume_profile || {});
  updateWorkflow(result);
  renderApplicationStatus(result.application_status || {});
  renderSessions();
  scrollToLatest();
}

function resetSessionUi() {
  clearRunProgressTimer();
  state.workflow = {
    resume: false,
    requirements: false,
    screening: false,
    application: false,
  };
  state.preflight = {
    ready: false,
    has_resume: false,
    zhilian_logged_in: false,
    missing: [],
    message: "",
  };
  els.messageList.innerHTML = "";
  els.resumeStatus.textContent = "尚未上传";
  els.resumeSkills.innerHTML = "";
  renderApplicationStatus({});
  updateWorkflow();
}

function hydrateResume(profile) {
  if (!profile.name && !profile.raw_text) return;
  els.resumeStatus.textContent = profile.name || "已上传简历";
  els.resumeSkills.innerHTML = (profile.skills || [])
    .slice(0, 6)
    .map((skill) => `<span>${escapeHtml(skill)}</span>`)
    .join("");
  state.workflow.resume = true;
}

async function loadSession() {
  if (!state.sessionId) return;
  try {
    const response = await fetch(`/agent/session/${encodeURIComponent(state.sessionId)}`);
    if (!response.ok) return;
    hydrateSession(await response.json());
  } catch {
    // Keep a blank conversation if the server cannot restore this session.
  }
}

async function loadPreflight() {
  if (!state.sessionId) return;
  try {
    const response = await fetch(`/agent/preflight/${encodeURIComponent(state.sessionId)}`);
    if (!response.ok) return;
    state.preflight = await response.json();
    syncActiveSessionLogin(state.preflight.zhilian || {});
    updateLoginPanel();
    updateComposerGate();
  } catch (error) {
    els.composerGate.textContent = "无法检查当前会话状态，请确认后端服务正常。";
  }
}

function syncActiveSessionLogin(login) {
  state.sessions = state.sessions.map((session) => {
    if (session.session_id !== state.sessionId) return session;
    return { ...session, zhilian_login: login };
  });
  renderSessions();
}

function updateLoginPanel() {
  const login = state.preflight.zhilian || currentSession().zhilian_login || {};
  const loggedIn = Boolean(login.logged_in);
  els.zhilianLoginDot.classList.toggle("online", loggedIn);
  els.zhilianLoginDot.classList.toggle("offline", !loggedIn);
  els.zhilianLoginText.textContent = loggedIn ? "已登录" : "未登录";
  els.zhilianLoginButton.textContent = loggedIn ? "检查登录" : "登录智联";
  els.zhilianLoginButton.title = login.reason || (loggedIn ? "当前会话已保存智联登录态" : "打开当前会话的智联登录窗口");
}

function updateComposerGate() {
  if (!state.preflight.has_resume) {
    els.composerGate.textContent = "请先上传本会话使用的简历，我会根据简历判断岗位方向。";
    return;
  }
  if (!state.preflight.zhilian_logged_in) {
    els.composerGate.textContent = "当前会话未登录智联，登录成功后才可以开始对话。";
    return;
  }
  const batchSize = Number(els.automationBatchSize?.value || 5);
  const cooldownMinutes = Number(els.automationCooldownMinutes?.value || 5);
  const cooldownText = cooldownMinutes === 0 ? "不休息" : `休息 ${cooldownMinutes} 分钟`;
  els.composerGate.textContent = `会按简历方向自动筛选并投递：每批 ${batchSize} 个，批次${cooldownText}，已尝试岗位不会重复。`;
}

async function openZhilianLogin() {
  if (!state.sessionId || state.busy) return;
  if (state.preflight.zhilian_logged_in) {
    await checkZhilianLogin();
    return;
  }
  els.zhilianLoginButton.disabled = true;
  els.zhilianLoginButton.textContent = "打开中";
  try {
    const response = await fetch(`/agent/zhilian-login/${encodeURIComponent(state.sessionId)}`, { method: "POST" });
    if (!response.ok) throw new Error("打开智联登录窗口失败。");
    const login = await response.json();
    state.preflight.zhilian = login;
    state.preflight.zhilian_logged_in = Boolean(login.logged_in);
    syncActiveSessionLogin(login);
    updateLoginPanel();
    updateComposerGate();
    startLoginPolling();
  } catch (error) {
    els.composerGate.textContent = error.message;
  } finally {
    els.zhilianLoginButton.disabled = false;
  }
}

function startLoginPolling() {
  stopLoginPolling();
  let attempts = 0;
  state.loginPollTimer = window.setInterval(async () => {
    attempts += 1;
    await checkZhilianLogin();
    if (state.preflight.zhilian_logged_in || attempts >= 60) stopLoginPolling();
  }, 2000);
}

function stopLoginPolling() {
  if (!state.loginPollTimer) return;
  window.clearInterval(state.loginPollTimer);
  state.loginPollTimer = null;
}

async function checkZhilianLogin() {
  if (!state.sessionId) return;
  const response = await fetch(`/agent/zhilian-login/${encodeURIComponent(state.sessionId)}/check`, { method: "POST" });
  if (!response.ok) return;
  const login = await response.json();
  state.preflight.zhilian = login;
  state.preflight.zhilian_logged_in = Boolean(login.logged_in);
  syncActiveSessionLogin(login);
  updateLoginPanel();
  updateComposerGate();
  if (login.logged_in) await loadPreflight();
}

async function streamText(element, text) {
  if (!element) return;
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    element.innerHTML = formatMessageHtml(text);
    return;
  }
  for (const character of [...text]) {
    element.textContent += character;
    els.messageList.scrollTop = els.messageList.scrollHeight;
    await new Promise((resolve) => window.setTimeout(resolve, character === "\n" ? 30 : 18));
  }
  element.innerHTML = formatMessageHtml(text);
}

function updateWorkflow(result = null) {
  if (result) {
    const preferences = result.preferences || {};
    const events = result.events || [];
    state.workflow.requirements = Boolean(
      preferences.keywords?.length && preferences.cities?.length && preferences.job_type &&
      (preferences.salary_min != null || preferences.salary_max != null)
    );
    state.workflow.screening = events.includes("tool:search_zhilian_jobs");
    state.workflow.application = Boolean(result.application_plans?.length);
  }

  const order = ["resume", "requirements", "screening", "application"];
  const firstIncomplete = order.find((step) => !state.workflow[step]);
  let completed = 0;
  els.workflowItems.forEach((item) => {
    const step = item.dataset.workflowStep;
    const done = state.workflow[step];
    const active = !done && step === firstIncomplete;
    item.classList.toggle("done", done);
    item.classList.toggle("active", active);
    item.querySelector("small").textContent = done ? "已完成" : active ? "进行中" : "待处理";
    if (done) completed += 1;
  });
  els.workflowProgress.textContent = `${completed} / ${order.length}`;
}

function appendNotice(text, tone = "normal") {
  removeTyping();
  els.messageList.insertAdjacentHTML("beforeend", `
    <article class="message assistant-message">
      <div class="avatar" aria-hidden="true">AI</div>
      <div class="message-content"><p class="message-author">智能求职助手</p><div class="message-bubble ${tone === "error" ? "error-bubble" : ""}"><p>${formatMessageHtml(text)}</p></div></div>
    </article>
  `);
  scrollToLatest();
}

function appendPreflightRequiredNotice() {
  removeTyping();
  document.querySelector("#preflightRequiredNotice")?.remove();
  const missing = [];
  if (!state.preflight.has_resume) missing.push("上传本会话使用的简历");
  if (!state.preflight.zhilian_logged_in) missing.push("登录当前会话的智联账号");
  const message = missing.length
    ? `开始对话前还差：${missing.join("、")}。完成后我才能根据简历判断求职方向，并按你的偏好筛选和自动投递。`
    : (state.preflight.message || "当前会话还没有准备好，请检查左侧状态。");
  els.messageList.insertAdjacentHTML("beforeend", `
    <article class="message assistant-message" id="preflightRequiredNotice">
      <div class="avatar" aria-hidden="true">AI</div>
      <div class="message-content">
        <p class="message-author">系统提示</p>
        <div class="message-bubble config-required">
          <p>${escapeHtml(message)}</p>
        </div>
      </div>
    </article>
  `);
  scrollToLatest();
}

function appendConfigRequired(text = "请先配置 LLM 和 API Key 后再开始对话。", replace = false) {
  removeTyping();
  const existing = document.querySelector("#llmConfigRequired");
  if (existing && !replace) return;
  existing?.remove();
  els.messageList.insertAdjacentHTML("beforeend", `
    <article class="message assistant-message" id="llmConfigRequired">
      <div class="avatar" aria-hidden="true">AI</div>
      <div class="message-content">
        <p class="message-author">系统提示</p>
        <div class="message-bubble config-required">
          <p>${formatMessageHtml(text)}</p>
          <a href="/settings">前往 LLM 配置</a>
        </div>
      </div>
    </article>
  `);
  scrollToLatest();
}

function showTyping(label = "正在思考") {
  removeTyping();
  els.messageList.insertAdjacentHTML("beforeend", `
    <article class="message assistant-message typing-message" aria-label="${escapeHtml(label)}">
      <div class="avatar" aria-hidden="true">AI</div>
      <div class="message-content"><p class="message-author">智能求职助手</p><div class="message-bubble typing"><strong class="typing-label">${escapeHtml(label)}</strong><span></span><span></span><span></span></div></div>
    </article>
  `);
  scrollToLatest();
}

function removeTyping() {
  document.querySelector(".typing-message")?.remove();
}

function showRunProgress() {
  showTyping("正在思考");
  clearRunProgressTimer();
  state.progressTimer = window.setTimeout(() => {
    const label = document.querySelector(".typing-message .typing-label");
    if (label) label.textContent = "正在执行";
  }, 1200);
}

function finishRunProgress() {
  removeTyping();
}

function failRunProgress() {
  removeTyping();
}

function clearRunProgressTimer() {
  if (!state.progressTimer) return;
  window.clearInterval(state.progressTimer);
  state.progressTimer = null;
}

function renderApplicationStatus(payload = {}) {
  if (!els.applicationTotal) return;
  state.lastApplicationStatus = payload;
  const automation = payload.automation || {};
  const settings = payload.settings || { batch_size: 5, cooldown_minutes: 5 };
  const history = payload.history || [];
  const status = automation.status || "idle";
  const labels = {
    idle: "尚未开始",
    queued: "等待执行",
    running: "正在执行",
    paused: "已暂停",
    verification_required: "等待安全验证",
    browser_closed: "浏览器已关闭",
    cooling: "批次休息中",
    completed: "本轮已完成",
  };
  els.applicationTotal.textContent = String(payload.total_applied || 0);
  els.automationStatus.textContent = labels[status] || "状态未知";
  els.automationDot.className = `automation-dot ${escapeHtml(status)}`;
  if (status === "cooling" && automation.cooling_until) {
    const seconds = Math.max(0, Math.ceil((new Date(automation.cooling_until).getTime() - Date.now()) / 1000));
    els.automationMeta.textContent = `${Math.floor(seconds / 60)}分${seconds % 60}秒后继续，队列剩余 ${automation.queued_count || 0} 个`;
  } else if (status === "running" || status === "queued") {
    els.automationMeta.textContent = `队列剩余 ${automation.queued_count || 0} 个，每批 ${settings.batch_size} 个`;
  } else if (status === "paused") {
    els.automationMeta.textContent = automation.pause_reason || `已暂停，队列剩余 ${automation.queued_count || 0} 个`;
  } else if (status === "verification_required") {
    els.automationMeta.textContent = automation.last_error || "请在弹出的智联窗口完成真人验证后再继续。";
  } else if (status === "browser_closed") {
    els.automationMeta.textContent = automation.last_error || "智联浏览器或搜索页已关闭，请重新检查登录并搜索岗位后再继续。";
  } else if (status === "completed") {
    els.automationMeta.textContent = `已真实投递 ${payload.total_applied || history.length || 0} 个岗位`;
  } else {
    els.automationMeta.textContent = "完成搜索后自动启动";
  }
  renderAutomationSettings(settings);
  renderApplicationStats(payload, history);
  updatePauseButton(payload);
  els.applicationHistory.innerHTML = history.length
    ? [...history].reverse().map((item) => `
        <article class="application-entry">
          <div class="application-entry-head">
            <strong>${escapeHtml(item.company || "未知公司")}</strong>
          </div>
          <span>${escapeHtml(item.title || "未知岗位")}</span>
          <time>${escapeHtml(formatApplicationTime(item.attempted_at))}</time>
        </article>
      `).join("")
    : `<p class="application-empty">还没有已投递岗位</p>`;
}

function renderAutomationSettings(settings = {}) {
  if (!els.automationSettingsForm || state.automationSettingsDirty) return;
  const batchSize = settings.batch_size ?? 5;
  const cooldownMinutes = settings.cooldown_minutes ?? 5;
  els.automationBatchSize.value = String(batchSize);
  els.automationCooldownMinutes.value = String(cooldownMinutes);
  els.automationSettingsStatus.textContent = "已保存";
  if (els.composerGate) {
    const cooldownText = Number(cooldownMinutes) === 0 ? "不休息" : `休息 ${cooldownMinutes} 分钟`;
    els.composerGate.textContent = `筛选完成后会自动投递；每批 ${batchSize} 个，批次${cooldownText}，岗位不会重复。`;
  }
}

async function saveAutomationSettings() {
  if (!state.sessionId || !els.automationSettingsForm.reportValidity()) return;
  const batchSize = Number(els.automationBatchSize.value);
  const cooldownMinutes = Number(els.automationCooldownMinutes.value);
  els.automationSettingsSave.disabled = true;
  els.automationSettingsStatus.textContent = "保存中";
  try {
    const response = await fetch(`/agent/application-settings/${encodeURIComponent(state.sessionId)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        batch_size: batchSize,
        cooldown_minutes: cooldownMinutes,
      }),
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(payload.detail || "投递参数保存失败。");
    state.automationSettingsDirty = false;
    renderApplicationStatus(payload);
    els.automationSettingsStatus.textContent = "已保存";
  } catch (error) {
    els.automationSettingsStatus.textContent = error.message || "保存失败";
  } finally {
    els.automationSettingsSave.disabled = false;
  }
}

function renderApplicationStats(payload, history) {
  if (!els.applicationAttempted) return;
  const automation = payload.automation || {};
  els.applicationAttempted.textContent = String(payload.total_applied || history.length || 0);
  els.applicationQueued.textContent = String(automation.queued_count || 0);
  const salaryStats = summarizeSalaryCoverage(history);
  els.applicationSalaryRange.textContent = salaryStats.label;
  const cityStats = topCounts(history.map((item) => item.location).filter(Boolean), 3);
  const typeStats = topCounts(history.map((item) => inferJobType(item)).filter(Boolean), 3);
  const unknownSalary = salaryStats.unknown ? `<span>薪资未知 ${salaryStats.unknown}</span>` : "";
  els.applicationBreakdown.innerHTML = history.length
    ? `
      <div><strong>城市</strong>${renderMiniTags(cityStats, "暂无城市")}</div>
      <div><strong>类型</strong>${renderMiniTags(typeStats, "暂无类型")}</div>
      <div><strong>薪资</strong><p>${escapeHtml(salaryStats.detail)}</p>${unknownSalary}</div>
    `
    : `<p class="application-empty compact">完成投递后显示薪资、城市和岗位类型覆盖。</p>`;
}

function summarizeSalaryCoverage(history) {
  const parsed = history.map((item) => parseSalaryToMonthlyYuan(item.salary || "")).filter(Boolean);
  const unknown = history.length - parsed.length;
  if (!parsed.length) return { label: "暂无", detail: "暂无可解析薪资", unknown };
  const lows = parsed.map((item) => item.min);
  const highs = parsed.map((item) => item.max);
  const min = Math.min(...lows);
  const max = Math.max(...highs);
  const daily = parsed.filter((item) => item.basis === "daily").length;
  const monthly = parsed.length - daily;
  return {
    label: `${formatMoney(min)}-${formatMoney(max)}`,
    detail: `月薪口径 ${monthly}，日薪折算 ${daily}`,
    unknown,
  };
}

function parseSalaryToMonthlyYuan(value) {
  const text = String(value || "").replaceAll(",", "").trim();
  if (!text || /面议/.test(text)) return null;
  let match = text.match(/(\d+(?:\.\d+)?)\s*[-~到]\s*(\d+(?:\.\d+)?)\s*万\s*\/?\s*月?/);
  if (match) return { min: Number(match[1]) * 10000, max: Number(match[2]) * 10000, basis: "monthly" };
  match = text.match(/(\d+(?:\.\d+)?)\s*[-~到]\s*(\d+(?:\.\d+)?)\s*[kK千]\s*\/?\s*月?/);
  if (match) return { min: Number(match[1]) * 1000, max: Number(match[2]) * 1000, basis: "monthly" };
  match = text.match(/(\d+(?:\.\d+)?)\s*[-~到]\s*(\d+(?:\.\d+)?)\s*元?\s*\/?\s*天/);
  if (match) return { min: Number(match[1]) * 21.75, max: Number(match[2]) * 21.75, basis: "daily" };
  match = text.match(/(\d+(?:\.\d+)?)\s*元?\s*\/?\s*天/);
  if (match) return { min: Number(match[1]) * 21.75, max: Number(match[1]) * 21.75, basis: "daily" };
  match = text.match(/(\d+(?:\.\d+)?)\s*[-~到]\s*(\d+(?:\.\d+)?)\s*元/);
  if (match) return { min: Number(match[1]), max: Number(match[2]), basis: "monthly" };
  return null;
}

function formatMoney(value) {
  if (value >= 10000) return `${stripTrailingZero(value / 10000)}万`;
  return `${Math.round(value)}元`;
}

function stripTrailingZero(value) {
  return Number(value.toFixed(1)).toString();
}

function inferJobType(item) {
  const text = `${item.title || ""} ${item.description || ""}`;
  if (/实习|intern/i.test(text)) return "实习";
  if (/校招/.test(text)) return "校招";
  if (/兼职|临时/.test(text)) return "兼职";
  return "全职/其他";
}

function topCounts(values, limit) {
  const counts = new Map();
  values.forEach((value) => counts.set(value, (counts.get(value) || 0) + 1));
  return [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, limit);
}

function renderMiniTags(items, emptyText) {
  if (!items.length) return `<p>${escapeHtml(emptyText)}</p>`;
  return `<div class="mini-tags">${items.map(([label, count]) => `<span>${escapeHtml(label)} ${count}</span>`).join("")}</div>`;
}

function formatApplicationTime(value) {
  if (!value) return "刚刚";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "时间未知";
  return new Intl.DateTimeFormat("zh-CN", { month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" }).format(date);
}

async function loadApplicationStatus() {
  if (!state.sessionId) return;
  try {
    const response = await fetch(`/agent/application-status/${encodeURIComponent(state.sessionId)}`);
    if (!response.ok) return;
    renderApplicationStatus(await response.json());
  } catch {
    // The next polling cycle will retry.
  }
}

async function pauseCurrentRun() {
  if (!state.sessionId || state.pausingRun) return;
  state.pausingRun = true;
  updatePauseButton();
  try {
    const response = await fetch(`/agent/run-control/${encodeURIComponent(state.sessionId)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: "pause_current_run" }),
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(payload.detail || "暂停当前操作失败。");
    await loadApplicationStatus();
    if (payload.message) els.composerGate.textContent = payload.message;
  } catch (error) {
    appendNotice(error.message || "暂停当前操作失败。", "error");
  } finally {
    state.pausingRun = false;
    updatePauseButton();
  }
}

async function sendMessage(message) {
  if (!isLlmConfigured()) {
    appendConfigRequired();
    return;
  }
  await loadPreflight();
  if (!state.preflight.ready) {
    updateComposerGate();
    appendPreflightRequiredNotice();
    return;
  }
  els.agentMessage.value = "";
  resizeComposer();
  appendUserMessage(message);
  showRunProgress();
  setBusy(true);
  try {
    const result = await postJson("/agent/chat", {
      session_id: state.sessionId,
      message,
      llm_config: requestLlmConfig(),
    }, { timeoutMs: 180000 });
    finishRunProgress(result);
    await appendAssistantMessage(result);
    await loadApplicationStatus();
    await refreshSessions();
  } catch (error) {
    failRunProgress(error.message);
    if (error.message.includes("智联") || error.message.includes("登录") || error.message.includes("简历")) {
      els.composerGate.textContent = error.message;
      await loadPreflight();
      return;
    }
    appendNotice(error.message, "error");
  } finally {
    setBusy(false);
  }
}

els.chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const message = els.agentMessage.value.trim();
  if (!message || state.busy) return;
  if (!isLlmConfigured()) {
    appendConfigRequired();
    return;
  }
  await sendMessage(message);
});

els.automationSettingsForm?.addEventListener("input", () => {
  state.automationSettingsDirty = true;
  els.automationSettingsStatus.textContent = "有未保存修改";
  updateComposerGate();
});

els.automationSettingsForm?.addEventListener("submit", async (event) => {
  event.preventDefault();
  await saveAutomationSettings();
});

els.pauseRun?.addEventListener("click", async () => {
  await pauseCurrentRun();
});

els.newSession.addEventListener("click", async () => {
  if (state.busy) return;
  try {
    await createSession();
  } catch (error) {
    appendNotice(error.message, "error");
  }
});

els.toggleSessionSelect.addEventListener("click", () => {
  state.sessionSelectMode = !state.sessionSelectMode;
  if (!state.sessionSelectMode) state.selectedSessions.clear();
  renderSessions();
});

els.toggleSelectAllSessions.addEventListener("click", () => {
  toggleAllSessionsSelected();
});

els.deleteSelectedSessions.addEventListener("click", async () => {
  await deleteSelectedSessions();
});

els.toggleSessionsExpanded.addEventListener("click", () => {
  state.sessionsExpanded = !state.sessionsExpanded;
  renderSessions();
});

els.zhilianLoginButton.addEventListener("click", async () => {
  await openZhilianLogin();
});

els.sessionList.addEventListener("click", async (event) => {
  if (event.target.closest("[data-session-check]")) return;
  const openButton = event.target.closest("[data-session-open]");
  const renameButton = event.target.closest("[data-session-rename]");
  const deleteButton = event.target.closest("[data-session-delete]");
  if (openButton) {
    await switchSession(openButton.dataset.sessionOpen);
  } else if (renameButton) {
    await renameSession(renameButton.dataset.sessionRename);
  } else if (deleteButton) {
    await deleteSession(deleteButton.dataset.sessionDelete);
  }
});

els.sessionList.addEventListener("change", (event) => {
  const checkbox = event.target.closest("[data-session-check]");
  if (!checkbox) return;
  toggleSessionSelected(checkbox.dataset.sessionCheck, checkbox.checked);
});

els.agentMessage.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    els.chatForm.requestSubmit();
  }
});
els.agentMessage.addEventListener("input", resizeComposer);

els.resumePdf.addEventListener("change", async () => {
  const file = els.resumePdf.files[0];
  if (!file || state.busy) return;
  appendUserMessage(`上传简历：${file.name}`);
  showTyping("正在解析简历");
  setBusy(true);
  try {
    const formData = new FormData();
    formData.append("file", file);
    const result = await postForm(`/agent/upload-resume?session_id=${encodeURIComponent(state.sessionId)}`, formData);
    els.resumeStatus.textContent = result.name;
    els.resumeSkills.innerHTML = result.skills.slice(0, 6).map((skill) => `<span>${escapeHtml(skill)}</span>`).join("");
    const nextStep = isLlmConfigured() ? "现在可以发送城市、薪资等求职偏好。" : "请先配置 LLM 和 API Key，再开始对话。";
    state.workflow.resume = true;
    updateWorkflow();
    await loadPreflight();
    appendNotice(`简历解析完成，读取到 ${result.chars} 个字符，识别出 ${result.skills.length} 项技能。${nextStep}`);
    await refreshSessions();
  } catch (error) {
    appendNotice(error.message, "error");
  } finally {
    setBusy(false);
    els.resumePdf.value = "";
  }
});

function resizeComposer() {
  els.agentMessage.style.height = "auto";
  els.agentMessage.style.height = `${Math.min(els.agentMessage.scrollHeight, 160)}px`;
}

function scrollToLatest() {
  requestAnimationFrame(() => els.messageList.scrollTo({ top: els.messageList.scrollHeight, behavior: "smooth" }));
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function formatMessageHtml(value) {
  const text = String(value || "");
  const markdownLinkPattern = /\[([^\]]{1,120})\]\s*\((https?:\/\/[^\s)]+(?:\)[^\s)]*)?)\)/gi;
  let cursor = 0;
  let html = "";
  for (const match of text.matchAll(markdownLinkPattern)) {
    html += formatPlainMessageText(text.slice(cursor, match.index));
    html += renderSafeLink(match[2], formatPlainMessageText(match[1], { linkify: false }));
    cursor = match.index + match[0].length;
  }
  html += formatPlainMessageText(text.slice(cursor));
  return html;
}

function formatPlainMessageText(value, options = {}) {
  const linkify = options.linkify !== false;
  let html = escapeHtml(value)
    .replace(/\*\*(.+?)\*\*/gs, "<strong>$1</strong>")
    .replace(/\*\*/g, "");
  if (!linkify) return html;
  return html.replace(/(^|[\s>（(])((?:https?:\/\/)[^\s<]+?)([),，。；;！!?？]?)(?=$|[\s<])/g, (match, prefix, url, suffix) => {
    return `${prefix}${renderSafeLink(url, escapeHtml(url))}${suffix || ""}`;
  });
}

function renderSafeLink(url, labelHtml) {
  const href = safeLinkHref(url);
  if (!href) return labelHtml || escapeHtml(url);
  return `<a href="${escapeHtml(href)}" target="_blank" rel="noopener noreferrer">${labelHtml || escapeHtml(href)}</a>`;
}

function safeLinkHref(url) {
  try {
    const parsed = new URL(String(url || "").replaceAll("&amp;", "&").trim());
    if (!["http:", "https:"].includes(parsed.protocol)) return "";
    return parsed.href;
  } catch {
    return "";
  }
}

async function checkApi() {
  try {
    const response = await fetch("/health");
    if (!response.ok) throw new Error();
    els.apiStatus.textContent = "已连接";
    els.apiDot.classList.add("online");
  } catch {
    els.apiStatus.textContent = "连接失败";
    els.apiDot.classList.add("offline");
  }
}

refreshModelBadge();
checkApi();
state.applicationPollTimer = window.setInterval(loadApplicationStatus, 5000);
loadGlobalLlmConfig().finally(() => {
  loadSessions().finally(() => {
    loadSession().finally(() => {
      loadPreflight().finally(() => {
        loadApplicationStatus();
        if (!isLlmConfigured()) appendConfigRequired();
        updateWorkflow();
      });
    });
  });
});
