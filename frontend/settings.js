const CONFIG_KEY = "jobAgent.llmConfig";
const API_KEY = "jobAgent.llmApiKey";

const els = {
  form: document.querySelector("#settingsForm"),
  enabled: document.querySelector("#llmEnabled"),
  provider: document.querySelector("#llmProvider"),
  baseUrl: document.querySelector("#llmBaseUrl"),
  apiKey: document.querySelector("#llmApiKey"),
  model: document.querySelector("#llmModel"),
  modelOptions: document.querySelector("#modelOptions"),
  detectModels: document.querySelector("#detectModels"),
  resetConfig: document.querySelector("#resetConfig"),
  status: document.querySelector("#llmStatus"),
  statusDot: document.querySelector("#connectionDot"),
  detectedProvider: document.querySelector("#detectedProvider"),
  detectedModel: document.querySelector("#detectedModel"),
};

let providers = [];
let suppressPreset = false;
let serverConfig = {};

function storedConfig() {
  try {
    return { ...serverConfig, ...JSON.parse(localStorage.getItem(CONFIG_KEY) || "{}") };
  } catch {
    return { ...serverConfig };
  }
}

function currentConfig() {
  return {
    enabled: els.enabled.checked,
    provider: els.provider.value || "offline",
    base_url: els.baseUrl.value.trim().replace(/\/$/, ""),
    api_key: els.apiKey.value.trim(),
    model: els.model.value.trim(),
  };
}

async function loadProviders() {
  const response = await fetch("/llm/providers");
  if (!response.ok) throw new Error("无法加载供应商列表");
  providers = await response.json();
  els.provider.innerHTML = providers.map((provider) => `<option value="${escapeHtml(provider.id)}">${escapeHtml(provider.label)}</option>`).join("");
  await loadServerConfig();
  restoreConfig();
}

async function loadServerConfig() {
  const response = await fetch("/llm/config");
  if (!response.ok) return;
  serverConfig = await response.json();
}

function restoreConfig() {
  const saved = storedConfig();
  const fallback = providers.find((item) => item.id === "deepseek") || providers[0];
  const selected = providers.find((item) => item.id === saved.provider) || fallback;
  els.provider.value = selected.id;
  els.enabled.checked = saved.enabled ?? selected.id !== "offline";
  els.baseUrl.value = saved.base_url ?? selected.base_url;
  els.model.value = saved.model ?? selected.default_model;
  els.apiKey.value = sessionStorage.getItem(API_KEY) || "";
  if (!els.apiKey.value && saved.api_key_set) els.apiKey.placeholder = "已保存在后端全局配置";
  updateDetected();
}

function applyProviderPreset() {
  if (suppressPreset) return;
  const provider = providers.find((item) => item.id === els.provider.value);
  if (!provider) return;
  els.baseUrl.value = provider.base_url;
  els.model.value = provider.default_model;
  els.enabled.checked = true;
  setStatus("已应用供应商预设", "ready");
  updateDetected();
}

function identifyLocally() {
  const target = `${els.baseUrl.value} ${els.model.value}`.toLowerCase();
  const rules = [
    ["deepseek", ["deepseek"]], ["gemini", ["generativelanguage.googleapis.com", "gemini"]],
    ["qwen", ["dashscope", "qwen"]], ["zhipu", ["bigmodel.cn", "glm-"]],
    ["moonshot", ["moonshot", "kimi"]], ["siliconflow", ["siliconflow"]],
    ["openrouter", ["openrouter"]], ["volcengine", ["volces.com", "doubao"]],
    ["ollama", ["11434", "ollama"]], ["openai", ["api.openai.com"]],
  ];
  return rules.find(([, tokens]) => tokens.some((token) => target.includes(token)))?.[0] || (els.baseUrl.value ? "openai-compatible" : "offline");
}

function updateDetected() {
  const identified = identifyLocally();
  const provider = providers.find((item) => item.id === identified);
  suppressPreset = true;
  if (provider) els.provider.value = provider.id;
  suppressPreset = false;
  els.detectedProvider.textContent = provider?.label || "Custom OpenAI-compatible";
  els.detectedModel.textContent = els.model.value.trim() || "未设置";
  if (els.baseUrl.value && els.model.value) setStatus(`已识别为 ${provider?.label || identified}`, "ready");
}

async function postJson(url, data) {
  const response = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });
  if (!response.ok) throw new Error(await response.text() || `请求失败：${response.status}`);
  return response.json();
}

function setStatus(text, tone = "idle") {
  els.status.textContent = text;
  els.statusDot.className = "status-dot";
  if (tone === "ready") els.statusDot.classList.add("online");
  if (tone === "error") els.statusDot.classList.add("offline");
}

els.provider.addEventListener("change", applyProviderPreset);
els.baseUrl.addEventListener("input", updateDetected);
els.model.addEventListener("input", updateDetected);

els.detectModels.addEventListener("click", async () => {
  els.detectModels.disabled = true;
  setStatus("正在连接并识别模型");
  try {
    const result = await postJson("/llm/identify", currentConfig());
    const detected = providers.find((item) => item.id === result.provider);
    if (detected) els.provider.value = detected.id;
    els.modelOptions.innerHTML = (result.models || []).map((model) => `<option value="${escapeHtml(model)}"></option>`).join("");
    if (result.models?.length && !result.models.includes(els.model.value)) els.model.value = result.models[0];
    updateDetected();
    setStatus(result.error ? `已识别配置，连接失败：${result.error}` : `连接成功，可用模型 ${result.models.length} 个`, result.error ? "error" : "ready");
  } catch (error) {
    setStatus(error.message, "error");
  } finally {
    els.detectModels.disabled = false;
  }
});

els.form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const config = currentConfig();
  try {
    const saved = await postJson("/llm/config", config);
    localStorage.setItem(CONFIG_KEY, JSON.stringify({ enabled: config.enabled, provider: config.provider, base_url: config.base_url, model: config.model }));
    if (config.api_key) sessionStorage.setItem(API_KEY, config.api_key);
    else sessionStorage.removeItem(API_KEY);
    serverConfig = { ...config, api_key_set: saved.api_key_set };
    setStatus("全局配置已保存，所有会话会共用这套 LLM", "ready");
  } catch (error) {
    setStatus(error.message, "error");
  }
});

els.resetConfig.addEventListener("click", () => {
  localStorage.removeItem(CONFIG_KEY);
  sessionStorage.removeItem(API_KEY);
  const deepseek = providers.find((item) => item.id === "deepseek") || providers[0];
  els.provider.value = deepseek.id;
  applyProviderPreset();
  els.apiKey.value = "";
  setStatus("已恢复默认配置", "ready");
});

function escapeHtml(value) {
  return String(value).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;").replaceAll("'", "&#039;");
}

loadProviders().catch((error) => setStatus(error.message, "error"));
