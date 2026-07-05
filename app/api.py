from __future__ import annotations

from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock, Thread
from time import monotonic, sleep
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agent import InternshipMatchAgent
from .agent_graph import LangGraphJobAgent, initial_agent_state, merge_user_message, set_resume_profile
from .job_collector import JobCollector
from .llm import LLMConfig, LLMError, OpenAICompatibleLLM, identify_provider, provider_options
from .parsers import parse_job_text, parse_resume
from .runtime_store import RuntimeStore
from .search import LocalJobSearchAgent
from .storage import MatchStore
from .models import JobPreferences, ZhilianJob
from .zhilian_tools import (
    apply_zhilian_job,
    check_zhilian_login,
    extract_preferences,
    open_zhilian_login,
    parse_resume_pdf_bytes,
    plans_as_dicts,
)


app = FastAPI(title="Resume-driven Job Application Agent", version="0.1.0")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = PROJECT_ROOT / "frontend"
store = MatchStore(Path(__file__).resolve().parents[1] / "data" / "matches.db")
runtime_store = RuntimeStore(PROJECT_ROOT)
agent = InternshipMatchAgent(store=store)
job_agent = LangGraphJobAgent()
agent_sessions: dict[str, dict] = {}
AUTO_APPLY_BATCH_SIZE = 5
AUTO_APPLY_COOLDOWN_SECONDS = 300
AUTO_APPLY_TOTAL_LIMIT = 20
_SESSION_LOCK = RLock()
_AUTO_APPLY_LOCK = RLock()
_AUTO_APPLY_THREADS: dict[str, Thread] = {}
_CHAT_ACTIVITY_LOCK = RLock()
_CHAT_ACTIVE: set[str] = set()
_CHAT_QUIET_UNTIL: dict[str, float] = {}
CHAT_AUTOMATION_GRACE_SECONDS = 3.0

app.mount("/assets", StaticFiles(directory=FRONTEND_DIR), name="assets")


class MatchRequest(BaseModel):
    resume_text: str = Field(..., min_length=20)
    job_text: str = Field(..., min_length=20)
    candidate_name: str = "Candidate"
    llm_config: dict | None = None


class UrlMatchRequest(BaseModel):
    resume_text: str = Field(..., min_length=20)
    job_url: str
    candidate_name: str = "Candidate"


class SearchRequest(BaseModel):
    resume_text: str = Field(..., min_length=20)
    query: str = "AI Agent Python intern"
    candidate_name: str = "Candidate"
    top_k: int = 5


class LLMConfigRequest(BaseModel):
    provider: str = "deepseek"
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    enabled: bool = True
    timeout: int = 20


class AgentChatRequest(BaseModel):
    session_id: str = "default"
    message: str = Field(..., min_length=1)
    dry_run: bool = True
    llm_config: dict | None = None


class ZhilianSearchRequest(BaseModel):
    session_id: str = "default"
    message: str = ""
    limit: int = 5
    dry_run: bool = True


class ZhilianApplyRequest(BaseModel):
    session_id: str = "default"
    job_ids: list[str] = Field(default_factory=list)
    confirm_apply: bool = False
    dry_run: bool = True


class RenameSessionRequest(BaseModel):
    alias: str = Field(default="", max_length=40)


class DeleteSessionsRequest(BaseModel):
    session_ids: list[str] = Field(default_factory=list)


class ApplicationSettingsRequest(BaseModel):
    batch_size: int = Field(default=AUTO_APPLY_BATCH_SIZE, ge=1, le=10)
    total_limit: int = Field(default=AUTO_APPLY_TOTAL_LIMIT, ge=1, le=100)
    cooldown_minutes: int = Field(default=AUTO_APPLY_COOLDOWN_SECONDS // 60, ge=0, le=120)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "agent_framework": "LangGraph" if job_agent.graph else "LangGraph-compatible fallback",
        "storage": runtime_store.backend_summary,
    }


@app.get("/.well-known/appspecific/com.chrome.devtools.json", include_in_schema=False)
def chrome_devtools_probe() -> Response:
    return Response(status_code=204)


@app.get("/", include_in_schema=False)
def frontend() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/settings", include_in_schema=False)
def settings_frontend() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "settings.html")


@app.post("/match")
def match(req: MatchRequest) -> dict:
    resume = parse_resume(req.resume_text, req.candidate_name)
    job = parse_job_text(req.job_text)
    llm = build_llm(req.llm_config)
    report = agent.analyze(resume, job, llm=llm)
    return asdict(report)


@app.post("/match-url")
def match_url(req: UrlMatchRequest) -> dict:
    resume = parse_resume(req.resume_text, req.candidate_name)
    job = JobCollector().fetch_url(req.job_url)
    report = agent.analyze(resume, job)
    return asdict(report)


@app.get("/llm/providers")
def llm_providers() -> list[dict[str, str]]:
    return provider_options()


@app.post("/llm/identify")
def llm_identify(req: LLMConfigRequest) -> dict:
    config = LLMConfig.from_mapping(req.model_dump())
    provider = config.provider if config.provider != "openai-compatible" else identify_provider(config.base_url, config.model)
    models: list[str] = []
    error = ""
    if config.base_url and (config.provider == "ollama" or config.api_key):
        try:
            models = OpenAICompatibleLLM(config).list_models()
        except LLMError as exc:
            error = str(exc)
    return {
        "provider": provider,
        "base_url": config.base_url,
        "default_model": config.model,
        "models": models,
        "api_key_set": bool(config.api_key),
        "error": error,
    }


@app.get("/llm/config")
def llm_config() -> dict:
    return _redact_llm_config(runtime_store.get_llm_config())


@app.post("/llm/config")
def save_llm_config(req: LLMConfigRequest) -> dict:
    config = LLMConfig.from_mapping(req.model_dump())
    runtime_store.save_llm_config(req.model_dump())
    return {**config.redacted(), "saved": True}


@app.post("/search")
def search(req: SearchRequest) -> list[dict]:
    resume = parse_resume(req.resume_text, req.candidate_name)
    job_dir = Path(__file__).resolve().parents[1] / "data" / "sample_jobs"
    return LocalJobSearchAgent(job_dir).search(resume, req.query, req.top_k)


@app.post("/upload-resume")
async def upload_resume(file: UploadFile = File(...)) -> dict:
    content = await file.read()
    if (file.filename or "").lower().endswith(".pdf"):
        profile = parse_resume_pdf_bytes(content, file.filename or "resume.pdf")
    else:
        text = content.decode("utf-8", errors="ignore")
        profile = parse_resume(text, name=file.filename or "Candidate")
    return {
        "name": profile.name,
        "skills": profile.skills,
        "projects": profile.projects,
        "chars": len(profile.raw_text),
    }


@app.post("/agent/upload-resume")
async def agent_upload_resume(session_id: str = "default", file: UploadFile = File(...)) -> dict:
    content = await file.read()
    stored_object = runtime_store.save_object(
        session_id=session_id,
        filename=file.filename or "resume",
        content=content,
        content_type=file.content_type or "application/octet-stream",
        purpose="resume_upload",
    )
    if (file.filename or "").lower().endswith(".pdf"):
        profile = parse_resume_pdf_bytes(content, file.filename or "resume.pdf")
    else:
        text = content.decode("utf-8", errors="ignore")
        profile = parse_resume(text, name=file.filename or "Candidate")
    state = _session(session_id)
    state = set_resume_profile(state, profile)
    state["uploaded_files"] = [
        *state.get("uploaded_files", []),
        {"key": stored_object.key, "url": stored_object.url, "backend": stored_object.backend, "purpose": "resume_upload"},
    ]
    runtime_store.remember_text(
        session_id=session_id,
        content=profile.raw_text[:4000],
        metadata={"type": "resume", "name": profile.name, "object_key": stored_object.key},
    )
    _save_session(session_id, state)
    return {
        "session_id": session_id,
        "name": profile.name,
        "skills": profile.skills,
        "projects": profile.projects,
        "chars": len(profile.raw_text),
        "events": state.get("events", []),
    }


@app.get("/agent/session/{session_id}")
def agent_session(session_id: str) -> dict:
    return _agent_response(session_id, _session(session_id), include_messages=True)


@app.get("/agent/sessions")
def agent_sessions_list() -> dict:
    return {"sessions": runtime_store.list_sessions()}


@app.post("/agent/sessions")
def agent_session_create() -> dict:
    session_id = f"session-{uuid.uuid4().hex[:12]}"
    state = initial_agent_state()
    _save_session(session_id, state)
    return _agent_response(session_id, state, include_messages=True)


@app.patch("/agent/session/{session_id}")
def agent_session_rename(session_id: str, req: RenameSessionRequest) -> dict:
    try:
        summary = runtime_store.rename_session(session_id, req.alias)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="会话不存在。") from exc
    state = _session(session_id)
    state["alias"] = req.alias.strip()
    agent_sessions[session_id] = state
    return summary


@app.delete("/agent/session/{session_id}")
def agent_session_delete(session_id: str) -> dict:
    runtime_store.delete_session(session_id)
    agent_sessions.pop(session_id, None)
    return {"deleted": True, "session_id": session_id}


@app.post("/agent/sessions/delete")
def agent_sessions_delete(req: DeleteSessionsRequest) -> dict:
    session_ids = [session_id for session_id in dict.fromkeys(req.session_ids) if session_id]
    if not session_ids:
        raise HTTPException(status_code=400, detail="请选择要删除的会话。")
    for session_id in session_ids:
        runtime_store.delete_session(session_id)
        agent_sessions.pop(session_id, None)
    return {"deleted": True, "session_ids": session_ids, "count": len(session_ids)}


@app.get("/agent/application-status/{session_id}")
def agent_application_status(session_id: str) -> dict:
    state = _session(session_id)
    automation = state.get("application_automation") or {}
    if state.get("application_queue") and automation.get("status") != "verification_required":
        _ensure_auto_apply_worker(session_id)
    return _application_status_payload(state)


@app.put("/agent/application-settings/{session_id}")
def agent_application_settings(session_id: str, req: ApplicationSettingsRequest) -> dict:
    if req.batch_size > req.total_limit:
        raise HTTPException(status_code=400, detail="单批数量不能大于总投递上限。")
    state = _session(session_id)
    settings = {
        "batch_size": req.batch_size,
        "total_limit": req.total_limit,
        "cooldown_seconds": req.cooldown_minutes * 60,
    }
    state["application_settings"] = settings
    attempted = len(state.get("application_history", []))
    remaining_limit = max(0, req.total_limit - attempted)
    state["application_queue"] = list(state.get("application_queue", []))[:remaining_limit]
    automation = state.get("application_automation") or {}
    automation.update(
        {
            "batch_size": req.batch_size,
            "cooldown_seconds": req.cooldown_minutes * 60,
            "total_limit": req.total_limit,
            "queued_count": len(state["application_queue"]),
        }
    )
    if automation.get("status") == "cooling":
        automation["cooling_until"] = datetime.fromtimestamp(
            datetime.now(UTC).timestamp() + req.cooldown_minutes * 60,
            UTC,
        ).isoformat()
    if not state["application_queue"] and attempted >= req.total_limit:
        automation.update({"status": "completed", "cooling_until": ""})
    state["application_automation"] = automation
    _save_session(session_id, state)
    if state["application_queue"]:
        _ensure_auto_apply_worker(session_id)
    return _application_status_payload(state)


@app.get("/agent/preflight/{session_id}")
def agent_preflight(session_id: str) -> dict:
    state = _session(session_id)
    return _preflight_payload(state, _zhilian_login_from_state(state))


@app.get("/agent/zhilian-login/{session_id}")
def agent_zhilian_login_status(session_id: str) -> dict:
    state = _session(session_id)
    return _zhilian_login_from_state(state)


@app.post("/agent/zhilian-login/{session_id}")
def agent_zhilian_login(session_id: str) -> dict:
    state = _session(session_id)
    login = open_zhilian_login(session_id)
    _set_zhilian_login(state, login)
    _save_session(session_id, state)
    return login


@app.post("/agent/zhilian-login/{session_id}/check")
def agent_zhilian_login_check(session_id: str) -> dict:
    state = _session(session_id)
    login = check_zhilian_login(session_id)
    _set_zhilian_login(state, login)
    _save_session(session_id, state)
    return login


@app.post("/agent/chat")
def agent_chat(req: AgentChatRequest) -> dict:
    config_data = req.llm_config or runtime_store.get_llm_config()
    llm_config = LLMConfig.from_mapping(config_data)
    if not llm_config.usable():
        raise HTTPException(
            status_code=428,
            detail="请先在 LLM 配置页填写可用的模型配置和 API Key。Ollama 本地模型不需要 API Key。",
        )
    state = _session(req.session_id)
    preflight = _preflight_payload(state, _zhilian_login_from_state(state))
    if not preflight["ready"]:
        raise HTTPException(status_code=428, detail=preflight["message"])
    if _is_auto_apply_resume_message(req.message):
        resumed = _resume_auto_apply_turn(req.session_id, state, req.message, req.dry_run)
        if resumed is not None:
            return _agent_response(req.session_id, resumed)
    state = _reset_turn_outputs(state)
    _ensure_session_alias_from_message(state, req.message)
    state = merge_user_message(state, req.message)
    state["dry_run"] = req.dry_run
    state["llm_config"] = config_data or {}
    _set_chat_active(req.session_id, True)
    try:
        state = job_agent.invoke(state)
    except RuntimeError as exc:
        message = str(exc)
        if "浏览器数据目录正在被另一个浏览器进程占用" in message:
            state["assistant_message"] = message
            state["messages"].append({"role": "assistant", "content": message})
            _save_session(req.session_id, state)
            raise HTTPException(status_code=409, detail=message) from exc
        if "登录" in message:
            _set_zhilian_login(state, {"logged_in": False, "reason": "智联登录态可能已过期，请重新登录。"})
            _save_session(req.session_id, state)
            raise HTTPException(status_code=428, detail="智联登录态可能已过期，请重新登录。") from exc
        state["assistant_message"] = f"招聘平台工具执行失败：{message}"
        state["messages"].append({"role": "assistant", "content": state["assistant_message"]})
        _save_session(req.session_id, state)
        raise HTTPException(status_code=502, detail=state["assistant_message"]) from exc
    except Exception as exc:
        message = str(exc) or exc.__class__.__name__
        state["assistant_message"] = f"招聘平台工具执行失败：{message}"
        state["messages"].append({"role": "assistant", "content": state["assistant_message"]})
        _save_session(req.session_id, state)
        raise HTTPException(status_code=502, detail=state["assistant_message"]) from exc
    finally:
        _set_chat_active(req.session_id, False)
    state.pop("llm_config", None)
    state = _merge_background_application_state(state, runtime_store.load_session(req.session_id))
    _save_session(req.session_id, state)
    if "tool:search_zhilian_jobs" in state.get("events", []) and not state.get("dry_run", True):
        _enqueue_auto_applications(req.session_id, state)
        state = _session(req.session_id)
    return _agent_response(req.session_id, state)


@app.post("/agent/search-zhilian")
def agent_search_zhilian(req: ZhilianSearchRequest) -> dict:
    state = _session(req.session_id)
    live_login = check_zhilian_login(req.session_id) if _zhilian_login_from_state(state).get("logged_in") else _zhilian_login_from_state(state)
    _set_zhilian_login(state, live_login)
    preflight = _preflight_payload(state, live_login)
    if not preflight["ready"]:
        _save_session(req.session_id, state)
        raise HTTPException(status_code=428, detail=preflight["message"])
    state = _reset_turn_outputs(state)
    if req.message:
        state = merge_user_message(state, req.message)
        current = JobPreferences(**state.get("preferences", {}))
        state["preferences"] = extract_preferences(req.message, current).__dict__
    state["dry_run"] = req.dry_run
    state = job_agent.invoke(state)
    _save_session(req.session_id, state)
    if "tool:search_zhilian_jobs" in state.get("events", []) and not state.get("dry_run", True):
        _enqueue_auto_applications(req.session_id, state)
        state = _session(req.session_id)
    return _agent_response(req.session_id, state)


@app.post("/agent/apply-zhilian")
def agent_apply_zhilian(req: ZhilianApplyRequest) -> dict:
    state = _session(req.session_id)
    live_login = check_zhilian_login(req.session_id) if _zhilian_login_from_state(state).get("logged_in") else _zhilian_login_from_state(state)
    _set_zhilian_login(state, live_login)
    preflight = _preflight_payload(state, live_login)
    if not preflight["ready"]:
        _save_session(req.session_id, state)
        raise HTTPException(status_code=428, detail=preflight["message"])
    requested_ids = list(dict.fromkeys(req.job_ids))
    if not requested_ids:
        raise HTTPException(status_code=400, detail="请至少选择一个岗位后再投递。")
    jobs_by_id = {
        str(job.get("job_id")): job
        for job in state.get("jobs", [])
        if job.get("job_id") and job.get("url")
    }
    missing_ids = [job_id for job_id in requested_ids if job_id not in jobs_by_id]
    if missing_ids:
        raise HTTPException(status_code=409, detail="所选岗位不属于当前搜索结果，请重新搜索后再选择。")
    selected_jobs = [_zhilian_job_from_dict(jobs_by_id[job_id]) for job_id in requested_ids]
    try:
        plans = [
            apply_zhilian_job(
                job,
                confirm=req.confirm_apply,
                dry_run=req.dry_run,
                session_id=req.session_id,
            )
            for job in selected_jobs
        ]
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=f"智联投递失败：{exc}") from exc
    state["application_plans"] = plans_as_dicts(plans)
    state["selected_job_ids"] = requested_ids
    state["confirm_apply"] = req.confirm_apply
    state["dry_run"] = req.dry_run
    state["events"] = [
        *[event for event in state.get("events", []) if event != "tool:apply_zhilian_job"],
        "tool:apply_zhilian_job",
    ]
    state["assistant_message"] = _grounded_application_reply(state["application_plans"])
    state["messages"] = [
        *state.get("messages", []),
        {"role": "assistant", "content": state["assistant_message"]},
    ]
    _save_session(req.session_id, state)
    return _agent_response(req.session_id, state)


@app.get("/reports")
def reports() -> list[dict]:
    return store.list_reports()


@app.get("/reports/{report_id}")
def report(report_id: int) -> dict | None:
    return store.get_report(report_id)


def build_llm(config_data: dict | None) -> OpenAICompatibleLLM | None:
    config = LLMConfig.from_mapping(config_data or runtime_store.get_llm_config())
    if not config.usable():
        return None
    return OpenAICompatibleLLM(config)


def _session(session_id: str) -> dict:
    with _SESSION_LOCK:
        state = runtime_store.load_session(session_id)
        if state:
            state["session_id"] = session_id
            agent_sessions[session_id] = state
            return state
        if session_id not in agent_sessions:
            agent_sessions[session_id] = initial_agent_state()
        agent_sessions[session_id]["session_id"] = session_id
        return agent_sessions[session_id]


def _save_session(session_id: str, state: dict) -> None:
    with _SESSION_LOCK:
        state["session_id"] = session_id
        agent_sessions[session_id] = state
        runtime_store.save_session(session_id, state)


def _merge_background_application_state(state: dict, latest: dict | None) -> dict:
    """Preserve writes made by the auto-apply worker while the LLM was answering."""
    if not latest:
        return state
    merged = dict(state)
    for key in ("application_history", "application_queue", "application_automation", "application_settings"):
        if key in latest:
            merged[key] = latest[key]
    return merged


def _is_auto_apply_resume_message(message: str) -> bool:
    compact = "".join(str(message or "").split()).lower()
    if "投递" not in compact:
        return False
    return any(token in compact for token in ("继续", "恢复", "接着", "开始", "重试"))


def _resume_auto_apply_turn(session_id: str, state: dict, message: str, dry_run: bool) -> dict | None:
    automation = state.get("application_automation") or {}
    queue = list(state.get("application_queue", []))
    settings = _application_settings(state)
    attempted = len(state.get("application_history", []))
    if not queue and automation.get("status") not in {"completed", "verification_required", "cooling", "queued", "running"}:
        return None

    state = _reset_turn_outputs(state)
    _ensure_session_alias_from_message(state, message)
    state = merge_user_message(state, message)
    state["dry_run"] = dry_run

    if queue:
        automation.update(
            {
                "status": "queued",
                "queued_count": len(queue),
                "last_error": "",
                "cooling_until": "",
                "batch_size": settings["batch_size"],
                "cooldown_seconds": settings["cooldown_seconds"],
                "total_limit": settings["total_limit"],
            }
        )
        state["application_automation"] = automation
        assistant_message = (
            f"已继续自动投递队列，剩余 {len(queue)} 个岗位；"
            f"本轮最多投递 {settings['total_limit']} 个，每批 {settings['batch_size']} 个，"
            f"批次间隔 {settings['cooldown_seconds'] // 60} 分钟。"
        )
        state["assistant_message"] = assistant_message
        state["messages"].append({"role": "assistant", "content": assistant_message})
        _save_session(session_id, state)
        _ensure_auto_apply_worker(session_id)
        return _session(session_id)

    if attempted >= settings["total_limit"]:
        assistant_message = (
            f"本轮总投递上限 {settings['total_limit']} 个已经完成，当前没有待投递队列。"
            "如果还要继续，请先在右侧把“总上限”调大，再发送继续投递。"
        )
    else:
        assistant_message = "当前自动投递队列已经为空。需要继续投递时，请先重新筛选一批岗位。"
    automation.update({"status": "completed", "queued_count": 0, "cooling_until": ""})
    state["application_automation"] = automation
    state["assistant_message"] = assistant_message
    state["messages"].append({"role": "assistant", "content": assistant_message})
    _save_session(session_id, state)
    return state


def _enqueue_auto_applications(session_id: str, state: dict) -> None:
    settings = _application_settings(state)
    history_ids = {str(item.get("job_id")) for item in state.get("application_history", []) if item.get("job_id")}
    queued = {
        str(item.get("job_id")): item
        for item in state.get("application_queue", [])
        if item.get("job_id") and item.get("job_id") not in history_ids
    }
    for job in state.get("jobs", []):
        job_id = str(job.get("job_id") or "")
        if job_id and job.get("url") and job_id not in history_ids:
            queued.setdefault(job_id, job)
    remaining_limit = max(0, settings["total_limit"] - len(state.get("application_history", [])))
    state["application_queue"] = list(queued.values())[:remaining_limit]
    state["application_settings"] = settings
    automation = state.get("application_automation") or {}
    automation.update(
        {
            "status": "queued" if state["application_queue"] else "completed",
            "batch_size": settings["batch_size"],
            "cooldown_seconds": settings["cooldown_seconds"],
            "total_limit": settings["total_limit"],
            "queued_count": len(state["application_queue"]),
            "last_error": "",
        }
    )
    state["application_automation"] = automation
    _save_session(session_id, state)
    if state["application_queue"]:
        _ensure_auto_apply_worker(session_id)


def _application_settings(state: dict) -> dict[str, int]:
    stored = state.get("application_settings") or {}
    return {
        "batch_size": max(1, min(10, int(stored.get("batch_size") or AUTO_APPLY_BATCH_SIZE))),
        "total_limit": max(1, min(100, int(stored.get("total_limit") or AUTO_APPLY_TOTAL_LIMIT))),
        "cooldown_seconds": max(0, min(7200, int(stored.get("cooldown_seconds", AUTO_APPLY_COOLDOWN_SECONDS)))),
    }


def _ensure_auto_apply_worker(session_id: str) -> None:
    with _AUTO_APPLY_LOCK:
        current = _AUTO_APPLY_THREADS.get(session_id)
        if current and current.is_alive():
            return
        worker = Thread(target=_run_auto_apply_queue, args=(session_id,), name=f"auto-apply-{session_id}", daemon=True)
        _AUTO_APPLY_THREADS[session_id] = worker
        worker.start()


def _set_chat_active(session_id: str, active: bool) -> None:
    with _CHAT_ACTIVITY_LOCK:
        if active:
            _CHAT_ACTIVE.add(session_id)
            _CHAT_QUIET_UNTIL.pop(session_id, None)
            return
        _CHAT_ACTIVE.discard(session_id)
        _CHAT_QUIET_UNTIL[session_id] = monotonic() + CHAT_AUTOMATION_GRACE_SECONDS


def _wait_for_chat_idle(session_id: str) -> None:
    """Do not start a new visible browser action while a chat turn is answering."""
    while True:
        with _CHAT_ACTIVITY_LOCK:
            active = session_id in _CHAT_ACTIVE
            quiet_until = _CHAT_QUIET_UNTIL.get(session_id, 0.0)
        remaining = quiet_until - monotonic()
        if not active and remaining <= 0:
            return
        sleep(0.2 if active else min(remaining, 0.2))


def _security_verification_error(message: str) -> bool:
    return "安全验证" in message or "确认您是真人" in message or "Security Verification" in message


def _run_auto_apply_queue(session_id: str) -> None:
    while True:
        _wait_for_chat_idle(session_id)
        state = runtime_store.load_session(session_id)
        if not state:
            return
        settings = _application_settings(state)
        queue = list(state.get("application_queue", []))
        remaining_limit = max(0, settings["total_limit"] - len(state.get("application_history", [])))
        queue = queue[:remaining_limit]
        state["application_queue"] = queue
        if not queue:
            automation = state.get("application_automation") or {}
            automation.update({"status": "completed", "queued_count": 0, "cooling_until": ""})
            state["application_automation"] = automation
            _save_session(session_id, state)
            return

        automation = state.get("application_automation") or {}
        cooling_until = _parse_datetime(automation.get("cooling_until"))
        if cooling_until and cooling_until > datetime.now(UTC):
            automation.update({"status": "cooling", "queued_count": len(queue)})
            state["application_automation"] = automation
            _save_session(session_id, state)
            _wait_for_automation_cooldown(session_id)
            continue

        batch = queue[:settings["batch_size"]]
        automation.update(
            {
                "status": "running",
                "batch_size": settings["batch_size"],
                "cooldown_seconds": settings["cooldown_seconds"],
                "total_limit": settings["total_limit"],
                "queued_count": len(queue),
                "cooling_until": "",
            }
        )
        state["application_automation"] = automation
        _save_session(session_id, state)
        for job_data in batch:
            _wait_for_chat_idle(session_id)
            job = _zhilian_job_from_dict(job_data)
            jd_error = ""
            try:
                plan = apply_zhilian_job(job, confirm=True, dry_run=False, session_id=session_id)
                record = {
                    **asdict(plan),
                    "location": job.location,
                    "salary": job.salary,
                    "experience": job.experience,
                    "degree": job.degree,
                    "description": job.description,
                    "description_source": job.description_source,
                    "jd_fetch_error": jd_error,
                    "attempted_at": datetime.now(UTC).isoformat(),
                }
            except Exception as exc:
                if _security_verification_error(str(exc)):
                    latest = runtime_store.load_session(session_id)
                    if not latest:
                        return
                    latest_automation = latest.get("application_automation") or {}
                    latest_automation.update(
                        {
                            "status": "verification_required",
                            "queued_count": len(latest.get("application_queue", [])),
                            "last_error": str(exc),
                            "cooling_until": "",
                        }
                    )
                    latest["application_automation"] = latest_automation
                    _save_session(session_id, latest)
                    return
                record = {
                    "job_id": job.job_id,
                    "title": job.title,
                    "company": job.company,
                    "location": job.location,
                    "salary": job.salary,
                    "experience": job.experience,
                    "degree": job.degree,
                    "description": job.description,
                    "description_source": job.description_source,
                    "jd_fetch_error": jd_error,
                    "url": job.url,
                    "status": "failed",
                    "reason": str(exc),
                    "requires_confirmation": False,
                    "attempted_at": datetime.now(UTC).isoformat(),
                }
            latest = runtime_store.load_session(session_id)
            if not latest:
                return
            history = list(latest.get("application_history", []))
            if not any(str(item.get("job_id")) == job.job_id for item in history):
                history.append(record)
            latest["application_history"] = history
            latest["application_queue"] = [
                item for item in latest.get("application_queue", []) if str(item.get("job_id")) != job.job_id
            ]
            latest["application_plans"] = [record]
            latest["events"] = [
                *[event for event in latest.get("events", []) if event != "tool:apply_zhilian_job"],
                "tool:apply_zhilian_job",
            ]
            latest_automation = latest.get("application_automation") or {}
            latest_automation.update(
                {
                    "status": "running",
                    "queued_count": len(latest["application_queue"]),
                    "last_error": record["reason"] if record["status"] == "failed" else "",
                }
            )
            latest["application_automation"] = latest_automation
            _save_session(session_id, latest)

        latest = runtime_store.load_session(session_id)
        if not latest:
            return
        remaining = latest.get("application_queue", [])
        latest_settings = _application_settings(latest)
        remaining_limit = max(0, latest_settings["total_limit"] - len(latest.get("application_history", [])))
        remaining = list(remaining)[:remaining_limit]
        latest["application_queue"] = remaining
        latest_automation = latest.get("application_automation") or {}
        if remaining:
            cooldown_seconds = latest_settings["cooldown_seconds"]
            cooling_until = datetime.fromtimestamp(datetime.now(UTC).timestamp() + cooldown_seconds, UTC)
            latest_automation.update(
                {
                    "status": "cooling",
                    "batch_size": latest_settings["batch_size"],
                    "cooldown_seconds": cooldown_seconds,
                    "total_limit": latest_settings["total_limit"],
                    "queued_count": len(remaining),
                    "cooling_until": cooling_until.isoformat(),
                }
            )
            latest["application_automation"] = latest_automation
            _save_session(session_id, latest)
            _wait_for_automation_cooldown(session_id)
            continue
        latest_automation.update({"status": "completed", "queued_count": 0, "cooling_until": ""})
        latest["application_automation"] = latest_automation
        _save_session(session_id, latest)
        return


def _wait_for_automation_cooldown(session_id: str) -> None:
    while True:
        state = runtime_store.load_session(session_id)
        if not state:
            return
        cooling_until = _parse_datetime((state.get("application_automation") or {}).get("cooling_until"))
        if not cooling_until:
            return
        remaining = (cooling_until - datetime.now(UTC)).total_seconds()
        if remaining <= 0:
            return
        sleep(min(1.0, remaining))


def _parse_datetime(value: object) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    except ValueError:
        return None


def _ensure_session_alias_from_message(state: dict, message: str) -> None:
    if state.get("alias"):
        return
    compact = "".join(str(message or "").split())
    if compact:
        state["alias"] = compact[:2]


def _application_status_payload(state: dict) -> dict:
    history = list(state.get("application_history", []))
    successful = [item for item in history if item.get("status") in {"submitted", "already_submitted"}]
    return {
        "total_applied": len(successful),
        "history": successful,
        "attempted_count": len(history),
        "automation": state.get("application_automation") or {"status": "idle", "queued_count": 0},
        "settings": {
            **_application_settings(state),
            "cooldown_minutes": _application_settings(state)["cooldown_seconds"] // 60,
        },
    }


def _zhilian_job_from_dict(data: dict) -> ZhilianJob:
    allowed = ZhilianJob.__dataclass_fields__.keys()
    return ZhilianJob(**{key: data.get(key) for key in allowed if key in data})


def _grounded_application_reply(plans: list[dict]) -> str:
    lines = ["已按你勾选的岗位执行投递："]
    for index, plan in enumerate(plans, start=1):
        lines.append(
            f"{index}. {plan.get('title', '未知岗位')}｜{plan.get('company', '未知公司')}｜"
            f"状态：{plan.get('status', 'unknown')}"
        )
    return "\n".join(lines)


def _reset_turn_outputs(state: dict) -> dict:
    return {
        **state,
        "jobs": [],
        "application_plans": [],
        "selected_job_ids": [],
        "confirm_apply": False,
        "events": [],
    }


def _agent_response(session_id: str, state: dict, include_messages: bool = False) -> dict:
    payload = {
        "session_id": session_id,
        "title": state.get("alias") or "",
        "alias": state.get("alias", ""),
        "created_at": state.get("created_at", ""),
        "updated_at": state.get("updated_at", ""),
        "assistant_message": state.get("assistant_message", ""),
        "preferences": state.get("preferences", {}),
        "resume_profile": state.get("resume_profile", {}),
        "jobs": state.get("jobs", []),
        "application_plans": state.get("application_plans", []),
        "events": state.get("events", []),
        "dry_run": state.get("dry_run", True),
        "framework": "LangGraph" if job_agent.graph else "LangGraph-compatible fallback",
        "llm_runtime": state.get("llm_runtime", {}),
        "zhilian_login": _zhilian_login_from_state(state),
        "application_status": _application_status_payload(state),
    }
    if include_messages:
        payload["messages"] = [
            message for message in state.get("messages", [])
            if message.get("role") in {"user", "assistant"}
        ]
        payload["uploaded_files"] = state.get("uploaded_files", [])
    return payload


def _preflight_payload(state: dict, login: dict) -> dict:
    has_resume = bool(state.get("resume_profile", {}).get("raw_text") or state.get("resume_text"))
    zhilian_logged_in = bool(login.get("logged_in"))
    missing = []
    if not has_resume:
        missing.append("resume")
    if not zhilian_logged_in:
        missing.append("zhilian_login")
    return {
        "ready": not missing,
        "has_resume": has_resume,
        "zhilian_logged_in": zhilian_logged_in,
        "missing": missing,
        "zhilian": login,
        "message": _preflight_message({"missing": missing, "zhilian": login}),
    }


def _preflight_message(preflight: dict) -> str:
    missing = set(preflight.get("missing", []))
    parts = []
    if "resume" in missing:
        parts.append("请先上传本会话要使用的简历 PDF。系统会根据简历判断适合的求职方向。")
    if "zhilian_login" in missing:
        parts.append("请在弹出的智联招聘窗口完成登录/注册；每个会话使用独立浏览器数据，不会复用其他会话 cookie。")
    if not parts:
        return "本会话已具备简历和智联登录态，可以开始告诉我城市、薪资等求职偏好。"
    return "开始前需要先完成准备：" + " ".join(parts)


def _zhilian_login_from_state(state: dict) -> dict:
    login = state.get("zhilian_login") or {}
    return {
        "logged_in": bool(login.get("logged_in")),
        "reason": login.get("reason", ""),
        "checked_at": login.get("checked_at", ""),
        "url": login.get("url", ""),
        "profile_dir": login.get("profile_dir", ""),
    }


def _set_zhilian_login(state: dict, login: dict) -> None:
    from datetime import UTC, datetime

    state["zhilian_login"] = {
        "logged_in": bool(login.get("logged_in")),
        "reason": login.get("reason", ""),
        "checked_at": datetime.now(UTC).isoformat(),
        "url": login.get("url", ""),
        "profile_dir": login.get("profile_dir", ""),
    }


def _redact_llm_config(config: dict) -> dict:
    if not config:
        return {}
    redacted = {key: value for key, value in config.items() if key != "api_key"}
    redacted["api_key_set"] = bool(config.get("api_key"))
    return redacted
