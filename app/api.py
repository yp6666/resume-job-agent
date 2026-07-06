from __future__ import annotations

from dataclasses import asdict
from datetime import UTC, datetime
import json
from pathlib import Path
from threading import RLock, Thread
from time import monotonic, sleep
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agent import InternshipMatchAgent
from .agent_graph import LangGraphJobAgent, _extract_json_object, initial_agent_state, merge_user_message, set_resume_profile
from .job_collector import JobCollector
from .llm import LLMConfig, LLMError, LLMTimeoutError, OpenAICompatibleLLM, identify_provider, provider_options
from .parsers import parse_job_text, parse_resume
from .runtime_store import RuntimeStore
from .search import LocalJobSearchAgent
from .storage import MatchStore
from .models import JobPreferences, ZhilianJob
from .zhilian_tools import (
    apply_zhilian_job,
    check_zhilian_login,
    extract_preferences,
    missing_preference_fields,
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
SUCCESSFUL_APPLICATION_STATUSES = {"submitted", "already_submitted"}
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
    timeout: int = 45


class AgentChatRequest(BaseModel):
    session_id: str = "default"
    message: str = Field(..., min_length=1)
    llm_config: dict | None = None


class ZhilianSearchRequest(BaseModel):
    session_id: str = "default"
    message: str = ""
    limit: int = 5


class ZhilianApplyRequest(BaseModel):
    session_id: str = "default"
    job_ids: list[str] = Field(default_factory=list)
    confirm_apply: bool = False


class RenameSessionRequest(BaseModel):
    alias: str = Field(default="", max_length=40)


class DeleteSessionsRequest(BaseModel):
    session_ids: list[str] = Field(default_factory=list)


class ApplicationSettingsRequest(BaseModel):
    batch_size: int = Field(default=AUTO_APPLY_BATCH_SIZE, ge=1, le=10)
    cooldown_minutes: int = Field(default=AUTO_APPLY_COOLDOWN_SECONDS // 60, ge=0, le=120)


class AgentRunControlRequest(BaseModel):
    action: str = "pause_current_run"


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
    if state.get("application_queue") and automation.get("status") not in {
        "verification_required",
        "paused",
        "browser_closed",
    }:
        _ensure_auto_apply_worker(session_id)
    return _application_status_payload(state)


@app.put("/agent/application-settings/{session_id}")
def agent_application_settings(session_id: str, req: ApplicationSettingsRequest) -> dict:
    state = _session(session_id)
    settings = {
        "batch_size": req.batch_size,
        "cooldown_seconds": req.cooldown_minutes * 60,
    }
    state["application_settings"] = settings
    automation = state.get("application_automation") or {}
    automation.update(
        {
            "batch_size": req.batch_size,
            "cooldown_seconds": req.cooldown_minutes * 60,
            "queued_count": len(state.get("application_queue", [])),
        }
    )
    if automation.get("status") == "cooling":
        automation["cooling_until"] = datetime.fromtimestamp(
            datetime.now(UTC).timestamp() + req.cooldown_minutes * 60,
            UTC,
        ).isoformat()
    state["application_automation"] = automation
    _save_session(session_id, state)
    if state.get("application_queue") and automation.get("status") not in {"paused", "browser_closed"}:
        _ensure_auto_apply_worker(session_id)
    return _application_status_payload(state)


@app.post("/agent/run-control/{session_id}")
def agent_run_control(session_id: str, req: AgentRunControlRequest) -> dict:
    if req.action not in {"pause_current_run", "cancel_current_run"}:
        raise HTTPException(status_code=400, detail="未知的运行控制动作。")
    state = _session(session_id)
    run = state.get("current_run") or {}
    now = datetime.now(UTC).isoformat()
    if not run or run.get("status") not in {"running", "cancelling"}:
        automation = state.get("application_automation") or {}
        if automation.get("status") in {"queued", "running", "cooling"}:
            automation.update(
                {
                    "status": "paused",
                    "paused_at": now,
                    "pause_reason": "用户暂停当前自动化任务",
                    "cooling_until": "",
                    "queued_count": len(state.get("application_queue", [])),
                }
            )
            state["application_automation"] = automation
            state["current_run"] = {
                "run_id": f"run-{uuid.uuid4().hex[:12]}",
                "type": "auto_apply",
                "stage": "paused",
                "status": "cancelled",
                "cancel_requested": True,
                "cancelled_at": now,
                "summary": "用户暂停了自动投递任务。",
            }
            _save_session(session_id, state)
            return {"cancelled": True, "message": "已暂停当前自动投递任务。", "current_run": state["current_run"]}
        return {"cancelled": False, "message": "当前没有正在运行的任务。", "current_run": run}
    run.update({"cancel_requested": True, "status": "cancelling", "cancelled_at": now})
    state["current_run"] = run
    automation = state.get("application_automation") or {}
    if automation.get("status") in {"queued", "running", "cooling"}:
        automation.update(
            {
                "status": "paused",
                "paused_at": now,
                "pause_reason": "用户暂停当前运行",
                "cooling_until": "",
                "queued_count": len(state.get("application_queue", [])),
            }
        )
        state["application_automation"] = automation
    _save_session(session_id, state)
    return {"cancelled": True, "message": "已请求暂停当前操作。", "current_run": run}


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
    run_id = _start_current_run(req.session_id, state, "chat", "classifying_intent")
    try:
        turn_intent = _classify_chat_turn_intent(req.message, state, config_data)
    except LLMTimeoutError as exc:
        _finish_current_run(req.session_id, run_id, "failed", f"模型响应超时：{exc}")
        _raise_llm_timeout(req.session_id, state, req.message, exc)
    paused = _pause_response_if_cancelled(req.session_id, run_id, state, req.message)
    if paused is not None:
        return _agent_response(req.session_id, paused)
    auto_apply_resume = turn_intent == "resume_auto_apply"
    if auto_apply_resume:
        resumed = _resume_auto_apply_turn(req.session_id, state, req.message)
        if resumed is not None:
            _finish_current_run(req.session_id, run_id, "completed", "恢复自动投递队列")
            return _agent_response(req.session_id, resumed)
    state = _reset_turn_outputs(state)
    _ensure_session_alias_from_message(state, req.message)
    state = merge_user_message(state, req.message)
    state["llm_config"] = config_data or {}
    if turn_intent == "search_more_jobs" or (auto_apply_resume and _can_force_next_auto_apply_search(state)):
        state["force_zhilian_search"] = True
    _update_current_run(req.session_id, run_id, "agent_invoking")
    _set_chat_active(req.session_id, True)
    try:
        state = job_agent.invoke(state)
        paused = _pause_response_if_cancelled(req.session_id, run_id, state, req.message)
        if paused is not None:
            return _agent_response(req.session_id, paused)
    except LLMTimeoutError as exc:
        message = f"模型响应超时：{exc}"
        state["assistant_message"] = message
        state["messages"].append({"role": "assistant", "content": message})
        _save_session(req.session_id, state)
        _finish_current_run(req.session_id, run_id, "failed", message)
        raise HTTPException(status_code=504, detail=message) from exc
    except RuntimeError as exc:
        message = str(exc)
        if "浏览器数据目录正在被另一个浏览器进程占用" in message:
            state["assistant_message"] = message
            state["messages"].append({"role": "assistant", "content": message})
            _save_session(req.session_id, state)
            _finish_current_run(req.session_id, run_id, "failed", message)
            raise HTTPException(status_code=409, detail=message) from exc
        if "登录" in message:
            _set_zhilian_login(state, {"logged_in": False, "reason": "智联登录态可能已过期，请重新登录。"})
            _save_session(req.session_id, state)
            _finish_current_run(req.session_id, run_id, "failed", "智联登录态可能已过期")
            raise HTTPException(status_code=428, detail="智联登录态可能已过期，请重新登录。") from exc
        state["assistant_message"] = f"招聘平台工具执行失败：{message}"
        state["messages"].append({"role": "assistant", "content": state["assistant_message"]})
        _save_session(req.session_id, state)
        _finish_current_run(req.session_id, run_id, "failed", state["assistant_message"])
        raise HTTPException(status_code=502, detail=state["assistant_message"]) from exc
    except Exception as exc:
        message = str(exc) or exc.__class__.__name__
        state["assistant_message"] = f"招聘平台工具执行失败：{message}"
        state["messages"].append({"role": "assistant", "content": state["assistant_message"]})
        _save_session(req.session_id, state)
        _finish_current_run(req.session_id, run_id, "failed", state["assistant_message"])
        raise HTTPException(status_code=502, detail=state["assistant_message"]) from exc
    finally:
        _set_chat_active(req.session_id, False)
    state.pop("llm_config", None)
    state.pop("force_zhilian_search", None)
    state = _merge_background_application_state(state, runtime_store.load_session(req.session_id))
    _save_session(req.session_id, state)
    if "tool:search_zhilian_jobs" in state.get("events", []):
        _enqueue_auto_applications(req.session_id, state)
        state = _session(req.session_id)
    _finish_current_run(req.session_id, run_id, "completed", "本轮 Agent 执行完成")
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
    state = job_agent.invoke(state)
    _save_session(req.session_id, state)
    if "tool:search_zhilian_jobs" in state.get("events", []):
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
                session_id=req.session_id,
            )
            for job in selected_jobs
        ]
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=f"智联投递失败：{exc}") from exc
    state["application_plans"] = plans_as_dicts(plans)
    state["selected_job_ids"] = requested_ids
    state["confirm_apply"] = req.confirm_apply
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


def _start_current_run(session_id: str, state: dict, run_type: str, stage: str) -> str:
    run_id = f"run-{uuid.uuid4().hex[:12]}"
    previous_run = state.get("current_run") or {}
    if previous_run:
        state["last_run"] = previous_run
    state["current_run"] = {
        "run_id": run_id,
        "type": run_type,
        "stage": stage,
        "status": "running",
        "cancel_requested": False,
        "started_at": datetime.now(UTC).isoformat(),
    }
    _save_session(session_id, state)
    return run_id


def _update_current_run(session_id: str, run_id: str, stage: str) -> None:
    state = runtime_store.load_session(session_id)
    if not state:
        return
    run = state.get("current_run") or {}
    if run.get("run_id") != run_id:
        return
    run.update({"stage": stage, "status": run.get("status") or "running", "updated_at": datetime.now(UTC).isoformat()})
    state["current_run"] = run
    _save_session(session_id, state)


def _finish_current_run(session_id: str, run_id: str, status: str, summary: str = "") -> None:
    state = runtime_store.load_session(session_id)
    if not state:
        return
    run = state.get("current_run") or {}
    if run.get("run_id") != run_id:
        return
    run.update(
        {
            "status": status,
            "summary": summary,
            "finished_at": datetime.now(UTC).isoformat(),
            "cancel_requested": status == "cancelled" or bool(run.get("cancel_requested")),
        }
    )
    state["current_run"] = run
    _save_session(session_id, state)


def _run_cancel_requested(session_id: str, run_id: str | None = None) -> bool:
    state = runtime_store.load_session(session_id)
    if not state:
        return False
    run = state.get("current_run") or {}
    if run_id and run.get("run_id") != run_id:
        return False
    return bool(run.get("cancel_requested"))


def _pause_response_if_cancelled(session_id: str, run_id: str, state: dict, user_message: str) -> dict | None:
    if not _run_cancel_requested(session_id, run_id):
        return None
    latest = runtime_store.load_session(session_id) or state
    paused_run = latest.get("current_run") or {}
    message = "已暂停当前操作。你可以继续补充需求、询问刚才状态，或让我重新开始。"
    latest = _reset_turn_outputs(latest)
    _ensure_session_alias_from_message(latest, user_message)
    messages = latest.setdefault("messages", [])
    if not messages or messages[-1].get("role") != "user" or messages[-1].get("content") != user_message:
        latest = merge_user_message(latest, user_message)
    latest["assistant_message"] = message
    latest.setdefault("messages", []).append({"role": "assistant", "content": message})
    paused_run.update(
        {
            "status": "cancelled",
            "cancel_requested": True,
            "summary": message,
            "cancelled_at": datetime.now(UTC).isoformat(),
        }
    )
    latest["current_run"] = paused_run
    _save_session(session_id, latest)
    return latest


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
    for key in ("application_history", "application_queue", "application_automation", "application_settings", "current_run", "last_run"):
        if key in latest:
            merged[key] = latest[key]
    return merged


def _classify_chat_turn_intent(message: str, state: dict, config_data: dict | None) -> str:
    llm_intent = _llm_chat_turn_intent(message, state, config_data)
    if llm_intent:
        return llm_intent
    return _fallback_chat_turn_intent(message, state)


def _llm_chat_turn_intent(message: str, state: dict, config_data: dict | None) -> str:
    config = LLMConfig.from_mapping(config_data)
    if not config.usable():
        return ""
    automation = state.get("application_automation") or {}
    context = {
        "user_message": message,
        "has_application_queue": bool(state.get("application_queue")),
        "application_queue_count": len(state.get("application_queue", [])),
        "application_history_count": len(state.get("application_history", [])),
        "application_status": automation.get("status") or "",
        "current_run": state.get("current_run", {}),
        "last_run": state.get("last_run", {}),
        "preferences_ready": _preferences_ready_for_search(state),
        "current_preferences": state.get("preferences", {}),
        "recent_messages": [
            item
            for item in state.get("messages", [])
            if item.get("role") in {"user", "assistant"}
        ][-8:],
    }
    prompt = (
        "请判断用户这一轮话在求职 Agent 中的意图。只返回 JSON。\n"
        "可选 intent：\n"
        "- resume_auto_apply：用户想继续/恢复/加速当前自动投递队列，或表达还要继续投递现有队列。\n"
        "- search_more_jobs：用户想重新找一批、再来几个新岗位、换条件继续筛选，或者当前队列为空但用户想继续投递。\n"
        "- update_preferences：用户在修改城市、薪资、岗位类型、行业、关键词等求职偏好。\n"
        "- status_or_question：用户在问状态、投了哪些、为什么、刚才说了什么、解释某个岗位等。\n"
        "- normal_chat：普通聊天或无明确求职执行意图。\n"
        "如果用户语义模糊，优先根据上下文判断，不要依赖固定关键词。\n"
        "返回格式：{\"intent\":\"...\",\"reason\":\"...\"}\n\n"
        f"上下文：{json.dumps(context, ensure_ascii=False)}"
    )
    try:
        raw = OpenAICompatibleLLM(config).chat(
            [{"role": "user", "content": prompt}],
            system_prompt="你是求职 Agent 的路由器，只做意图分类，不执行招聘动作。",
        )
        decision = _extract_json_object(raw)
    except LLMTimeoutError:
        raise
    except (LLMError, ValueError, KeyError, IndexError, json.JSONDecodeError):
        return ""
    intent = str(decision.get("intent") or "").strip().lower()
    if intent in {"resume_auto_apply", "search_more_jobs", "update_preferences", "status_or_question", "normal_chat"}:
        return intent
    return ""


def _raise_llm_timeout(session_id: str, state: dict, user_message: str, exc: LLMTimeoutError) -> None:
    state = _reset_turn_outputs(state)
    _ensure_session_alias_from_message(state, user_message)
    state = merge_user_message(state, user_message)
    message = f"模型响应超时：{exc}"
    state["assistant_message"] = message
    state["messages"].append({"role": "assistant", "content": message})
    _save_session(session_id, state)
    raise HTTPException(status_code=504, detail=message) from exc


def _fallback_chat_turn_intent(message: str, state: dict) -> str:
    compact = "".join(str(message or "").split()).lower()
    if "投递" in compact and any(token in compact for token in ("继续", "恢复", "接着", "重试")):
        return "resume_auto_apply"
    if any(token in compact for token in ("再来几个", "重新搜索", "再搜", "换一批")):
        return "search_more_jobs" if _preferences_ready_for_search(state) else "normal_chat"
    return ""


def _resume_auto_apply_turn(session_id: str, state: dict, message: str) -> dict | None:
    automation = state.get("application_automation") or {}
    queue = list(state.get("application_queue", []))
    settings = _application_settings(state)
    if not queue and automation.get("status") not in {"completed", "verification_required", "cooling", "queued", "running"}:
        return None
    if not queue and _preferences_ready_for_search(state):
        return None

    state = _reset_turn_outputs(state)
    _ensure_session_alias_from_message(state, message)
    state = merge_user_message(state, message)

    if queue:
        automation.update(
            {
                "status": "queued",
                "queued_count": len(queue),
                "last_error": "",
                "cooling_until": "",
                "batch_size": settings["batch_size"],
                "cooldown_seconds": settings["cooldown_seconds"],
            }
        )
        state["application_automation"] = automation
        assistant_message = (
            f"已继续自动投递队列，剩余 {len(queue)} 个岗位；"
            f"每批 {settings['batch_size']} 个，批次间隔 {settings['cooldown_seconds'] // 60} 分钟。"
        )
        state["assistant_message"] = assistant_message
        state["messages"].append({"role": "assistant", "content": assistant_message})
        _save_session(session_id, state)
        _ensure_auto_apply_worker(session_id)
        return _session(session_id)

    assistant_message = "当前自动投递队列已经为空。需要继续投递时，我会根据你的偏好重新筛选一批岗位。"
    automation.update({"status": "completed", "queued_count": 0, "cooling_until": ""})
    state["application_automation"] = automation
    state["assistant_message"] = assistant_message
    state["messages"].append({"role": "assistant", "content": assistant_message})
    _save_session(session_id, state)
    return state


def _can_force_next_auto_apply_search(state: dict) -> bool:
    if state.get("application_queue"):
        return False
    return _preferences_ready_for_search(state)


def _preferences_ready_for_search(state: dict) -> bool:
    try:
        prefs = JobPreferences(**state.get("preferences", {}))
    except TypeError:
        return False
    return not missing_preference_fields(prefs)


def _enqueue_auto_applications(session_id: str, state: dict) -> dict[str, int]:
    settings = _application_settings(state)
    history = list(state.get("application_history", []))
    successful_ids = {
        str(item.get("job_id"))
        for item in history
        if item.get("job_id") and item.get("status") in SUCCESSFUL_APPLICATION_STATUSES
    }
    failed_ids = {
        str(item.get("job_id"))
        for item in history
        if item.get("job_id") and item.get("status") not in SUCCESSFUL_APPLICATION_STATUSES
    }
    queued = {
        str(item.get("job_id")): item
        for item in state.get("application_queue", [])
        if item.get("job_id") and item.get("job_id") not in successful_ids
    }
    previous_queue_ids = set(queued)
    candidate_ids: set[str] = set()
    for job in state.get("jobs", []):
        job_id = str(job.get("job_id") or "")
        if not job_id or not job.get("url"):
            continue
        candidate_ids.add(job_id)
        if job_id not in successful_ids:
            queued.setdefault(job_id, job)
    state["application_queue"] = list(queued.values())
    state["application_settings"] = settings
    stats = {
        "searched_count": len(candidate_ids),
        "queued_count": len(state["application_queue"]),
        "added_count": len(set(queued) - previous_queue_ids),
        "skipped_success_count": len(candidate_ids & successful_ids),
        "retry_failed_count": len(candidate_ids & failed_ids - successful_ids),
    }
    automation = state.get("application_automation") or {}
    automation.update(
        {
            "status": "queued" if state["application_queue"] else "completed",
            "batch_size": settings["batch_size"],
            "cooldown_seconds": settings["cooldown_seconds"],
            "queued_count": len(state["application_queue"]),
            "last_error": "",
            "last_enqueue": stats,
        }
    )
    state["application_automation"] = automation
    if candidate_ids:
        state["assistant_message"] = _enqueue_summary_message(stats, settings)
        messages = state.setdefault("messages", [])
        if messages and messages[-1].get("role") == "assistant":
            messages[-1]["content"] = state["assistant_message"]
        else:
            messages.append({"role": "assistant", "content": state["assistant_message"]})
    _save_session(session_id, state)
    if state["application_queue"]:
        _ensure_auto_apply_worker(session_id)
    return stats


def _enqueue_summary_message(stats: dict[str, int], settings: dict[str, int]) -> str:
    cooldown_minutes = settings["cooldown_seconds"] // 60
    cooldown_text = "不休息" if cooldown_minutes == 0 else f"批次间隔 {cooldown_minutes} 分钟"
    parts = [
        f"已完成智联筛选，读取到 {stats['searched_count']} 个岗位。",
        f"本轮新增入队 {stats['added_count']} 个，当前队列共 {stats['queued_count']} 个；",
        f"每批投递 {settings['batch_size']} 个，{cooldown_text}。",
    ]
    if stats["skipped_success_count"]:
        parts.append(f"已成功投递过的 {stats['skipped_success_count']} 个岗位已跳过。")
    if stats["retry_failed_count"]:
        parts.append(f"之前失败过的 {stats['retry_failed_count']} 个岗位会重新尝试，不会因为失败历史被跳过。")
    return "".join(parts)


def _application_settings(state: dict) -> dict[str, int]:
    stored = state.get("application_settings") or {}
    return {
        "batch_size": max(1, min(10, int(stored.get("batch_size") or AUTO_APPLY_BATCH_SIZE))),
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


def _browser_session_lost_error(message: str) -> bool:
    markers = (
        "浏览器页面已关闭",
        "搜索页已关闭",
        "搜索页已丢失",
        "搜索结果页",
        "没有保留的智联搜索结果页",
        "TargetClosedError",
        "Target page, context or browser has been closed",
        "Browser has been closed",
        "Context has been closed",
    )
    return any(marker in message for marker in markers)


def _run_auto_apply_queue(session_id: str) -> None:
    run_id = ""
    while True:
        _wait_for_chat_idle(session_id)
        state = runtime_store.load_session(session_id)
        if not state:
            return
        settings = _application_settings(state)
        queue = list(state.get("application_queue", []))
        state["application_queue"] = queue
        automation = state.get("application_automation") or {}
        if automation.get("status") == "paused":
            return
        if not queue:
            automation.update({"status": "completed", "queued_count": 0, "cooling_until": ""})
            state["application_automation"] = automation
            _save_session(session_id, state)
            if run_id:
                _finish_current_run(session_id, run_id, "completed", "自动投递队列已完成")
            return

        if not run_id:
            run_id = _start_current_run(session_id, state, "auto_apply", "preparing_batch")
            state = runtime_store.load_session(session_id) or state
            automation = state.get("application_automation") or {}
        if _pause_auto_apply_if_cancelled(session_id, run_id):
            return
        cooling_until = _parse_datetime(automation.get("cooling_until"))
        if cooling_until and cooling_until > datetime.now(UTC):
            automation.update({"status": "cooling", "queued_count": len(queue)})
            state["application_automation"] = automation
            _save_session(session_id, state)
            _update_current_run(session_id, run_id, "cooling")
            _wait_for_automation_cooldown(session_id)
            continue

        batch = queue[:settings["batch_size"]]
        _update_current_run(session_id, run_id, "applying_batch")
        automation.update(
            {
                "status": "running",
                "batch_size": settings["batch_size"],
                "cooldown_seconds": settings["cooldown_seconds"],
                "queued_count": len(queue),
                "cooling_until": "",
            }
        )
        state["application_automation"] = automation
        _save_session(session_id, state)
        for job_data in batch:
            _wait_for_chat_idle(session_id)
            if _pause_auto_apply_if_cancelled(session_id, run_id):
                return
            job = _zhilian_job_from_dict(job_data)
            jd_error = ""
            try:
                plan = apply_zhilian_job(job, confirm=True, session_id=session_id)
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
                error_message = str(exc)
                if _security_verification_error(error_message):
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
                    _finish_current_run(session_id, run_id, "failed", error_message)
                    return
                if _browser_session_lost_error(error_message):
                    latest = runtime_store.load_session(session_id)
                    if not latest:
                        return
                    latest_automation = latest.get("application_automation") or {}
                    latest_automation.update(
                        {
                            "status": "browser_closed",
                            "queued_count": len(latest.get("application_queue", [])),
                            "last_error": error_message
                            or "智联浏览器或搜索页已关闭，请重新检查登录并搜索岗位后再继续投递。",
                            "cooling_until": "",
                        }
                    )
                    latest["application_automation"] = latest_automation
                    _save_session(session_id, latest)
                    _finish_current_run(session_id, run_id, "failed", latest_automation["last_error"])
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
        remaining = list(remaining)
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
                    "queued_count": len(remaining),
                    "cooling_until": cooling_until.isoformat(),
                }
            )
            latest["application_automation"] = latest_automation
            _save_session(session_id, latest)
            if _pause_auto_apply_if_cancelled(session_id, run_id):
                return
            _wait_for_automation_cooldown(session_id)
            continue
        latest_automation.update({"status": "completed", "queued_count": 0, "cooling_until": ""})
        latest["application_automation"] = latest_automation
        _save_session(session_id, latest)
        _finish_current_run(session_id, run_id, "completed", "自动投递队列已完成")
        return


def _pause_auto_apply_if_cancelled(session_id: str, run_id: str) -> bool:
    if not _run_cancel_requested(session_id, run_id):
        return False
    latest = runtime_store.load_session(session_id)
    if not latest:
        return True
    automation = latest.get("application_automation") or {}
    automation.update(
        {
            "status": "paused",
            "queued_count": len(latest.get("application_queue", [])),
            "cooling_until": "",
            "pause_reason": "用户暂停当前操作",
            "paused_at": datetime.now(UTC).isoformat(),
        }
    )
    latest["application_automation"] = automation
    _save_session(session_id, latest)
    _finish_current_run(session_id, run_id, "cancelled", "用户暂停了自动投递任务")
    return True


def _wait_for_automation_cooldown(session_id: str) -> None:
    while True:
        state = runtime_store.load_session(session_id)
        if not state:
            return
        automation = state.get("application_automation") or {}
        if automation.get("status") == "paused":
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
    successful = [item for item in history if item.get("status") in SUCCESSFUL_APPLICATION_STATUSES]
    return {
        "total_applied": len(successful),
        "history": successful,
        "attempted_count": len(history),
        "automation": state.get("application_automation") or {"status": "idle", "queued_count": 0},
        "current_run": state.get("current_run", {}),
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
