from __future__ import annotations

from dataclasses import asdict
import json
import re
from typing import Any, TypedDict

from .models import JobPreferences, ResumeProfile, ZhilianJob
from .llm import LLMConfig, LLMError, LLMTimeoutError, OpenAICompatibleLLM
from .prompts import JOB_AGENT_PLANNER_PROMPT, JOB_AGENT_SYSTEM_PROMPT, build_agent_planner_prompt, build_agent_reply_prompt
from .zhilian_tools import (
    apply_zhilian_job,
    extract_preferences,
    jobs_as_dicts,
    missing_preference_fields,
    plans_as_dicts,
    search_zhilian_jobs,
    zhilian_search_keyword,
    summarize_preferences,
)

try:
    from langgraph.graph import END, START, StateGraph
except ImportError:  # pragma: no cover - exercised only when dependency is absent locally.
    END = "__end__"
    START = "__start__"
    StateGraph = None


class JobAgentState(TypedDict, total=False):
    messages: list[dict[str, str]]
    resume_text: str
    resume_profile: dict[str, Any]
    preferences: dict[str, Any]
    jobs: list[dict[str, Any]]
    application_plans: list[dict[str, Any]]
    selected_job_ids: list[str]
    confirm_apply: bool
    assistant_message: str
    events: list[str]
    llm_config: dict[str, Any]
    llm_runtime: dict[str, Any]
    preference_decision: dict[str, Any]
    turn_action: str
    session_id: str
    zhilian_login: dict[str, Any]
    alias: str
    created_at: str
    updated_at: str
    uploaded_files: list[dict[str, Any]]
    application_history: list[dict[str, Any]]
    application_queue: list[dict[str, Any]]
    application_automation: dict[str, Any]
    application_settings: dict[str, Any]
    current_run: dict[str, Any]
    last_run: dict[str, Any]
    force_zhilian_search: bool


class LangGraphJobAgent:
    """LangGraph workflow for resume-driven job search and guarded applications."""

    def __init__(self) -> None:
        self.graph = self._build_graph()

    def invoke(self, state: JobAgentState) -> JobAgentState:
        prepared = self._with_defaults(state)
        if self.graph:
            return self.graph.invoke(prepared)
        return self._fallback_invoke(prepared)

    def _build_graph(self) -> Any:
        if StateGraph is None:
            return None
        graph = StateGraph(JobAgentState)
        graph.add_node("collect_preferences", self._collect_preferences)
        graph.add_node("search_zhilian", self._search_zhilian)
        graph.add_node("prepare_applications", self._prepare_applications)
        graph.add_node("reply", self._reply)
        graph.add_edge(START, "collect_preferences")
        graph.add_conditional_edges(
            "collect_preferences",
            self._route_after_preferences,
            {
                "search_zhilian": "search_zhilian",
                "reply": "reply",
            },
        )
        graph.add_edge("search_zhilian", "prepare_applications")
        graph.add_edge("prepare_applications", "reply")
        graph.add_edge("reply", END)
        return graph.compile()

    def _fallback_invoke(self, state: JobAgentState) -> JobAgentState:
        state = self._collect_preferences(state)
        if self._route_after_preferences(state) == "search_zhilian":
            state = self._search_zhilian(state)
            state = self._prepare_applications(state)
        return self._reply(state)

    def _collect_preferences(self, state: JobAgentState) -> JobAgentState:
        messages = state.get("messages", [])
        latest_user_message = _latest_user_message(messages)
        current = _prefs_from_state(state.get("preferences"))
        prefs = extract_preferences(latest_user_message, current)
        locally_extracted = JobPreferences(**asdict(prefs))
        decision = _llm_preference_decision(state, prefs)
        if decision:
            prefs = _merge_planner_preferences(prefs, decision.get("preferences", {}))
            prefs = _preserve_explicit_local_preferences(prefs, locally_extracted)
        else:
            if not prefs.job_type:
                prefs.job_type = _infer_job_type_from_resume(state)
            prefs = _fill_keywords_from_resume_when_ready(prefs, state)
        if not prefs.job_type:
            prefs.job_type = _infer_job_type_from_resume(state)
        if _base_search_requirements_ready(prefs):
            prefs = _fill_keywords_from_resume_when_ready(prefs, state)
        events = [*state.get("events", []), "tool:extract_preferences"]
        if decision:
            events.append("llm:preference_planner")
        turn_action = _turn_action(decision, latest_user_message, _base_search_requirements_ready(prefs))
        return {
            **state,
            "preferences": asdict(prefs),
            "preference_decision": decision or {},
            "turn_action": turn_action,
            "events": events,
        }

    def _route_after_preferences(self, state: JobAgentState) -> str:
        if state.get("force_zhilian_search"):
            return "search_zhilian"
        if state.get("turn_action") == "reply":
            return "reply"
        decision = state.get("preference_decision") or {}
        if decision:
            if decision.get("ready_to_search"):
                return "search_zhilian"
            prefs = _prefs_from_state(state.get("preferences"))
            if _base_search_requirements_ready(prefs):
                return "search_zhilian"
            return "reply"
        prefs = _prefs_from_state(state.get("preferences"))
        missing = missing_preference_fields(prefs)
        if missing:
            return "reply"
        return "search_zhilian"

    def _search_zhilian(self, state: JobAgentState) -> JobAgentState:
        prefs = _prefs_from_state(state.get("preferences"))
        resume = _resume_from_state(state.get("resume_profile"), state.get("resume_text", ""))
        jobs = search_zhilian_jobs(
            prefs,
            resume=resume,
            limit=20,
            session_id=state.get("session_id", "default"),
        )
        events = [*state.get("events", []), "tool:search_zhilian_jobs", f"tool:zhilian_keyword:{zhilian_search_keyword(prefs)}"]
        return {**state, "jobs": jobs_as_dicts(jobs), "events": events}

    def _prepare_applications(self, state: JobAgentState) -> JobAgentState:
        selected_ids = set(state.get("selected_job_ids") or [])
        if not selected_ids:
            return {**state, "application_plans": []}
        jobs = [_job_from_dict(job) for job in state.get("jobs", [])]
        jobs = [job for job in jobs if job.job_id in selected_ids]
        plans = [
            apply_zhilian_job(
                job,
                confirm=state.get("confirm_apply", False),
                session_id=state.get("session_id", "default"),
            )
            for job in jobs[:3]
        ]
        events = [*state.get("events", []), "tool:apply_zhilian_job"]
        return {**state, "application_plans": plans_as_dicts(plans), "events": events}

    def _reply(self, state: JobAgentState) -> JobAgentState:
        prefs = _prefs_from_state(state.get("preferences"))
        missing = _missing_fields_from_state(state, prefs)
        resume_summary = _resume_summary(state.get("resume_profile"))
        prompt_context = build_agent_reply_prompt(
            resume_summary=resume_summary,
            preferences_summary=summarize_preferences(prefs),
            missing_fields=missing,
            search_count=len(state.get("jobs", [])),
        )
        config = LLMConfig.from_mapping(state.get("llm_config"))
        if "tool:search_zhilian_jobs" in state.get("events", []):
            message = _grounded_search_reply(state.get("jobs", []), state.get("application_settings", {}))
            messages = [*state.get("messages", []), {"role": "assistant", "content": message}]
            runtime = config.redacted() if config.usable() else {"provider": "zhilian", "model": "live-results"}
            return {
                **state,
                "messages": messages,
                "assistant_message": message,
                "llm_runtime": {**runtime, "active": True, "grounded": True},
                "events": [*state.get("events", []), "reply:grounded_search_results"],
            }
        if config.usable():
            try:
                context_message = {
                    "role": "user",
                    "content": f"{prompt_context}\n\n工具执行结果：\n{_tool_context(state)}",
                }
                recent_messages = [
                    message
                    for message in state.get("messages", [])
                    if message.get("role") != "system"
                ][-12:]
                message = OpenAICompatibleLLM(config).chat(
                    [*recent_messages, context_message],
                    system_prompt=JOB_AGENT_SYSTEM_PROMPT,
                )
                message = _guard_ungrounded_job_reply(message, state)
                messages = [*state.get("messages", []), {"role": "assistant", "content": message}]
                return {
                    **state,
                    "messages": messages,
                    "assistant_message": message,
                    "llm_runtime": {**config.redacted(), "active": True},
                    "events": [*state.get("events", []), f"llm:{config.provider}/{config.model}"],
                }
            except LLMTimeoutError:
                raise
            except (LLMError, ValueError, KeyError, IndexError) as exc:
                return {
                    **state,
                    "assistant_message": "",
                    "llm_runtime": {**config.redacted(), "active": False, "fallback": str(exc)},
                    "events": [*state.get("events", []), "llm:fallback"],
                }
        return {
            **state,
            "assistant_message": "",
            "llm_runtime": {**config.redacted(), "active": False},
        }

    @staticmethod
    def _with_defaults(state: JobAgentState) -> JobAgentState:
        return {
            "messages": state.get("messages", []),
            "resume_text": state.get("resume_text", ""),
            "resume_profile": state.get("resume_profile", {}),
            "preferences": state.get("preferences", asdict(JobPreferences())),
            "jobs": state.get("jobs", []),
            "application_plans": state.get("application_plans", []),
            "selected_job_ids": state.get("selected_job_ids", []),
            "confirm_apply": state.get("confirm_apply", False),
            "events": state.get("events", []),
            "llm_config": state.get("llm_config", {}),
            "llm_runtime": state.get("llm_runtime", {}),
            "preference_decision": state.get("preference_decision", {}),
            "turn_action": state.get("turn_action", ""),
            "session_id": state.get("session_id", "default"),
            "zhilian_login": state.get("zhilian_login", {}),
            "alias": state.get("alias", ""),
            "created_at": state.get("created_at", ""),
            "updated_at": state.get("updated_at", ""),
            "uploaded_files": state.get("uploaded_files", []),
            "application_history": state.get("application_history", []),
            "application_queue": state.get("application_queue", []),
            "application_automation": state.get("application_automation", {}),
            "application_settings": state.get("application_settings", {}),
            "current_run": state.get("current_run", {}),
            "last_run": state.get("last_run", {}),
            "force_zhilian_search": bool(state.get("force_zhilian_search")),
        }


def initial_agent_state() -> JobAgentState:
    return {
        "messages": [{"role": "system", "content": JOB_AGENT_SYSTEM_PROMPT}],
        "preferences": asdict(JobPreferences()),
        "jobs": [],
        "application_plans": [],
        "selected_job_ids": [],
        "confirm_apply": False,
        "events": [],
        "session_id": "default",
        "application_history": [],
        "application_queue": [],
        "application_automation": {},
        "application_settings": {},
        "current_run": {},
        "last_run": {},
    }


def merge_user_message(state: JobAgentState, message: str) -> JobAgentState:
    messages = [*state.get("messages", []), {"role": "user", "content": message}]
    return {**state, "messages": messages}


def set_resume_profile(state: JobAgentState, profile: ResumeProfile) -> JobAgentState:
    return {
        **state,
        "resume_text": profile.raw_text,
        "resume_profile": asdict(profile),
        "events": [*state.get("events", []), "tool:parse_resume_pdf"],
    }


def _latest_user_message(messages: list[dict[str, str]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user":
            return message.get("content", "")
    return ""


def _fill_keywords_from_resume_when_ready(
    prefs: JobPreferences,
    state: JobAgentState,
) -> JobPreferences:
    if prefs.keywords:
        prefs.keywords = _limit_keywords(prefs.keywords)
        return prefs
    resume_skills = state.get("resume_profile", {}).get("skills", [])
    keywords = _resume_search_keywords(resume_skills)
    if not keywords:
        keywords = _keywords_from_resume_text(state.get("resume_text", ""))
    if not keywords:
        keywords = _keywords_from_resume_text(state.get("resume_profile", {}).get("raw_text", ""))
    if not keywords:
        keywords = [prefs.job_type] if prefs.job_type else []
    if not keywords:
        return prefs
    prefs.keywords = _limit_keywords(keywords)
    note = "岗位关键词已根据简历和求职偏好自动生成。"
    prefs.extra_requirements = f"{prefs.extra_requirements}\n{note}"[-500:] if prefs.extra_requirements else note
    return prefs


def _base_search_requirements_ready(prefs: JobPreferences) -> bool:
    has_salary = prefs.salary_min is not None or prefs.salary_max is not None or prefs.daily_salary is not None
    return bool(prefs.cities and has_salary and prefs.job_type)


def _llm_preference_decision(state: JobAgentState, prefs: JobPreferences) -> dict[str, Any]:
    config = LLMConfig.from_mapping(state.get("llm_config"))
    if not config.usable():
        return {}
    recent_messages = [
        message
        for message in state.get("messages", [])
        if message.get("role") != "system"
    ][-12:]
    prompt = build_agent_planner_prompt(
        resume_summary=_resume_summary(state.get("resume_profile")),
        current_preferences=asdict(prefs),
        recent_messages=recent_messages,
    )
    try:
        raw = OpenAICompatibleLLM(config).chat(
            [{"role": "user", "content": prompt}],
            system_prompt=JOB_AGENT_PLANNER_PROMPT,
        )
        decision = _extract_json_object(raw)
    except LLMTimeoutError:
        raise
    except (LLMError, ValueError, KeyError, IndexError, json.JSONDecodeError):
        return {}
    return {
        "ready_to_search": bool(decision.get("ready_to_search")),
        "action": str(decision.get("action") or "").strip().lower(),
        "missing_fields": _string_list(decision.get("missing_fields")),
        "preferences": decision.get("preferences") if isinstance(decision.get("preferences"), dict) else {},
        "reason": str(decision.get("reason") or ""),
    }


def _turn_action(decision: dict[str, Any], latest_user_message: str, requirements_ready: bool) -> str:
    """Keep conversational turns out of the expensive recruitment-tool branch."""
    action = str(decision.get("action") or "").strip().lower()
    if action in {"reply", "search"}:
        return action
    if _looks_like_conversation_or_status(latest_user_message):
        return "reply"
    return "search" if decision.get("ready_to_search") or requirements_ready else "reply"


def _looks_like_conversation_or_status(message: str) -> bool:
    compact = re.sub(r"\s+", "", message or "").lower()
    status_tokens = (
        "投递了哪些", "投了哪些", "投递记录", "投递情况", "投递进度", "投递状态",
        "投了几个", "投递了几个", "哪些公司", "刚刚说了什么", "刚才说了什么",
        "队列", "进度怎么样", "现在怎么样", "为什么", "怎么回事", "还在投吗",
    )
    return any(token in compact for token in status_tokens)


def _merge_planner_preferences(prefs: JobPreferences, updates: dict[str, Any]) -> JobPreferences:
    data = asdict(prefs)
    allowed = JobPreferences.__dataclass_fields__.keys()
    for key in allowed:
        if key not in updates:
            continue
        value = updates.get(key)
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        if isinstance(value, list) and not value:
            continue
        data[key] = _limit_keywords(value) if key == "keywords" else value
    data["keywords"] = _limit_keywords(data.get("keywords", []))
    return JobPreferences(**data)


def _preserve_explicit_local_preferences(prefs: JobPreferences, local: JobPreferences) -> JobPreferences:
    if local.job_type:
        prefs.job_type = local.job_type
    if local.salary_basis == "daily" and local.daily_salary:
        prefs.salary_basis = local.salary_basis
        prefs.daily_salary = local.daily_salary
        prefs.salary_min = local.salary_min
        prefs.salary_max = local.salary_max
    return prefs


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise json.JSONDecodeError("No JSON object found", cleaned, 0)
    return json.loads(cleaned[start:end + 1])


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if str(item).strip()]


def _limit_keywords(value: Any) -> list[str]:
    keywords: list[str] = []
    for item in _string_list(value):
        keyword = re.sub(r"实习生?|全职", "", item).strip()
        keyword = re.sub(r"\s+", " ", keyword)
        if keyword and keyword.lower() not in [existing.lower() for existing in keywords]:
            keywords.append(keyword)
        if len(keywords) == 3:
            break
    return keywords


def _missing_fields_from_state(state: JobAgentState, prefs: JobPreferences) -> list[str]:
    decision = state.get("preference_decision") or {}
    if decision and not decision.get("ready_to_search"):
        missing = _without_keyword_missing(_string_list(decision.get("missing_fields")))
        if missing:
            return missing
    return missing_preference_fields(prefs)


def _without_keyword_missing(missing: list[str]) -> list[str]:
    return [field for field in missing if field != "岗位关键词"]


def _resume_search_keywords(skills: list[str]) -> list[str]:
    normalized = [str(skill).strip() for skill in skills if str(skill).strip()]
    generic = {"git", "api", "pytest", "docker", "sqlite", "numpy", "pandas"}
    picked = [skill for skill in normalized if skill.lower() not in generic]
    return (picked or normalized)[:3]


def _keywords_from_resume_text(text: str) -> list[str]:
    text = text or ""
    explicit = _explicit_resume_direction(text)
    if explicit:
        return explicit
    lowered = text.lower()
    candidates = [
        ("产品经理", "产品经理"),
        ("产品运营", "产品运营"),
        ("新媒体", "新媒体运营"),
        ("内容运营", "内容运营"),
        ("用户运营", "用户运营"),
        ("电商运营", "电商运营"),
        ("市场营销", "市场营销"),
        ("品牌", "品牌"),
        ("销售", "销售"),
        ("商务", "商务"),
        ("人力资源", "人力资源"),
        ("hr", "人力资源"),
        ("招聘", "招聘"),
        ("会计", "会计"),
        ("财务", "财务"),
        ("审计", "审计"),
        ("金融", "金融"),
        ("银行", "银行"),
        ("证券", "证券"),
        ("法务", "法务"),
        ("法律", "法律"),
        ("行政", "行政"),
        ("设计", "设计"),
        ("ui", "UI设计"),
        ("视觉", "视觉设计"),
        ("医学", "医学"),
        ("临床", "临床"),
        ("护理", "护理"),
        ("教育", "教育"),
        ("教师", "教师"),
        ("python", "python"),
        ("java", "java"),
        ("前端", "前端"),
        ("后端", "后端"),
        ("测试", "测试"),
        ("数据分析", "数据分析"),
        ("数据标注", "数据标注"),
        ("算法", "算法"),
        ("机器学习", "机器学习"),
        ("langgraph", "langgraph"),
        ("langchain", "langchain"),
        ("fastapi", "fastapi"),
        ("rag", "rag"),
        ("agent", "agent"),
        ("智能体", "智能体"),
        ("llm", "llm"),
        ("大模型", "大模型"),
    ]
    picked: list[str] = []
    for needle, keyword in candidates:
        if needle in lowered and keyword not in picked:
            picked.append(keyword)
    return picked[:3]


def _explicit_resume_direction(text: str) -> list[str]:
    directions: list[str] = []
    for pattern in (
        r"(?:求职方向|目标岗位|应聘岗位|期望岗位|意向岗位)[:：\s]*([^\n。；;]{2,40})",
        r"(?:求职意向|职业目标)[:：\s]*([^\n。；;]{2,40})",
    ):
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if not match:
            continue
        raw = match.group(1)
        parts = re.split(r"[,/，、|｜\s]+", raw)
        for part in parts:
            cleaned = re.sub(r"实习生?|全职|岗位|方向|开发实习|（.*?）|\(.*?\)", "", part).strip()
            if len(cleaned) >= 2 and cleaned.lower() not in [item.lower() for item in directions]:
                directions.append(cleaned)
            if len(directions) == 3:
                return directions
    return directions


def _infer_job_type_from_resume(state: JobAgentState) -> str:
    text = " ".join(
        str(value or "")
        for value in (
            state.get("resume_text", ""),
            state.get("resume_profile", {}).get("raw_text", ""),
            state.get("resume_profile", {}).get("education", ""),
            state.get("resume_profile", {}).get("experience", ""),
        )
    )
    lowered = text.lower()
    if any(token in lowered for token in ("实习", "实习生", "intern", "internship", "在校", "应届", "校招")):
        return "实习"
    if any(token in lowered for token in ("全职", "社招", "正式工作")):
        return "全职"
    return ""


def _prefs_from_state(data: dict[str, Any] | None) -> JobPreferences:
    if not data:
        return JobPreferences()
    allowed = JobPreferences.__dataclass_fields__.keys()
    values = {key: data.get(key) for key in allowed if key in data}
    values["keywords"] = _limit_keywords(values.get("keywords", []))
    return JobPreferences(**values)


def _resume_from_state(data: dict[str, Any] | None, raw_text: str) -> ResumeProfile | None:
    if data:
        return ResumeProfile(
            name=data.get("name", "Candidate"),
            raw_text=data.get("raw_text", raw_text),
            skills=data.get("skills", []),
            projects=data.get("projects", []),
            education=data.get("education", ""),
            experience=data.get("experience", ""),
        )
    if raw_text:
        return ResumeProfile(name="Candidate", raw_text=raw_text, skills=[], projects=[])
    return None


def _job_from_dict(data: dict[str, Any]) -> ZhilianJob:
    allowed = ZhilianJob.__dataclass_fields__.keys()
    return ZhilianJob(**{key: data.get(key) for key in allowed if key in data})


def _resume_summary(data: dict[str, Any] | None) -> str:
    if not data:
        return ""
    skills = "、".join(data.get("skills", [])[:6]) or "未识别到技能"
    projects = "；".join(data.get("projects", [])[:2]) or "未识别到项目"
    education = data.get("education") or "未识别到教育经历"
    experience = data.get("experience") or "未识别到工作经历"
    return f"{data.get('name', 'Candidate')}：技能 {skills}；项目 {projects}；教育 {education}；经历 {experience}"


def _tool_context(state: JobAgentState) -> str:
    prefs = _prefs_from_state(state.get("preferences"))
    return json.dumps(
        {
            "preferences": state.get("preferences", {}),
            "missing_fields": missing_preference_fields(prefs),
            "resume_profile": state.get("resume_profile", {}),
            "jobs": state.get("jobs", []),
            "application_plans": state.get("application_plans", []),
            "application_history": state.get("application_history", []),
            "application_automation": state.get("application_automation", {}),
            "application_queue_count": len(state.get("application_queue", [])),
            "current_run": state.get("current_run", {}),
            "last_run": state.get("last_run", {}),
        },
        ensure_ascii=False,
    )


def _application_settings_summary(settings: dict[str, Any] | None) -> tuple[int, int]:
    settings = settings or {}
    batch_size = max(1, min(10, int(settings.get("batch_size") or 5)))
    cooldown_seconds = max(0, min(7200, int(settings.get("cooldown_seconds", 300))))
    return batch_size, cooldown_seconds // 60


def _grounded_search_reply(jobs: list[dict[str, Any]], settings: dict[str, Any] | None = None) -> str:
    if not jobs:
        return "智联本次搜索没有返回岗位。你可以调整城市、薪资或岗位方向后重新搜索。"
    batch_size, cooldown_minutes = _application_settings_summary(settings)
    cooldown_text = "不休息" if cooldown_minutes == 0 else f"间隔 {cooldown_minutes} 分钟"
    return (
        f"已完成智联筛选，读取到 {len(jobs)} 个岗位并加入自动投递队列。"
        f"每批投递 {batch_size} 个，批次{cooldown_text}；"
        "已尝试过的岗位不会重复投递。"
    )


def _guard_ungrounded_job_reply(message: str, state: JobAgentState) -> str:
    """Block fresh job lists that were not backed by the current tool result."""
    if state.get("jobs"):
        return message
    normalized = re.sub(r"\s+", "", str(message or ""))
    fresh_result_markers = (
        "已搜索到以下",
        "搜索到以下",
        "为你找到以下",
        "找到以下岗位",
        "重新搜索已完成",
        "已重新搜索",
        "工具返回0",
        "工具返回 0",
        "返回0个结果",
        "返回 0 个结果",
        "请回复编号",
        "确认要投递的岗位",
        "岗位标题|公司|地点|薪资",
    )
    claims_job_count = bool(re.search(r"(?:搜索到|找到|筛选出|返回)(?:了)?\d+个岗位", normalized))
    if claims_job_count or any(marker in normalized for marker in fresh_result_markers):
        return (
            "本轮没有从招聘平台工具读取到真实岗位，因此我不会生成公司或职位名单。"
            "请重新发起搜索；如果城市不在快捷列表中，我会先在“其他国内外地区”输入并确认城市后再读取结果。"
        )
    return message
