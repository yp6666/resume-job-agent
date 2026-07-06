from __future__ import annotations

import uuid
from pathlib import Path
from threading import Thread

import pytest
from fastapi.testclient import TestClient

from app.api import app


ROOT = Path(__file__).resolve().parents[1]


def test_health_endpoint():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_auto_apply_waits_until_chat_quiet_period_ends(monkeypatch):
    from app import api as api_module

    now = [100.0]
    sleeps = []
    monkeypatch.setattr(api_module, "monotonic", lambda: now[0])

    def fake_sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(api_module, "sleep", fake_sleep)
    monkeypatch.setattr(api_module, "CHAT_AUTOMATION_GRACE_SECONDS", 0.4)
    session_id = "chat-pause-test"

    api_module._set_chat_active(session_id, True)
    api_module._set_chat_active(session_id, False)
    api_module._wait_for_chat_idle(session_id)

    assert sleeps
    assert now[0] >= 100.4


def test_chrome_devtools_probe_is_ignored():
    client = TestClient(app)
    response = client.get("/.well-known/appspecific/com.chrome.devtools.json")
    assert response.status_code == 204


def test_frontend_page_served():
    client = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200
    assert "智能求职助手" in response.text
    assert "id=\"chatForm\"" in response.text
    assert "id=\"resumePdf\"" in response.text
    assert "id=\"agentMessage\"" in response.text
    assert "id=\"automationSettingsForm\"" in response.text
    assert "href=\"/settings\"" in response.text
    assert "class=\"mobile-settings\"" in response.text
    assert "data-workflow-step=\"resume\"" in response.text
    assert "data-workflow-step=\"screening\"" in response.text
    assert "你好，我可以读取你的简历" not in response.text


def test_application_settings_are_persisted_without_trimming_queue(monkeypatch):
    import app.api as api_module
    from app.agent_graph import initial_agent_state

    client = TestClient(app)
    session_id = f"settings-{uuid.uuid4().hex}"
    state = initial_agent_state()
    state["application_queue"] = [{"job_id": f"job-{index}", "url": "https://www.zhaopin.com"} for index in range(5)]
    state["application_history"] = [{"job_id": "done", "status": "submitted"}]
    api_module._save_session(session_id, state)
    monkeypatch.setattr(api_module, "_ensure_auto_apply_worker", lambda session_id: None)

    response = client.put(
        f"/agent/application-settings/{session_id}",
        json={"batch_size": 2, "cooldown_minutes": 1},
    )

    assert response.status_code == 200
    payload = response.json()
    restored = api_module.runtime_store.load_session(session_id)
    assert payload["settings"]["batch_size"] == 2
    assert payload["settings"]["cooldown_minutes"] == 1
    assert len(restored["application_queue"]) == 5
    assert restored["application_settings"]["cooldown_seconds"] == 60
    api_module.runtime_store.delete_session(session_id)


def test_llm_settings_page_served():
    client = TestClient(app)
    response = client.get("/settings")
    assert response.status_code == 200
    assert "LLM 配置" in response.text
    assert "id=\"llmProvider\"" in response.text
    assert "id=\"detectModels\"" in response.text
    assert "id=\"llmApiKey\"" in response.text


def test_frontend_assets_served():
    client = TestClient(app)
    css_response = client.get("/assets/styles.css")
    js_response = client.get("/assets/app.js")
    settings_js_response = client.get("/assets/settings.js")
    assert css_response.status_code == 200
    assert js_response.status_code == 200
    assert settings_js_response.status_code == 200
    assert ".skip-link" in css_response.text
    assert "addEventListener" in js_response.text
    assert "async function streamText" in js_response.text
    assert "function updateWorkflow" in js_response.text


def test_llm_provider_catalog_contains_mainstream_options():
    client = TestClient(app)
    response = client.get("/llm/providers")
    assert response.status_code == 200
    provider_ids = {item["id"] for item in response.json()}
    assert {"deepseek", "openai", "gemini", "qwen", "zhipu", "moonshot", "ollama"} <= provider_ids
    assert "offline" not in provider_ids


def test_match_endpoint():
    client = TestClient(app)
    payload = {
        "candidate_name": "Pengpeng",
        "resume_text": (ROOT / "data/resumes/sample_resume.md").read_text(encoding="utf-8"),
        "job_text": (ROOT / "data/sample_jobs/ai_agent_intern.md").read_text(encoding="utf-8"),
    }
    response = client.post("/match", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["score"] >= 70
    assert "python" in data["matched_skills"]
    assert data["tailored_pitch"]


def test_search_endpoint():
    client = TestClient(app)
    payload = {
        "candidate_name": "Pengpeng",
        "resume_text": (ROOT / "data/resumes/sample_resume.md").read_text(encoding="utf-8"),
        "query": "Python FastAPI RAG intern",
        "top_k": 2,
    }
    response = client.post("/search", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data
    assert "title" in data[0]


def test_llm_identify_without_key_is_safe():
    client = TestClient(app)
    response = client.post(
        "/llm/identify",
        json={
            "provider": "deepseek",
            "base_url": "https://api.deepseek.com",
            "api_key": "",
            "model": "deepseek-chat",
            "enabled": True,
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["provider"] == "deepseek"
    assert data["api_key_set"] is False
    assert data["models"] == []


def test_agent_chat_requires_llm_configuration():
    client = TestClient(app)
    response = client.post(
        "/agent/chat",
        json={
            "session_id": "test-api-agent",
            "message": "我想找上海 Python Agent 实习，薪资 5-8k，请搜索智联岗位",
            "llm_config": {"enabled": True, "provider": "deepseek", "base_url": "", "api_key": "", "model": ""},
        },
    )
    assert response.status_code == 428
    assert "LLM 配置" in response.json()["detail"]


def test_agent_chat_uses_configured_llm_without_builtin_jobs(monkeypatch):
    from app.llm import OpenAICompatibleLLM

    monkeypatch.setattr(OpenAICompatibleLLM, "chat", lambda self, messages, system_prompt="": "模型回复")
    monkeypatch.setattr("app.api.open_zhilian_login", lambda session_id: {"logged_in": True, "reason": "test"})
    client = TestClient(app)
    session_id = f"test-api-configured-{uuid.uuid4().hex}"
    client.post(
        f"/agent/upload-resume?session_id={session_id}",
        files={"file": ("resume.txt", b"Python FastAPI LangGraph Agent", "text/plain")},
    )
    client.post(f"/agent/zhilian-login/{session_id}")
    response = client.post(
        "/agent/chat",
        json={
            "session_id": session_id,
            "message": "你好，请先介绍一下你能做什么",
            "llm_config": {
                "enabled": True,
                "provider": "deepseek",
                "base_url": "https://api.deepseek.com",
                "api_key": "test-key",
                "model": "deepseek-chat",
            },
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["assistant_message"] == "模型回复"
    assert data["jobs"] == []
    assert data["llm_runtime"]["active"] is True
    assert data["zhilian_login"]["logged_in"] is True

    restored = client.get(f"/agent/session/{session_id}")
    assert restored.json()["zhilian_login"]["logged_in"] is True
    assert restored.json()["alias"] == "你好"
    client.delete(f"/agent/session/{session_id}")


def test_agent_chat_does_not_reuse_previous_jobs(monkeypatch):
    from app.api import _save_session
    from app.agent_graph import initial_agent_state
    from app.llm import OpenAICompatibleLLM

    monkeypatch.setattr(OpenAICompatibleLLM, "chat", lambda self, messages, system_prompt="": "本轮没有搜索岗位。")
    client = TestClient(app)
    session_id = f"test-api-no-stale-jobs-{uuid.uuid4().hex}"
    state = initial_agent_state()
    state["resume_text"] = "Python FastAPI LangGraph Agent"
    state["resume_profile"] = {"name": "resume", "raw_text": "Python FastAPI LangGraph Agent", "skills": ["python"]}
    state["zhilian_login"] = {"logged_in": True, "reason": "test"}
    state["jobs"] = [{"job_id": "old", "title": "旧岗位", "company": "旧公司"}]
    state["events"] = ["tool:search_zhilian_jobs"]
    _save_session(session_id, state)

    response = client.post(
        "/agent/chat",
        json={
            "session_id": session_id,
            "message": "我再想想",
            "llm_config": {
                "enabled": True,
                "provider": "deepseek",
                "base_url": "https://api.deepseek.com",
                "api_key": "test-key",
                "model": "deepseek-chat",
            },
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["jobs"] == []
    assert "tool:search_zhilian_jobs" not in data["events"]


def test_agent_chat_resume_auto_apply_uses_existing_queue(monkeypatch):
    import app.api as api_module
    from app.api import _save_session
    from app.agent_graph import initial_agent_state

    client = TestClient(app)
    session_id = f"test-resume-auto-apply-{uuid.uuid4().hex}"
    state = initial_agent_state()
    state["resume_text"] = "Python Agent resume"
    state["resume_profile"] = {"name": "resume", "raw_text": state["resume_text"], "skills": ["python"]}
    state["zhilian_login"] = {"logged_in": True, "reason": "test"}
    state["application_queue"] = [
        {
            "job_id": "job-1",
            "title": "岗位 1",
            "company": "公司 1",
            "location": "成都",
            "salary": "200元/天",
            "url": "https://www.zhaopin.com/jobdetail/job-1.htm",
        }
    ]
    state["application_automation"] = {"status": "verification_required", "last_error": "安全验证"}
    _save_session(session_id, state)
    started = []
    monkeypatch.setattr(api_module, "_ensure_auto_apply_worker", lambda sid: started.append(sid))
    monkeypatch.setattr(api_module, "_llm_chat_turn_intent", lambda message, state, config: "resume_auto_apply")

    def fail_invoke(state):
        raise AssertionError("继续投递不应该重新进入 LangGraph 搜索")

    monkeypatch.setattr(api_module.job_agent, "invoke", fail_invoke)
    response = client.post(
        "/agent/chat",
        json={
            "session_id": session_id,
            "message": "我的意思你继续再投几个",
            "llm_config": {
                "enabled": True,
                "provider": "deepseek",
                "base_url": "https://api.deepseek.com",
                "api_key": "test-key",
                "model": "deepseek-chat",
            },
        },
    )

    assert response.status_code == 200
    data = response.json()
    restored = api_module.runtime_store.load_session(session_id)
    assert "已继续自动投递队列" in data["assistant_message"]
    assert data["events"] == []
    assert restored["application_automation"]["status"] == "queued"
    assert restored["application_automation"]["last_error"] == ""
    assert started == [session_id]
    api_module.runtime_store.delete_session(session_id)


def test_agent_chat_resume_auto_apply_empty_queue_can_search_again(monkeypatch):
    import app.api as api_module
    from app.api import _save_session
    from app.agent_graph import initial_agent_state

    client = TestClient(app)
    session_id = f"test-resume-empty-queue-{uuid.uuid4().hex}"
    state = initial_agent_state()
    state["resume_text"] = "Python Agent resume"
    state["resume_profile"] = {"name": "resume", "raw_text": state["resume_text"], "skills": ["python"]}
    state["zhilian_login"] = {"logged_in": True, "reason": "test"}
    state["application_settings"] = {"batch_size": 3, "cooldown_seconds": 60}
    state["preferences"] = {"cities": ["成都"], "job_type": "实习", "keywords": ["Python"], "daily_salary": 200}
    state["application_history"] = [
        {"job_id": "job-1", "status": "submitted"},
        {"job_id": "job-2", "status": "submitted"},
    ]
    state["application_automation"] = {"status": "completed", "queued_count": 0}
    _save_session(session_id, state)
    monkeypatch.setattr(api_module, "_ensure_auto_apply_worker", lambda sid: None)
    monkeypatch.setattr(api_module, "_enqueue_auto_applications", lambda session_id, state: None)
    monkeypatch.setattr(api_module, "_llm_chat_turn_intent", lambda message, state, config: "resume_auto_apply")

    def fake_invoke(invoked_state):
        assert invoked_state.get("force_zhilian_search") is True
        return {
            **invoked_state,
            "jobs": [],
            "events": [*invoked_state.get("events", []), "tool:search_zhilian_jobs"],
            "assistant_message": "已重新筛选下一批岗位。",
            "messages": [*invoked_state.get("messages", []), {"role": "assistant", "content": "已重新筛选下一批岗位。"}],
            "llm_runtime": {"active": True, "provider": "test", "model": "test"},
        }

    monkeypatch.setattr(api_module.job_agent, "invoke", fake_invoke)
    response = client.post(
        "/agent/chat",
        json={
            "session_id": session_id,
            "message": "继续开始投递",
            "llm_config": {
                "enabled": True,
                "provider": "deepseek",
                "base_url": "https://api.deepseek.com",
                "api_key": "test-key",
                "model": "deepseek-chat",
            },
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["assistant_message"] == "已重新筛选下一批岗位。"
    assert "tool:search_zhilian_jobs" in data["events"]
    api_module.runtime_store.delete_session(session_id)


def test_agent_chat_continue_with_empty_queue_forces_new_search(monkeypatch):
    import app.api as api_module
    from app.api import _save_session
    from app.agent_graph import initial_agent_state
    from app.models import JobPreferences
    from dataclasses import asdict

    client = TestClient(app)
    session_id = f"test-continue-new-search-{uuid.uuid4().hex}"
    state = initial_agent_state()
    state["resume_text"] = "Python Agent resume"
    state["resume_profile"] = {"name": "resume", "raw_text": state["resume_text"], "skills": ["python"]}
    state["zhilian_login"] = {"logged_in": True, "reason": "test"}
    state["preferences"] = asdict(
        JobPreferences(cities=["成都"], daily_salary=200, salary_basis="daily", job_type="实习", keywords=["Python"])
    )
    state["application_settings"] = {"batch_size": 5, "cooldown_seconds": 300}
    state["application_history"] = [{"job_id": "old-job", "status": "submitted"}]
    state["application_automation"] = {"status": "completed", "queued_count": 0}
    _save_session(session_id, state)
    monkeypatch.setattr(api_module, "_enqueue_auto_applications", lambda session_id, state: None)
    monkeypatch.setattr(api_module, "_llm_chat_turn_intent", lambda message, state, config: "search_more_jobs")

    def fake_invoke(invoked_state):
        assert invoked_state.get("force_zhilian_search") is True
        return {
            **invoked_state,
            "jobs": [],
            "events": [*invoked_state.get("events", []), "tool:search_zhilian_jobs"],
            "assistant_message": "已重新筛选下一批岗位。",
            "messages": [*invoked_state.get("messages", []), {"role": "assistant", "content": "已重新筛选下一批岗位。"}],
            "llm_runtime": {"active": True, "provider": "test", "model": "test"},
        }

    monkeypatch.setattr(api_module.job_agent, "invoke", fake_invoke)
    response = client.post(
        "/agent/chat",
        json={
            "session_id": session_id,
            "message": "继续开始投递",
            "llm_config": {
                "enabled": True,
                "provider": "deepseek",
                "base_url": "https://api.deepseek.com",
                "api_key": "test-key",
                "model": "deepseek-chat",
            },
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["assistant_message"] == "已重新筛选下一批岗位。"
    assert "tool:search_zhilian_jobs" in data["events"]
    assert "force_zhilian_search" not in api_module.runtime_store.load_session(session_id)
    api_module.runtime_store.delete_session(session_id)


def test_agent_chat_preflight_blocks_before_resume_and_zhilian_login():
    client = TestClient(app)
    response = client.post(
        "/agent/chat",
        json={
            "session_id": f"test-api-preflight-{uuid.uuid4().hex}",
            "message": "你好，请先介绍一下你能做什么",
            "llm_config": {
                "enabled": True,
                "provider": "deepseek",
                "base_url": "https://api.deepseek.com",
                "api_key": "test-key",
                "model": "deepseek-chat",
            },
        },
    )

    assert response.status_code == 428
    assert "上传本会话" in response.json()["detail"]
    assert "智联招聘" in response.json()["detail"]


def test_agent_session_restore_returns_persisted_messages(monkeypatch):
    from app.llm import OpenAICompatibleLLM

    monkeypatch.setattr(OpenAICompatibleLLM, "chat", lambda self, messages, system_prompt="": "恢复测试回复")
    monkeypatch.setattr("app.api.open_zhilian_login", lambda session_id: {"logged_in": True, "reason": "test"})
    client = TestClient(app)
    session_id = f"test-api-restore-session-{uuid.uuid4().hex}"
    client.post(
        f"/agent/upload-resume?session_id={session_id}",
        files={"file": ("resume.txt", b"Python FastAPI LangGraph Agent", "text/plain")},
    )
    client.post(f"/agent/zhilian-login/{session_id}")
    response = client.post(
        "/agent/chat",
        json={
            "session_id": session_id,
            "message": "你好，请先介绍一下你能做什么",
            "llm_config": {
                "enabled": True,
                "provider": "deepseek",
                "base_url": "https://api.deepseek.com",
                "api_key": "test-key",
                "model": "deepseek-chat",
            },
        },
    )
    assert response.status_code == 200

    restored = client.get(f"/agent/session/{session_id}")

    assert restored.status_code == 200
    messages = restored.json()["messages"]
    assert {"role": "user", "content": "你好，请先介绍一下你能做什么"} in messages
    assert {"role": "assistant", "content": "恢复测试回复"} in messages


def test_agent_session_list_rename_and_delete():
    client = TestClient(app)
    created = client.post("/agent/sessions")
    assert created.status_code == 200
    session_id = created.json()["session_id"]

    listed = client.get("/agent/sessions")
    assert listed.status_code == 200
    assert any(item["session_id"] == session_id for item in listed.json()["sessions"])

    renamed = client.patch(f"/agent/session/{session_id}", json={"alias": "成都 Agent 实习"})
    assert renamed.status_code == 200
    assert renamed.json()["alias"] == "成都 Agent 实习"
    assert renamed.json()["title"] == "成都 Agent 实习"

    restored = client.get(f"/agent/session/{session_id}")
    assert restored.status_code == 200
    assert restored.json()["alias"] == "成都 Agent 实习"

    deleted = client.delete(f"/agent/session/{session_id}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True

    listed_after_delete = client.get("/agent/sessions").json()["sessions"]
    assert all(item["session_id"] != session_id for item in listed_after_delete)


def test_agent_sessions_batch_delete():
    client = TestClient(app)
    first = client.post("/agent/sessions").json()["session_id"]
    second = client.post("/agent/sessions").json()["session_id"]

    deleted = client.post("/agent/sessions/delete", json={"session_ids": [first, second, first]})
    assert deleted.status_code == 200
    assert deleted.json()["count"] == 2

    listed = client.get("/agent/sessions").json()["sessions"]
    listed_ids = {item["session_id"] for item in listed}
    assert first not in listed_ids
    assert second not in listed_ids


def test_zhilian_worker_keeps_browser_tasks_on_one_thread():
    from threading import get_ident

    from app.zhilian_tools import _run_on_zhilian_worker

    worker_thread_ids: list[int] = []

    def submit_task() -> None:
        worker_thread_ids.append(_run_on_zhilian_worker(get_ident))

    first = Thread(target=submit_task)
    second = Thread(target=submit_task)
    first.start()
    second.start()
    first.join()
    second.join()

    assert len(worker_thread_ids) == 2
    assert worker_thread_ids[0] == worker_thread_ids[1]


def test_zhilian_worker_retries_after_playwright_asyncio_loop_error(monkeypatch):
    import app.zhilian_tools as zhilian_tools

    class AliveThread:
        def is_alive(self) -> bool:
            return True

    class BrokenWorker:
        thread = AliveThread()

        def submit(self, fn, *args, **kwargs):
            raise RuntimeError(
                "It looks like you are using Playwright Sync API inside the asyncio loop.\n"
                "Please use the Async API instead."
            )

    class RetryWorker:
        thread = AliveThread()

        def submit(self, fn, *args, **kwargs):
            return fn(*args, **kwargs)

    retry_worker = RetryWorker()
    monkeypatch.setattr(zhilian_tools, "_ZHILIAN_WORKER", BrokenWorker())
    monkeypatch.setattr(zhilian_tools, "_ZhilianWorker", lambda: retry_worker)

    result = zhilian_tools._run_on_zhilian_worker(lambda: "login-ok")

    assert result == "login-ok"
    assert zhilian_tools._ZHILIAN_WORKER is retry_worker


def test_apply_uses_selected_persisted_job_without_research(monkeypatch):
    from app.api import _save_session
    from app.agent_graph import initial_agent_state
    from app.models import ApplicationPlan

    session_id = f"test-apply-stable-{uuid.uuid4().hex}"
    state = initial_agent_state()
    state["resume_text"] = "Python Agent resume"
    state["resume_profile"] = {"name": "resume", "raw_text": state["resume_text"], "skills": ["python"]}
    state["zhilian_login"] = {"logged_in": True, "reason": "test"}
    state["jobs"] = [
        {
            "job_id": "job-a",
            "title": "岗位 A",
            "company": "公司 A",
            "location": "成都",
            "salary": "150元/天",
            "url": "https://www.zhaopin.com/jobdetail/job-a.htm",
        },
        {
            "job_id": "job-b",
            "title": "岗位 B",
            "company": "公司 B",
            "location": "成都",
            "salary": "200元/天",
            "url": "https://www.zhaopin.com/jobdetail/job-b.htm",
        },
    ]
    _save_session(session_id, state)
    called = []

    monkeypatch.setattr("app.api.check_zhilian_login", lambda session_id: {"logged_in": True, "reason": "test"})
    monkeypatch.setattr("app.api.job_agent.invoke", lambda state: pytest.fail("投递时不应重新运行 LangGraph 搜索"))

    def fake_apply(job, confirm, session_id):
        called.append((job.job_id, job.title, job.url, confirm, session_id))
        return ApplicationPlan(
            job_id=job.job_id,
            title=job.title,
            company=job.company,
            url=job.url,
            status="submitted",
            reason="test",
            requires_confirmation=False,
        )

    monkeypatch.setattr("app.api.apply_zhilian_job", fake_apply)
    response = TestClient(app).post(
        "/agent/apply-zhilian",
        json={
            "session_id": session_id,
            "job_ids": ["job-b"],
            "confirm_apply": True,
        },
    )

    assert response.status_code == 200
    assert called == [
        ("job-b", "岗位 B", "https://www.zhaopin.com/jobdetail/job-b.htm", True, session_id)
    ]
    assert response.json()["application_plans"][0]["job_id"] == "job-b"
    assert response.json()["jobs"][1]["job_id"] == "job-b"


def test_auto_apply_batches_are_persisted_and_never_repeat(monkeypatch):
    import app.api as api_module
    from app.api import _application_status_payload, _enqueue_auto_applications, _run_auto_apply_queue, _save_session
    from app.agent_graph import initial_agent_state
    from app.models import ApplicationPlan

    session_id = f"test-auto-apply-{uuid.uuid4().hex}"
    state = initial_agent_state()
    state["resume_text"] = "Python Agent resume"
    state["jobs"] = [
        {
            "job_id": f"job-{index}",
            "title": f"岗位 {index}",
            "company": f"公司 {index}",
            "location": "成都",
            "salary": "200元/天",
            "url": f"https://www.zhaopin.com/jobdetail/job-{index}.htm",
        }
        for index in range(7)
    ]
    state["application_history"] = [
        {
            "job_id": "job-0",
            "title": "岗位 0",
            "company": "公司 0",
            "status": "submitted",
            "attempted_at": "2026-07-05T00:00:00+00:00",
        }
    ]
    _save_session(session_id, state)
    calls = []
    sleeps = []

    monkeypatch.setattr(api_module, "_ensure_auto_apply_worker", lambda session_id: None)
    monkeypatch.setattr(api_module, "AUTO_APPLY_COOLDOWN_SECONDS", 0)
    monkeypatch.setattr(api_module, "sleep", lambda seconds: sleeps.append(seconds))

    def fake_apply(job, confirm, session_id):
        calls.append(job.job_id)
        return ApplicationPlan(
            job_id=job.job_id,
            title=job.title,
            company=job.company,
            url=job.url,
            status="submitted",
            reason="test",
            requires_confirmation=False,
        )

    monkeypatch.setattr(api_module, "apply_zhilian_job", fake_apply)
    _enqueue_auto_applications(session_id, state)
    _run_auto_apply_queue(session_id)

    restored = api_module.runtime_store.load_session(session_id)
    status = _application_status_payload(restored)
    assert calls == [f"job-{index}" for index in range(1, 7)]
    assert len(set(calls)) == 6
    assert sleeps == []
    assert restored["application_queue"] == []
    assert status["total_applied"] == 7
    assert status["automation"]["status"] == "completed"
    api_module.runtime_store.delete_session(session_id)


def test_enqueue_retries_failed_jobs_but_skips_successful(monkeypatch):
    import app.api as api_module
    from app.api import _enqueue_auto_applications, _save_session
    from app.agent_graph import initial_agent_state

    session_id = f"test-retry-failed-{uuid.uuid4().hex}"
    state = initial_agent_state()
    state["jobs"] = [
        {
            "job_id": "job-success",
            "title": "成功岗位",
            "company": "公司 A",
            "location": "合肥",
            "salary": "200元/天",
            "url": "https://www.zhaopin.com/jobdetail/job-success.htm",
        },
        {
            "job_id": "job-failed",
            "title": "失败岗位",
            "company": "公司 B",
            "location": "合肥",
            "salary": "200元/天",
            "url": "https://www.zhaopin.com/jobdetail/job-failed.htm",
        },
        {
            "job_id": "job-new",
            "title": "新岗位",
            "company": "公司 C",
            "location": "合肥",
            "salary": "200元/天",
            "url": "https://www.zhaopin.com/jobdetail/job-new.htm",
        },
    ]
    state["application_history"] = [
        {"job_id": "job-success", "title": "成功岗位", "status": "submitted"},
        {"job_id": "job-failed", "title": "失败岗位", "status": "failed", "reason": "搜索页丢失"},
    ]
    _save_session(session_id, state)
    monkeypatch.setattr(api_module, "_ensure_auto_apply_worker", lambda session_id: None)

    stats = _enqueue_auto_applications(session_id, state)

    restored = api_module.runtime_store.load_session(session_id)
    assert [item["job_id"] for item in restored["application_queue"]] == ["job-failed", "job-new"]
    assert stats["searched_count"] == 3
    assert stats["added_count"] == 2
    assert stats["skipped_success_count"] == 1
    assert stats["retry_failed_count"] == 1
    assert "新增入队 2 个" in restored["assistant_message"]
    assert "失败过的 1 个岗位会重新尝试" in restored["assistant_message"]
    api_module.runtime_store.delete_session(session_id)


def test_auto_apply_pauses_without_consuming_queue_on_security_verification(monkeypatch):
    import app.api as api_module
    from app.api import _enqueue_auto_applications, _run_auto_apply_queue, _save_session
    from app.agent_graph import initial_agent_state

    session_id = f"test-verification-{uuid.uuid4().hex}"
    state = initial_agent_state()
    state["jobs"] = [
        {
            "job_id": "job-sec",
            "title": "岗位",
            "company": "公司",
            "location": "成都",
            "salary": "200元/天",
            "url": "https://www.zhaopin.com/jobdetail/job-sec.htm",
        }
    ]
    _save_session(session_id, state)
    monkeypatch.setattr(api_module, "_ensure_auto_apply_worker", lambda session_id: None)
    monkeypatch.setattr(
        api_module,
        "apply_zhilian_job",
        lambda job, confirm, session_id: (_ for _ in ()).throw(RuntimeError("智联触发安全验证，请确认您是真人")),
    )

    _enqueue_auto_applications(session_id, state)
    _run_auto_apply_queue(session_id)

    restored = api_module.runtime_store.load_session(session_id)
    assert restored["application_automation"]["status"] == "verification_required"
    assert len(restored["application_queue"]) == 1
    assert restored.get("application_history", []) == []
    api_module.runtime_store.delete_session(session_id)


def test_auto_apply_stops_without_consuming_queue_when_browser_closed(monkeypatch):
    import app.api as api_module
    from app.api import _enqueue_auto_applications, _run_auto_apply_queue, _save_session
    from app.agent_graph import initial_agent_state

    session_id = f"test-browser-closed-{uuid.uuid4().hex}"
    state = initial_agent_state()
    state["jobs"] = [
        {
            "job_id": "job-closed",
            "title": "岗位",
            "company": "公司",
            "location": "成都",
            "salary": "200元/天",
            "url": "https://www.zhaopin.com/jobdetail/job-closed.htm",
        }
    ]
    _save_session(session_id, state)
    monkeypatch.setattr(api_module, "_ensure_auto_apply_worker", lambda session_id: None)
    monkeypatch.setattr(
        api_module,
        "apply_zhilian_job",
        lambda job, confirm, session_id: (_ for _ in ()).throw(
            RuntimeError("智联浏览器页面已关闭，请重新点击检查登录并搜索岗位后再继续投递。")
        ),
    )

    _enqueue_auto_applications(session_id, state)
    _run_auto_apply_queue(session_id)

    restored = api_module.runtime_store.load_session(session_id)
    assert restored["application_automation"]["status"] == "browser_closed"
    assert len(restored["application_queue"]) == 1
    assert restored["application_queue"][0]["job_id"] == "job-closed"
    assert restored.get("application_history", []) == []
    api_module.runtime_store.delete_session(session_id)


def test_application_status_does_not_restart_after_browser_closed(monkeypatch):
    import app.api as api_module
    from app.agent_graph import initial_agent_state

    client = TestClient(app)
    session_id = f"test-browser-closed-status-{uuid.uuid4().hex}"
    state = initial_agent_state()
    state["application_queue"] = [{"job_id": "job-closed", "title": "岗位"}]
    state["application_automation"] = {"status": "browser_closed", "queued_count": 1, "last_error": "浏览器关闭"}
    api_module._save_session(session_id, state)
    monkeypatch.setattr(
        api_module,
        "_ensure_auto_apply_worker",
        lambda session_id: (_ for _ in ()).throw(AssertionError("browser_closed 不应自动重启 worker")),
    )

    response = client.get(f"/agent/application-status/{session_id}")

    assert response.status_code == 200
    assert response.json()["automation"]["status"] == "browser_closed"
    api_module.runtime_store.delete_session(session_id)


def test_run_control_pauses_current_run():
    import app.api as api_module
    from app.agent_graph import initial_agent_state

    client = TestClient(app)
    session_id = f"test-run-pause-{uuid.uuid4().hex}"
    state = initial_agent_state()
    state["current_run"] = {"run_id": "run-active", "type": "chat", "stage": "agent_invoking", "status": "running"}
    api_module._save_session(session_id, state)

    response = client.post(f"/agent/run-control/{session_id}", json={"action": "pause_current_run"})

    assert response.status_code == 200
    restored = api_module.runtime_store.load_session(session_id)
    assert response.json()["cancelled"] is True
    assert restored["current_run"]["cancel_requested"] is True
    assert restored["current_run"]["status"] == "cancelling"
    api_module.runtime_store.delete_session(session_id)


def test_run_control_pauses_auto_apply_queue_without_consuming_it(monkeypatch):
    import app.api as api_module
    from app.agent_graph import initial_agent_state

    client = TestClient(app)
    session_id = f"test-auto-pause-control-{uuid.uuid4().hex}"
    state = initial_agent_state()
    state["application_queue"] = [{"job_id": "job-1", "url": "https://www.zhaopin.com/jobdetail/job-1.htm"}]
    state["application_automation"] = {"status": "cooling", "queued_count": 1}
    api_module._save_session(session_id, state)
    monkeypatch.setattr(api_module, "_ensure_auto_apply_worker", lambda session_id: (_ for _ in ()).throw(AssertionError))

    response = client.post(f"/agent/run-control/{session_id}", json={"action": "pause_current_run"})
    status = client.get(f"/agent/application-status/{session_id}")

    assert response.status_code == 200
    restored = api_module.runtime_store.load_session(session_id)
    assert restored["application_automation"]["status"] == "paused"
    assert len(restored["application_queue"]) == 1
    assert status.json()["automation"]["status"] == "paused"
    api_module.runtime_store.delete_session(session_id)


def test_agent_chat_reports_llm_timeout_separately(monkeypatch):
    import app.api as api_module
    from app.agent_graph import initial_agent_state
    from app.llm import LLMTimeoutError

    session_id = f"test-llm-timeout-{uuid.uuid4().hex}"
    state = initial_agent_state()
    state["resume_text"] = "resume"
    state["resume_profile"] = {"name": "Candidate", "raw_text": "resume"}
    state["zhilian_login"] = {"logged_in": True, "reason": "test"}
    api_module._save_session(session_id, state)
    monkeypatch.setattr(
        api_module,
        "_classify_chat_turn_intent",
        lambda *args, **kwargs: (_ for _ in ()).throw(LLMTimeoutError("模型请求在 45 秒后超时，请重试。")),
    )

    response = TestClient(app).post(
        "/agent/chat",
        json={
            "session_id": session_id,
            "message": "合肥，日薪100",
            "llm_config": {
                "enabled": True,
                "provider": "deepseek",
                "base_url": "https://api.deepseek.com",
                "api_key": "test-key",
                "model": "deepseek-chat",
            },
        },
    )

    assert response.status_code == 504
    assert "模型响应超时" in response.json()["detail"]
    assert "招聘平台" not in response.json()["detail"]
    api_module.runtime_store.delete_session(session_id)
