from __future__ import annotations

from dataclasses import asdict

from app.agent_graph import LangGraphJobAgent, initial_agent_state, merge_user_message
from app.llm import LLMError, OpenAICompatibleLLM
from app.models import JobPreferences, ResumeProfile, ZhilianJob
from app import zhilian_tools
from app.zhilian_tools import apply_zhilian_job, extract_preferences, missing_preference_fields, search_zhilian_jobs


class _FakeSearchPage:
    def __init__(self, url: str, input_value: str) -> None:
        self.url = url
        self._input_value = input_value

    def locator(self, selector: str):
        return _FakeLocator(self._input_value)


class _FakeLocator:
    @property
    def first(self):
        return self

    def __init__(self, input_value: str) -> None:
        self._input_value = input_value

    def count(self) -> int:
        return 1

    def nth(self, index: int):
        return self

    def is_visible(self, timeout: int = 0) -> bool:
        return True

    def is_enabled(self, timeout: int = 0) -> bool:
        return True

    def bounding_box(self, timeout: int = 0) -> dict:
        return {"x": 0, "y": 0, "width": 300, "height": 40}

    def get_attribute(self, name: str) -> str:
        if name == "placeholder":
            return "输入职位、公司等搜索"
        return ""

    def input_value(self, timeout: int = 0) -> str:
        return self._input_value


def test_real_jd_reader_clicks_selected_job_card(monkeypatch):
    class DetailLink:
        clicked = False
        target_value = ""

        @property
        def first(self):
            return self

        def evaluate(self, script, timeout=0):
            self.target_value = "_self"

        def click(self, timeout=0):
            self.clicked = True

    class DetailCard:
        def __init__(self, link):
            self.link = link

        def locator(self, selector):
            return self.link

    class DetailPage:
        url = "https://www.zhaopin.com/jobdetail/job-1.htm"

        def wait_for_url(self, pattern, timeout=0):
            return None

        def wait_for_load_state(self, state, timeout=0):
            return None

    link = DetailLink()
    page = DetailPage()
    job = ZhilianJob(
        job_id="job-1",
        title="Python 后端实习生",
        company="测试公司",
        location="成都",
        salary="200元/天",
        url=page.url,
    )
    restored = []
    monkeypatch.setattr(zhilian_tools, "_zhilian_search_results_page", lambda session_id: page)
    monkeypatch.setattr(zhilian_tools, "_bring_page_to_front", lambda page: None)
    monkeypatch.setattr(zhilian_tools, "_is_zhilian_logged_in", lambda page: True)
    monkeypatch.setattr(zhilian_tools, "_find_live_job_card", lambda page, job: DetailCard(link))
    monkeypatch.setattr(zhilian_tools, "_safe_current_url", lambda page: page.url)
    monkeypatch.setattr(zhilian_tools, "_read_job_detail_description", lambda page: "岗位职责：开发 API。岗位要求：熟悉 Python。")
    monkeypatch.setattr(
        zhilian_tools,
        "_restore_search_page_after_detail",
        lambda page, search_url, job: restored.append(job.job_id),
    )

    description = zhilian_tools._fetch_zhilian_job_description_impl(job, session_id="test-session")

    assert link.clicked is True
    assert link.target_value == "_self"
    assert description.startswith("岗位职责")
    assert restored == ["job-1"]


def test_search_results_page_prefers_live_search_page_over_about_blank():
    class Locator:
        def __init__(self, count: int) -> None:
            self._count = count

        def count(self) -> int:
            return self._count

    class Page:
        def __init__(self, url: str, job_count: int) -> None:
            self.url = url
            self.job_count = job_count

        def is_closed(self) -> bool:
            return False

        def locator(self, selector: str):
            return Locator(self.job_count)

    class Context:
        def __init__(self, pages) -> None:
            self.pages = pages

    class Session:
        def __init__(self) -> None:
            self.blank = Page("about:blank", 0)
            self.search = Page("https://www.zhaopin.com/sou/jl801/p1?sl=0", 3)
            self.page = self.blank
            self.context = Context([self.blank, self.search])

        def get_page(self):
            raise AssertionError("已有 context 时不应该新建或返回 about:blank")

    session_id = "about-blank-search"
    safe_id = zhilian_tools._safe_session_id(session_id)
    session = Session()
    zhilian_tools._ZHILIAN_SESSIONS[safe_id] = session
    try:
        page = zhilian_tools._zhilian_search_results_page(session_id)
    finally:
        zhilian_tools._ZHILIAN_SESSIONS.pop(safe_id, None)

    assert page is session.search
    assert session.page is session.search


def test_real_jd_dom_reader_uses_verified_detail_selector():
    class DetailDomPage:
        waited_selector = ""

        def wait_for_selector(self, selector, state="visible", timeout=0):
            self.waited_selector = selector

        def evaluate(self, script, selectors):
            assert selectors[0] == ".describtion-card__detail-content"
            return "岗位内容：\n职责：开发 API。\n要求：熟悉 Python 和 FastAPI。"

    page = DetailDomPage()
    description = zhilian_tools._read_job_detail_description(page)

    assert ".describtion-card__detail-content" in page.waited_selector
    assert "熟悉 Python" in description


def test_zhilian_security_verification_page_is_detected():
    class VerificationPage:
        url = "https://www.zhaopin.com/jobdetail/CC1.htm"

        def title(self):
            return "Security Verification"

        def locator(self, selector):
            class Body:
                def inner_text(self, timeout=0):
                    return "正在验证连接安全性，请勾选下方复选框。确认您是真人 Tencent Cloud EdgeOne"

            return Body()

    assert zhilian_tools._is_security_verification_page(VerificationPage()) is True


def test_preference_collection_does_not_invent_jobs():
    agent = LangGraphJobAgent()
    state = initial_agent_state()
    state["resume_profile"] = asdict(
        ResumeProfile(
            name="Pengpeng",
            raw_text="Python FastAPI RAG LangGraph 项目",
            skills=["python", "fastapi", "rag", "langgraph"],
            projects=["AI Agent 求职助手"],
        )
    )
    state = merge_user_message(state, "我想找上海 Python Agent 实习，薪资 5-8k，可以搜索智联岗位")
    result = agent.invoke(state)

    assert result["preferences"]["cities"] == ["上海"]
    assert result["preferences"]["salary_min"] == 5
    assert result["jobs"] == []
    assert "tool:search_zhilian_jobs" in result["events"]


def test_unknown_city_is_selected_through_other_region_input(monkeypatch):
    class FakeTrigger:
        clicked = False

        def click(self, timeout=0):
            self.clicked = True

    class FakeInput:
        value = ""
        pressed = ""

        def click(self, timeout=0):
            return None

        def fill(self, value, timeout=0):
            self.value = value

        def press(self, key, timeout=0):
            self.pressed = key

    class FakePage:
        def wait_for_selector(self, selector, state="visible", timeout=0):
            return None

        def wait_for_timeout(self, timeout):
            return None

        def wait_for_load_state(self, state, timeout=0):
            return None

    trigger = FakeTrigger()
    city_input = FakeInput()
    monkeypatch.setattr(zhilian_tools, "_city_filter_trigger", lambda page: trigger)
    monkeypatch.setattr(zhilian_tools, "_other_city_input", lambda page: city_input)
    monkeypatch.setattr(zhilian_tools, "_set_input_value_for_framework", lambda locator, value: None)
    monkeypatch.setattr(zhilian_tools, "_click_city_suggestion", lambda page, city: True)

    zhilian_tools._select_search_city(FakePage(), "合肥")

    assert trigger.clicked is True
    assert city_input.value == "合肥"


def test_job_rows_from_wrong_city_are_rejected():
    assert zhilian_tools._job_row_matches_city({"location": "合肥·高新区"}, "合肥") is True
    assert zhilian_tools._job_row_matches_city({"location": "北京·朝阳"}, "合肥") is False


def test_llm_cannot_invent_job_list_without_tool_jobs(monkeypatch):
    def fake_chat(self, messages, system_prompt=""):
        if "规划器" in system_prompt:
            return (
                '{"action":"reply","ready_to_search":false,"missing_fields":["城市"],'
                '"preferences":{},"reason":"还缺城市"}'
            )
        return "已搜索到以下合肥岗位（共3个），请回复编号：1. 虚构公司｜AI实习生"

    monkeypatch.setattr(OpenAICompatibleLLM, "chat", fake_chat)
    state = merge_user_message(initial_agent_state(), "帮我找工作")
    state["llm_config"] = {
        "enabled": True,
        "provider": "deepseek",
        "base_url": "https://api.deepseek.com",
        "api_key": "test-key",
        "model": "deepseek-chat",
    }

    result = LangGraphJobAgent().invoke(state)

    assert "虚构公司" not in result["assistant_message"]
    assert "没有从招聘平台工具读取到真实岗位" in result["assistant_message"]


def test_missing_preference_fields_are_actionable():
    prefs = JobPreferences(cities=[])
    missing = missing_preference_fields(prefs)
    assert "城市" in missing
    assert "期望薪资" in missing
    assert "岗位关键词" not in missing


def test_keywords_are_not_user_required_when_basic_preferences_exist():
    prefs = JobPreferences(cities=["成都"], salary_min=4.35, salary_basis="daily", daily_salary=200, job_type="实习")
    assert missing_preference_fields(prefs) == []


def test_daily_salary_is_structured_and_preserved_across_confirmations():
    prefs = extract_preferences("成都 Python Agent 实习，日薪200，可以换算")

    assert prefs.daily_salary == 200
    assert prefs.salary_basis == "daily"
    assert prefs.salary_min == 4.35

    updated = extract_preferences("可以换算，其他的没有偏好", prefs)

    assert updated.daily_salary == 200
    assert updated.salary_basis == "daily"
    assert updated.salary_min == 4.35
    assert "其他的没有偏好" in updated.extra_requirements


def test_zhilian_apply_requires_confirmation(monkeypatch):
    job = ZhilianJob(
        job_id="dry-zhilian-1",
        title="Python Agent 实习",
        company="Example",
        location="上海",
        salary="5-8k",
    )
    plan = apply_zhilian_job(job, confirm=False)
    assert plan.status == "needs_confirmation"
    assert plan.requires_confirmation is True

    monkeypatch.setattr(
        zhilian_tools,
        "_apply_zhilian_with_playwright",
        lambda job, session_id="default": zhilian_tools.ApplicationPlan(
            job_id=job.job_id,
            title=job.title,
            company=job.company,
            url=job.url,
            status="submitted",
            reason="test",
            requires_confirmation=False,
        ),
    )
    confirmed = apply_zhilian_job(job, confirm=True)
    assert confirmed.status == "submitted"
    assert confirmed.requires_confirmation is False


def test_zhilian_search_uses_live_browser_adapter(monkeypatch):
    prefs = JobPreferences(keywords=["python"], cities=["上海"], salary_min=5, salary_max=8)
    resume = ResumeProfile(
        name="Pengpeng",
        raw_text="Python FastAPI RAG",
        skills=["python", "fastapi", "rag"],
        projects=["LangGraph Agent"],
    )
    calls = []
    monkeypatch.setattr(
        zhilian_tools,
        "_search_zhilian_with_playwright",
        lambda prefs, limit, session_id="default": calls.append((limit, session_id)) or [],
    )
    jobs = search_zhilian_jobs(prefs, resume=resume, limit=2, session_id="test-session")
    assert jobs == []
    assert calls == [(2, "test-session")]


def test_real_search_reply_uses_exact_tool_jobs_without_llm_rewrite(monkeypatch):
    tool_jobs = [
        ZhilianJob(
            job_id="job-a",
            title="AI应用实习生",
            company="新希望化工投资有限公司",
            location="成都",
            salary="150-200元/天",
            url="https://www.zhaopin.com/jobdetail/job-a.htm",
        ),
        ZhilianJob(
            job_id="job-b",
            title="AI应用开发",
            company="天源迪科",
            location="成都",
            salary="150-200元/天",
            url="https://www.zhaopin.com/jobdetail/job-b.htm",
        ),
    ]
    monkeypatch.setattr("app.agent_graph.search_zhilian_jobs", lambda *args, **kwargs: tool_jobs)
    state = initial_agent_state()
    state["resume_profile"] = asdict(
        ResumeProfile(name="Test", raw_text="Python Agent", skills=["python"], projects=[])
    )
    state["preferences"] = asdict(
        JobPreferences(keywords=["Python", "AI Agent"], cities=["成都"], salary_min=3.0, job_type="实习")
    )
    state["application_settings"] = {"batch_size": 2, "cooldown_seconds": 60}
    state = merge_user_message(state, "按这些条件搜索")

    result = LangGraphJobAgent().invoke(state)

    assert [job["job_id"] for job in result["jobs"]] == ["job-a", "job-b"]
    assert "读取到 2 个岗位并加入自动投递队列" in result["assistant_message"]
    assert "每批投递 2 个" in result["assistant_message"]
    assert "间隔 1 分钟" in result["assistant_message"]
    assert "AI应用实习生" not in result["assistant_message"]
    assert result["llm_runtime"]["grounded"] is True


def test_zhilian_search_keyword_keeps_chinese_job_type_for_input_search():
    prefs = JobPreferences(keywords=["python", "agent"], cities=["成都"], salary_min=4.35, job_type="实习")

    assert zhilian_tools._search_keyword(prefs) == "python agent"


def test_zhilian_search_keyword_keeps_chinese_terms_for_input_search():
    prefs = JobPreferences(keywords=["智能体", "大模型", "实习"], cities=["成都"], salary_min=4.35, job_type="实习")

    assert zhilian_tools._search_keyword(prefs) == "智能体 大模型"


def test_zhilian_search_keyword_never_adds_internship_to_keyword_text():
    prefs = JobPreferences(keywords=["python", "agent", "实习"], cities=["成都"], salary_min=4.35, job_type="")

    assert zhilian_tools._search_keyword(prefs) == "python agent"


def test_zhilian_search_keyword_has_generic_fallback_without_keywords():
    prefs = JobPreferences(keywords=[], cities=["成都"], salary_min=4.35, job_type="实习")

    assert zhilian_tools._search_keyword(prefs) == "岗位"


def test_zhilian_search_keyword_is_limited_to_three_terms():
    prefs = JobPreferences(
        keywords=["Python", "AI Agent", "LangChain", "FastAPI", "RAG"],
        cities=["成都"],
        job_type="实习",
    )

    assert zhilian_tools._search_keyword(prefs) == "Python AI Agent LangChain"


def test_zhilian_keyword_search_page_rejects_homepage_with_filled_input():
    page = _FakeSearchPage("https://www.zhaopin.com/", "python agent 实习")

    assert zhilian_tools._is_keyword_search_page(page, "python agent 实习") is False


def test_zhilian_keyword_search_page_rejects_url_without_visible_keyword_state():
    page = _FakeSearchPage("https://www.zhaopin.com/sou/jl801/kwpython%20agent%20%E5%AE%9E%E4%B9%A0/p1", "")

    assert zhilian_tools._is_keyword_search_page(page, "python agent 实习") is False


def test_zhilian_keyword_search_page_accepts_visible_search_input():
    page = _FakeSearchPage("https://www.zhaopin.com/sou/jl801/p1", "python agent")

    assert zhilian_tools._is_keyword_search_page(page, "python agent") is True


def test_zhilian_keyword_search_page_accepts_keyword_without_internship_filter_text():
    page = _FakeSearchPage("https://www.zhaopin.com/sou/jl801/p1", "python agent")

    assert zhilian_tools._is_keyword_search_page(page, "python agent") is True


def test_zhilian_keyword_search_page_rejects_unrelated_keyword_url():
    page = _FakeSearchPage("https://www.zhaopin.com/sou/jl801/kw034FTC001007G00GVVVG/p1", "")

    assert zhilian_tools._is_keyword_search_page(page, "python agent 实习") is False


def test_zhilian_keyword_search_page_rejects_mojibake_input():
    page = _FakeSearchPage("https://www.zhaopin.com/sou/jl801/kw034FTC001007G00GVVVG/p1", "È›x")

    assert zhilian_tools._is_keyword_search_page(page, "python agent 实习") is False


def test_zhilian_search_restore_url_drops_et_only():
    url = "https://www.zhaopin.com/sou/jl801/kwPython/p1?et=4&sl=5&foo=bar"

    cleaned = zhilian_tools._search_results_url_without_et(url)

    assert "et=4" not in cleaned
    assert "sl=5" in cleaned
    assert "foo=bar" in cleaned
    assert "/sou/jl801/kwPython/p1" in cleaned


def test_complete_requirements_generate_keywords_from_resume_and_search():
    agent = LangGraphJobAgent()
    state = initial_agent_state()
    state["resume_profile"] = asdict(
        ResumeProfile(
            name="Pengpeng",
            raw_text="Agent FastAPI LangChain 项目",
            skills=["agent", "api", "docker", "fastapi", "git", "langchain"],
            projects=["Python Agent 求职助手"],
        )
    )
    state["preferences"] = asdict(
        JobPreferences(cities=["成都"], salary_min=4.35, salary_basis="daily", daily_salary=200, job_type="实习")
    )
    state = merge_user_message(state, "开始吧")

    result = agent.invoke(state)

    assert result["preferences"]["keywords"]
    assert "agent" in result["preferences"]["keywords"]
    assert "tool:search_zhilian_jobs" in result["events"]


def test_start_message_uses_resume_keywords_without_asking_user():
    agent = LangGraphJobAgent()
    state = initial_agent_state()
    state["resume_profile"] = asdict(
        ResumeProfile(
            name="Pengpeng",
            raw_text="Agent FastAPI LangChain 项目",
            skills=["agent", "fastapi", "langchain"],
            projects=["Python Agent 求职助手"],
        )
    )
    state["preferences"] = asdict(
        JobPreferences(cities=["成都"], salary_min=4.35, salary_basis="daily", daily_salary=200, job_type="实习")
    )
    state = merge_user_message(state, "开始吧")

    result = agent.invoke(state)

    assert result["preferences"]["keywords"]
    assert "agent" in result["preferences"]["keywords"]
    assert "tool:search_zhilian_jobs" in result["events"]


def test_generic_resume_direction_generates_non_python_keywords():
    agent = LangGraphJobAgent()
    state = initial_agent_state()
    state["resume_profile"] = asdict(
        ResumeProfile(
            name="Candidate",
            raw_text="求职方向：市场营销 品牌运营\n有校园活动策划、用户调研和新媒体内容运营经历。",
            skills=[],
            projects=["校园品牌活动策划"],
        )
    )
    state["preferences"] = asdict(
        JobPreferences(cities=["上海"], salary_min=5, salary_basis="monthly", job_type="实习")
    )
    state = merge_user_message(state, "按我的简历方向找")

    result = agent.invoke(state)

    assert result["preferences"]["keywords"]
    assert "python" not in [keyword.lower() for keyword in result["preferences"]["keywords"]]
    assert any(keyword in result["preferences"]["keywords"] for keyword in ["市场营销", "品牌运营", "新媒体运营"])
    assert "tool:search_zhilian_jobs" in result["events"]


def test_resume_can_infer_internship_type_without_user_repeating_it():
    agent = LangGraphJobAgent()
    state = initial_agent_state()
    state["resume_profile"] = asdict(
        ResumeProfile(
            name="Candidate",
            raw_text="求职方向：财务助理实习\n在校本科，会计学专业，熟悉财务报表整理。",
            skills=[],
            projects=["财务分析课程项目"],
        )
    )
    state["preferences"] = asdict(JobPreferences(cities=["广州"], salary_min=3.0, salary_basis="monthly"))
    state = merge_user_message(state, "按简历来")

    result = agent.invoke(state)

    assert result["preferences"]["job_type"] == "实习"
    assert result["preferences"]["keywords"]
    assert "tool:search_zhilian_jobs" in result["events"]


def test_agree_to_default_keywords_triggers_search(monkeypatch):
    def planner_chat(self, messages, system_prompt=""):
        if "规划器" in system_prompt:
            return """
            {
              "ready_to_search": true,
              "missing_fields": [],
              "preferences": {
                "keywords": ["python", "agent", "langchain"],
                "cities": ["成都"],
                "salary_min": 4.35,
                "salary_max": null,
                "salary_basis": "daily",
                "daily_salary": 200,
                "job_type": "实习",
                "remote": null,
                "extra_requirements": "同意默认关键词"
              },
              "reason": "用户同意使用默认关键词"
            }
            """
        return "模型回复"

    agent = LangGraphJobAgent()
    state = initial_agent_state()
    state["llm_config"] = {
        "enabled": True,
        "provider": "deepseek",
        "base_url": "https://api.deepseek.com",
        "api_key": "test-key",
        "model": "deepseek-chat",
    }
    state["resume_profile"] = asdict(
        ResumeProfile(
            name="Pengpeng",
            raw_text="Python FastAPI LangChain Agent 项目",
            skills=["agent", "fastapi", "langchain", "python"],
            projects=["Python Agent 求职助手"],
        )
    )
    state["preferences"] = asdict(
        JobPreferences(cities=["成都"], salary_min=4.35, salary_basis="daily", daily_salary=200, job_type="实习")
    )
    state["messages"].append(
        {
            "role": "assistant",
            "content": "如果同意，我会用简历默认关键词：Python、AI Agent、LangChain、FastAPI。",
        }
    )
    state = merge_user_message(state, "同意")
    monkeypatch.setattr(OpenAICompatibleLLM, "chat", planner_chat)

    result = agent.invoke(state)

    assert result["preferences"]["keywords"]
    assert "tool:search_zhilian_jobs" in result["events"]


def test_affirmation_applies_previous_assistant_minimum_requirements(monkeypatch):
    def planner_chat(self, messages, system_prompt=""):
        if "规划器" in system_prompt:
            return """
            {
              "ready_to_search": true,
              "missing_fields": [],
              "preferences": {
                "keywords": ["python", "ai agent"],
                "cities": ["成都"],
                "salary_min": 4.35,
                "salary_max": null,
                "salary_basis": "daily",
                "daily_salary": 200,
                "job_type": "实习",
                "remote": null,
                "extra_requirements": "确认上一轮建议"
              },
              "reason": "用户说没问题，确认了上一轮最小可执行信息"
            }
            """
        return "模型回复"

    agent = LangGraphJobAgent()
    state = initial_agent_state()
    state["llm_config"] = {
        "enabled": True,
        "provider": "deepseek",
        "base_url": "https://api.deepseek.com",
        "api_key": "test-key",
        "model": "deepseek-chat",
    }
    state["resume_profile"] = asdict(
        ResumeProfile(
            name="Pengpeng",
            raw_text="Python FastAPI LangChain Agent 项目",
            skills=["agent", "fastapi", "langchain", "python"],
            projects=["Python Agent 求职助手"],
        )
    )
    state["preferences"] = asdict(JobPreferences(cities=["成都"]))
    state["messages"].append(
        {
            "role": "assistant",
            "content": (
                "请确认：薪资为日薪两百；关键词为 Python AI Agent；"
                "城市成都；类型为实习。如果上面两点没问题，我就开始搜索。"
            ),
        }
    )
    state = merge_user_message(state, "没问题")
    monkeypatch.setattr(OpenAICompatibleLLM, "chat", planner_chat)

    result = agent.invoke(state)

    assert result["preferences"]["daily_salary"] == 200
    assert result["preferences"]["job_type"] == "实习"
    assert "python" in result["preferences"]["keywords"]
    assert "tool:search_zhilian_jobs" in result["events"]


def test_local_explicit_internship_survives_planner_overwrite(monkeypatch):
    def planner_chat(self, messages, system_prompt=""):
        if "规划器" in system_prompt:
            return """
            {
              "ready_to_search": true,
              "missing_fields": [],
              "preferences": {
                "keywords": ["python", "agent"],
                "cities": ["成都"],
                "salary_min": 4.35,
                "salary_max": null,
                "salary_basis": "daily",
                "daily_salary": 200,
                "job_type": "全职",
                "remote": null,
                "extra_requirements": ""
              },
              "reason": "测试规划器错误覆盖岗位类型"
            }
            """
        return "模型回复"

    monkeypatch.setattr(OpenAICompatibleLLM, "chat", planner_chat)
    state = initial_agent_state()
    state["llm_config"] = {
        "enabled": True,
        "provider": "deepseek",
        "base_url": "https://api.deepseek.com",
        "api_key": "test-key",
        "model": "deepseek-chat",
    }
    state["resume_profile"] = asdict(
        ResumeProfile(
            name="Pengpeng",
            raw_text="Python Agent 项目",
            skills=["python", "agent"],
            projects=["Python Agent 求职助手"],
        )
    )
    state = merge_user_message(state, "成都 Python Agent 实习，日薪200")

    result = LangGraphJobAgent().invoke(state)

    assert result["preferences"]["job_type"] == "实习"
    assert "tool:zhilian_keyword:python agent" in result["events"]


def test_langgraph_reply_uses_configured_llm(monkeypatch):
    monkeypatch.setattr(OpenAICompatibleLLM, "chat", lambda self, messages, system_prompt="": "这是 LLM 生成的求职回复。")
    state = merge_user_message(initial_agent_state(), "你好，请先介绍一下你能做什么")
    state["llm_config"] = {
        "enabled": True,
        "provider": "deepseek",
        "base_url": "https://api.deepseek.com",
        "api_key": "test-key",
        "model": "deepseek-chat",
    }

    result = LangGraphJobAgent().invoke(state)

    assert result["assistant_message"] == "这是 LLM 生成的求职回复。"
    assert result["messages"][-1] == {"role": "assistant", "content": "这是 LLM 生成的求职回复。"}
    assert result["llm_runtime"]["active"] is True
    assert "llm:deepseek/deepseek-chat" in result["events"]


def test_application_status_question_replies_without_searching(monkeypatch):
    calls = []

    def planner_chat(self, messages, system_prompt=""):
        if "规划器" in system_prompt:
            return """
            {
              "action": "reply",
              "ready_to_search": true,
              "missing_fields": [],
              "preferences": {},
              "reason": "用户正在询问投递记录"
            }
            """
        calls.append(messages)
        return "刚刚成功投递了测试公司的后端实习岗位。"

    monkeypatch.setattr(OpenAICompatibleLLM, "chat", planner_chat)
    state = initial_agent_state()
    state["llm_config"] = {
        "enabled": True,
        "provider": "deepseek",
        "base_url": "https://api.deepseek.com",
        "api_key": "test-key",
        "model": "deepseek-chat",
    }
    state["preferences"] = asdict(
        JobPreferences(cities=["成都"], daily_salary=200, salary_basis="daily", job_type="实习", keywords=["后端"])
    )
    state["application_history"] = [
        {"job_id": "job-1", "title": "后端实习", "company": "测试公司", "status": "submitted"}
    ]
    state = merge_user_message(state, "我刚刚投递了哪些？")

    result = LangGraphJobAgent().invoke(state)

    assert result["turn_action"] == "reply"
    assert "tool:search_zhilian_jobs" not in result["events"]
    assert result["assistant_message"] == "刚刚成功投递了测试公司的后端实习岗位。"
    assert calls
    assert "测试公司" in calls[-1][-1]["content"]


def test_status_question_falls_back_to_reply_when_planner_omits_action(monkeypatch):
    def planner_chat(self, messages, system_prompt=""):
        if "规划器" in system_prompt:
            return '{"ready_to_search": true, "missing_fields": [], "preferences": {}, "reason": "旧格式"}'
        return "自动投递仍在继续。"

    monkeypatch.setattr(OpenAICompatibleLLM, "chat", planner_chat)
    state = initial_agent_state()
    state["llm_config"] = {
        "enabled": True,
        "provider": "deepseek",
        "base_url": "https://api.deepseek.com",
        "api_key": "test-key",
        "model": "deepseek-chat",
    }
    state["preferences"] = asdict(
        JobPreferences(cities=["成都"], daily_salary=200, salary_basis="daily", job_type="实习", keywords=["后端"])
    )
    state = merge_user_message(state, "现在投递进度怎么样？")

    result = LangGraphJobAgent().invoke(state)

    assert result["turn_action"] == "reply"
    assert "tool:search_zhilian_jobs" not in result["events"]


def test_force_zhilian_search_survives_defaults_and_overrides_planner_reply(monkeypatch):
    from app.models import ZhilianJob

    def planner_chat(self, messages, system_prompt=""):
        if "规划器" in system_prompt:
            return '{"action": "reply", "ready_to_search": true, "missing_fields": [], "preferences": {}, "reason": "模型误判为回复"}'
        return "不应该走普通回复"

    monkeypatch.setattr(OpenAICompatibleLLM, "chat", planner_chat)
    monkeypatch.setattr(
        "app.agent_graph.search_zhilian_jobs",
        lambda *args, **kwargs: [
            ZhilianJob(
                job_id="job-force",
                title="合肥算法实习生",
                company="测试公司",
                location="合肥",
                salary="200元/天",
                url="https://www.zhaopin.com/jobdetail/job-force.htm",
            )
        ],
    )
    state = initial_agent_state()
    state["llm_config"] = {
        "enabled": True,
        "provider": "deepseek",
        "base_url": "https://api.deepseek.com",
        "api_key": "test-key",
        "model": "deepseek-chat",
    }
    state["preferences"] = asdict(
        JobPreferences(cities=["合肥"], daily_salary=100, salary_basis="daily", job_type="实习", keywords=["算法"])
    )
    state["force_zhilian_search"] = True
    state = merge_user_message(state, "重新搜索开始投递")

    result = LangGraphJobAgent().invoke(state)

    assert "tool:search_zhilian_jobs" in result["events"]
    assert result["jobs"][0]["job_id"] == "job-force"
    assert "读取到 1 个岗位" in result["assistant_message"]


def test_ungrounded_reply_cannot_claim_tool_returned_zero(monkeypatch):
    def planner_chat(self, messages, system_prompt=""):
        if "规划器" in system_prompt:
            return '{"action": "reply", "ready_to_search": true, "missing_fields": [], "preferences": {}, "reason": "测试回复"}'
        return "重新搜索已完成，工具返回 0 个结果。"

    monkeypatch.setattr(OpenAICompatibleLLM, "chat", planner_chat)
    state = initial_agent_state()
    state["llm_config"] = {
        "enabled": True,
        "provider": "deepseek",
        "base_url": "https://api.deepseek.com",
        "api_key": "test-key",
        "model": "deepseek-chat",
    }
    state["preferences"] = asdict(
        JobPreferences(cities=["合肥"], daily_salary=100, salary_basis="daily", job_type="实习", keywords=["算法"])
    )
    state = merge_user_message(state, "重新搜索开始投递")

    result = LangGraphJobAgent().invoke(state)

    assert "tool:search_zhilian_jobs" not in result["events"]
    assert "本轮没有从招聘平台工具读取到真实岗位" in result["assistant_message"]


def test_langgraph_keeps_assistant_question_for_short_confirmation(monkeypatch):
    captured_messages = []
    replies = iter(["请确认是否按日薪200元换算。", "已收到确认，开始搜索。"])

    def capture_chat(self, messages, system_prompt=""):
        if "规划器" in system_prompt:
            return '{"ready_to_search": false, "missing_fields": ["岗位关键词"], "preferences": {}, "reason": "测试中保持追问"}'
        captured_messages.append(messages)
        return next(replies)

    monkeypatch.setattr(OpenAICompatibleLLM, "chat", capture_chat)
    state = merge_user_message(initial_agent_state(), "成都 Python Agent 实习")
    state["llm_config"] = {
        "enabled": True,
        "provider": "deepseek",
        "base_url": "https://api.deepseek.com",
        "api_key": "test-key",
        "model": "deepseek-chat",
    }

    first = LangGraphJobAgent().invoke(state)
    second_state = merge_user_message(first, "确定")
    LangGraphJobAgent().invoke(second_state)

    second_llm_messages = captured_messages[-1]
    assert {"role": "assistant", "content": "请确认是否按日薪200元换算。"} in second_llm_messages
    assert {"role": "user", "content": "确定"} in second_llm_messages


def test_langgraph_does_not_fallback_to_builtin_reply(monkeypatch):
    def fail_chat(self, messages, system_prompt=""):
        raise LLMError("invalid key")

    monkeypatch.setattr(OpenAICompatibleLLM, "chat", fail_chat)
    state = merge_user_message(initial_agent_state(), "你好")
    state["llm_config"] = {
        "enabled": True,
        "provider": "deepseek",
        "base_url": "https://api.deepseek.com",
        "api_key": "bad-key",
        "model": "deepseek-chat",
    }

    result = LangGraphJobAgent().invoke(state)

    assert result["assistant_message"] == ""
    assert result["jobs"] == []
    assert result["llm_runtime"]["active"] is False
