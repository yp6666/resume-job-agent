from __future__ import annotations

import re
from concurrent.futures import Future
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from queue import Queue
from threading import Lock, Thread, get_ident
from typing import Any
from urllib.parse import parse_qsl, urlencode, unquote, urlparse, urlunparse

from pypdf import PdfReader

from .models import ApplicationPlan, JobPreferences, ResumeProfile, ZhilianJob
from .skill_taxonomy import extract_skills


CITY_CODES = {
    "北京": "530",
    "上海": "538",
    "广州": "763",
    "深圳": "765",
    "杭州": "653",
    "南京": "635",
    "苏州": "639",
    "成都": "801",
    "武汉": "736",
    "西安": "854",
    "远程": "530",
}

CITY_FILTER_TRIGGER_SELECTORS = [
    ".content-s__item",
    "a.content-s__item__text",
    ".query-select-comp__content__text",
    "[class*='query-select'] [class*='content'][class*='text']",
    "[class*='city'] [class*='select']",
]
OTHER_CITY_INPUT_SELECTORS = [
    "input[placeholder*='地区名称']",
    "input[placeholder*='城市名称']",
    "input[placeholder*='输入地区']",
]

SALARY_CODES = {
    "0-3k": "0",
    "3-5k": "1",
    "5-8k": "2",
    "8-12k": "3",
    "12-20k": "4",
    "20k+": "5",
}

SEARCH_INPUT_SELECTORS = [
    "input[placeholder*='职位']",
    "input[placeholder*='公司']",
    "input[placeholder*='搜索']",
    "input[placeholder*='岗位']",
    ".query-search__content input",
    ".query-search input",
    ".search input",
    "input[name='kw']",
    "input[name='keyword']",
    "input[id*='kw']",
    "input[id*='search']",
    "input[class*='search'], input[class*='sou'], input[class*='input']",
    "input[type='text']",
]
SEARCH_BUTTON_SELECTORS = [
    "button.query-search__content-button",
    ".query-search__content-button",
    ".query-search__content-button__icon",
    ".query-search__content button",
    ".query-search button",
    "button:has-text('搜索')",
    "a:has-text('搜索')",
    "[role='button']:has-text('搜索')",
    "[aria-label*='搜索']",
    "[title*='搜索']",
    "button[type='submit']",
    "form button",
    "form [role='button']",
    "[class*='search'][class*='btn']",
    "[class*='search'][class*='button']",
    "[class*='btn'][class*='search']",
    "[class*='button'][class*='search']",
    "[class*='submit']",
    "[class*='sou'][class*='btn']",
    "[class*='sou'][class*='button']",
    "[class*='search'] button",
    "[class*='sou'] button",
]

JOB_CARD_SELECTOR = "div.joblist-box__item"
JOB_TITLE_SELECTOR = "a.jobinfo__name"
APPLY_BUTTON_SELECTOR = 'button:has-text("立即投递")'
ZHILIAN_BROWSER_DATA_DIR = Path("data/browser/zhilian")
SMART_MATCH_SELECTORS = [
    "a.listsort__item__a:has-text('智能匹配')",
    "li:has-text('智能匹配') a",
    "text=智能匹配",
]
JOB_TYPE_FILTER_SELECTORS = [
    "a.query-select-comp__content__text:has-text('职位类型')",
    ".query-select-comp__content__text:has-text('职位类型')",
    "text=职位类型",
]
LOGIN_PANEL_SELECTORS = [
    "a.home-header__c-no-login",
    "button:has-text('登录/注册')",
    "button:has-text('登录')",
    "input[placeholder*='手机号']",
    "input[placeholder*='手机']",
    "input[placeholder*='验证码']",
    "#zpPassportWidget",
    ".register__new input",
]
_ZHILIAN_SESSIONS: dict[str, _ZhilianBrowserSession] = {}
_ZHILIAN_SESSION_LOCK = Lock()
_ZHILIAN_WORKER: _ZhilianWorker | None = None
_ZHILIAN_WORKER_LOCK = Lock()


class _ZhilianWorker:
    def __init__(self) -> None:
        self.queue: Queue[tuple[Any, tuple[Any, ...], dict[str, Any], Future]] = Queue()
        self.thread = Thread(target=self._run, name="zhilian-playwright-worker", daemon=True)
        self.thread_id: int | None = None
        self.thread.start()

    def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        future: Future = Future()
        self.queue.put((fn, args, kwargs, future))
        return future.result()

    def _run(self) -> None:
        try:
            import asyncio

            asyncio.set_event_loop(None)
        except Exception:
            pass
        self.thread_id = get_ident()
        while True:
            fn, args, kwargs, future = self.queue.get()
            if future.set_running_or_notify_cancel():
                try:
                    future.set_result(fn(*args, **kwargs))
                except Exception as exc:
                    future.set_exception(exc)


def _run_on_zhilian_worker(fn: Any, *args: Any, **kwargs: Any) -> Any:
    global _ZHILIAN_WORKER
    with _ZHILIAN_WORKER_LOCK:
        if _ZHILIAN_WORKER is None or not _ZHILIAN_WORKER.thread.is_alive():
            _ZHILIAN_WORKER = _ZhilianWorker()
        worker = _ZHILIAN_WORKER
    try:
        return worker.submit(fn, *args, **kwargs)
    except Exception as exc:
        if not _is_playwright_asyncio_loop_error(exc):
            raise
        _forget_zhilian_browser_sessions()
        with _ZHILIAN_WORKER_LOCK:
            if _ZHILIAN_WORKER is worker:
                _ZHILIAN_WORKER = _ZhilianWorker()
            retry_worker = _ZHILIAN_WORKER
        return retry_worker.submit(fn, *args, **kwargs)


def _is_playwright_asyncio_loop_error(exc: Exception) -> bool:
    return "Playwright Sync API inside the asyncio loop" in str(exc)


def _forget_zhilian_browser_sessions() -> None:
    with _ZHILIAN_SESSION_LOCK:
        _ZHILIAN_SESSIONS.clear()


def parse_resume_pdf_bytes(content: bytes, filename: str = "resume.pdf") -> ResumeProfile:
    reader = PdfReader(BytesIO(content))
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    text = "\n".join(pages).strip()
    if not text:
        text = f"{filename}\nPDF 未提取到可读文本，请确认不是纯图片扫描件。"
    name = filename.rsplit(".", 1)[0] or "Candidate"
    return ResumeProfile(
        name=name,
        raw_text=text,
        skills=extract_skills(text),
        projects=_project_lines(text),
    )


def extract_preferences(message: str, current: JobPreferences | None = None) -> JobPreferences:
    prefs = current or JobPreferences()
    text = message.strip()
    lower = text.lower()

    keywords = list(prefs.keywords)
    for token in ("python", "agent", "rag", "fastapi", "langgraph", "llm", "大模型", "智能体"):
        if token in lower and token not in keywords:
            keywords.append(token)
    cities = list(prefs.cities)
    for city in CITY_CODES:
        if city in text and city not in cities:
            cities.append(city)

    salary_min, salary_max = prefs.salary_min, prefs.salary_max
    salary_basis = prefs.salary_basis
    daily_salary = prefs.daily_salary
    daily_match = re.search(
        r"(?:日薪|每天|每日)\s*(\d{2,4})\s*元?|(\d{2,4})\s*(?:元)?\s*/\s*天",
        text,
    )
    if daily_match:
        daily_salary = int(daily_match.group(1) or daily_match.group(2))
        salary_basis = "daily"
        salary_min = round(daily_salary * 21.75 / 1000, 2)
        salary_max = None
    else:
        daily_text_match = re.search(r"(?:日薪|每天|每日)\s*([一二两三四五六七八九十百]{2,6})\s*元?", text)
        if daily_text_match:
            parsed_daily = _simple_chinese_number(daily_text_match.group(1))
            if parsed_daily:
                daily_salary = parsed_daily
                salary_basis = "daily"
                salary_min = round(daily_salary * 21.75 / 1000, 2)
                salary_max = None

    salary_match = re.search(r"(\d+)\s*[kK千]?\s*[-到~]\s*(\d+)\s*[kK千]", text)
    if salary_match:
        salary_min = float(salary_match.group(1))
        salary_max = float(salary_match.group(2))
        salary_basis = "monthly"
    elif not daily_match:
        monthly_yuan = re.search(r"(?:月薪|月薪底限|月薪约|底限约|底薪|薪资)\D{0,6}(\d{4,5})\s*元", text)
        if monthly_yuan:
            salary_min = round(int(monthly_yuan.group(1)) / 1000, 2)
            salary_max = None
            salary_basis = "monthly"
        single_salary = re.search(r"(\d+)\s*[kK千]\s*(以上|起|左右)?", text)
        if single_salary:
            salary_min = float(single_salary.group(1))
            salary_basis = "monthly"

    job_type = prefs.job_type
    if "全职" in text or "校招" in text:
        job_type = "全职"
    if "实习" in text or "intern" in lower:
        job_type = "实习"

    remote = prefs.remote
    if "远程" in text or "remote" in lower:
        remote = True
    if "到岗" in text or "坐班" in text or "线下" in text:
        remote = False

    return JobPreferences(
        keywords=keywords[:3],
        cities=cities[:5],
        salary_min=salary_min,
        salary_max=salary_max,
        salary_basis=salary_basis,
        daily_salary=daily_salary,
        job_type=job_type,
        remote=remote,
        platforms=prefs.platforms or ["zhilian"],
        extra_requirements=_merge_extra_requirements(prefs.extra_requirements, text),
    )


def missing_preference_fields(prefs: JobPreferences) -> list[str]:
    missing = []
    if not prefs.cities:
        missing.append("城市")
    if prefs.salary_min is None and prefs.salary_max is None and prefs.daily_salary is None:
        missing.append("期望薪资")
    if not prefs.job_type:
        missing.append("实习/全职")
    return missing


def summarize_preferences(prefs: JobPreferences) -> str:
    salary = "未填写"
    if prefs.salary_basis == "daily" and prefs.daily_salary:
        salary = f"日薪{prefs.daily_salary}元（约月薪{_format_salary_k(prefs.salary_min)}k）"
    elif prefs.salary_min and prefs.salary_max:
        salary = f"{_format_salary_k(prefs.salary_min)}-{_format_salary_k(prefs.salary_max)}k"
    elif prefs.salary_min:
        salary = f"{_format_salary_k(prefs.salary_min)}k+"
    remote = "远程不限" if prefs.remote is None else ("接受远程" if prefs.remote else "线下/到岗")
    return (
        f"关键词：{', '.join(prefs.keywords) or '未填写'}；"
        f"城市：{', '.join(prefs.cities) or '未填写'}；"
        f"薪资：{salary}；类型：{prefs.job_type or '未填写'}；{remote}"
    )


def search_zhilian_jobs(
    prefs: JobPreferences,
    resume: ResumeProfile | None = None,
    limit: int = 5,
    session_id: str = "default",
) -> list[ZhilianJob]:
    return _search_zhilian_with_playwright(prefs, limit, session_id=session_id)


def apply_zhilian_job(job: ZhilianJob, confirm: bool = False, session_id: str = "default") -> ApplicationPlan:
    if not confirm:
        return ApplicationPlan(
            job_id=job.job_id,
            title=job.title,
            company=job.company,
            url=job.url,
            status="needs_confirmation",
            reason="投递前需要用户明确确认，当前只生成投递计划。",
        )
    return _apply_zhilian_with_playwright(job, session_id=session_id)


def fetch_zhilian_job_description(job: ZhilianJob, session_id: str = "default") -> str:
    """Open the selected live job card and read the real detail-page JD."""
    return _run_on_zhilian_worker(_fetch_zhilian_job_description_impl, job, session_id=session_id)


def zhilian_job_to_posting(job: ZhilianJob) -> str:
    return "\n".join(
        [
            f"岗位：{job.title}",
            f"公司：{job.company}",
            f"地点：{job.location}",
            f"薪资：{job.salary}",
            f"经验：{job.experience}",
            f"学历：{job.degree}",
            job.description,
        ]
    )


def zhilian_search_keyword(prefs: JobPreferences) -> str:
    return _search_keyword(prefs)


def _search_zhilian_with_playwright(prefs: JobPreferences, limit: int, session_id: str = "default") -> list[ZhilianJob]:
    return _run_on_zhilian_worker(_search_zhilian_with_playwright_impl, prefs, limit, session_id=session_id)


def _search_zhilian_with_playwright_impl(prefs: JobPreferences, limit: int, session_id: str = "default") -> list[ZhilianJob]:
    try:
        from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
    except ImportError as exc:
        raise RuntimeError("Playwright 未安装，请先执行 `python -m pip install playwright`。") from exc

    city = prefs.cities[0] if prefs.cities else "北京"
    city_code = CITY_CODES.get(city, CITY_CODES["北京"])
    salary_code = _salary_code(prefs)
    keyword = _search_keyword(prefs)
    url = f"https://www.zhaopin.com/sou/jl{city_code}/p1?sl={salary_code}"

    jobs: list[ZhilianJob] = []
    with _ZHILIAN_SESSION_LOCK:
        for attempt in range(2):
            page = _zhilian_page(session_id)
            try:
                _bring_page_to_front(page)
                _open_keyword_search(page, url, keyword)
                if city not in CITY_CODES:
                    _select_search_city(page, city)
                    if not _is_keyword_search_page(page, keyword):
                        raise RuntimeError(
                            f"智联切换到城市“{city}”后没有保留搜索关键词，已停止读取岗位。"
                        )
                _raise_if_security_verification(page)
                if not _is_zhilian_logged_in(page):
                    raise RuntimeError("请先在弹出的智联招聘窗口完成登录/注册，再回到对话继续搜索。")
                _select_job_type_filter(page, prefs.job_type, keyword)
                _select_smart_match_with_keyword_guard(page, keyword)
                _wait_for_job_list_stable(page, keyword, prefs.job_type)
                break
            except Exception as exc:
                if attempt == 0 and _target_closed_error(exc):
                    _reset_zhilian_session_browser(session_id)
                    continue
                if _target_closed_error(exc):
                    raise RuntimeError("智联浏览器窗口已关闭，已为当前会话重置浏览器，请重新发送一次搜索请求。") from exc
                raise
        try:
            page.wait_for_selector(JOB_CARD_SELECTOR, timeout=20_000)
        except PlaywrightTimeoutError as exc:
            raise RuntimeError("未检测到智联职位列表。请确认已登录、页面结构未变化，或手动完成扫码/验证码。") from exc
        parsed_jobs: list[ZhilianJob] = []
        seen_job_ids: set[str] = set()
        rows = _read_visible_job_cards(page, max(limit * 5, limit))
        wrong_city_rows: list[dict[str, str]] = []
        for row in rows:
            title = str(row.get("title") or "未知岗位").strip()
            href = str(row.get("url") or "").strip()
            job_id = _job_id_from_url(href)
            if not href or not job_id or job_id in seen_job_ids:
                continue
            if not _job_row_matches_city(row, city):
                wrong_city_rows.append(row)
                continue
            seen_job_ids.add(job_id)
            parsed_jobs.append(
                ZhilianJob(
                    job_id=job_id,
                    title=title,
                    company=str(row.get("company") or "未知公司").strip(),
                    location=str(row.get("location") or city).strip(),
                    salary=str(row.get("salary") or "薪资面议").strip(),
                    experience=str(row.get("experience") or "").strip(),
                    degree=str(row.get("degree") or "").strip(),
                    url=href,
                    description=str(row.get("description") or "").strip(),
                    description_source="search_card",
                )
            )
        # 关键词、城市、薪资和职位类型已经由智联页面完成筛选。
        # 保留平台排序，避免本地文本打分把有效岗位误删成 0 条。
        jobs = parsed_jobs[:limit]
        if rows and not jobs and wrong_city_rows:
            visible_locations = "、".join(
                dict.fromkeys(str(row.get("location") or "未知地点").strip() for row in wrong_city_rows[:5])
            )
            raise RuntimeError(
                f"智联页面没有返回目标城市“{city}”的岗位，当前页面地点为：{visible_locations}。"
                "已停止读取，避免把其他城市岗位加入投递队列。"
            )
    return jobs


def _search_keyword(prefs: JobPreferences) -> str:
    tokens = _search_keyword_tokens(prefs)
    return " ".join(tokens[:3]) if tokens else "岗位"


def _search_keyword_tokens(prefs: JobPreferences) -> list[str]:
    tokens: list[str] = []
    for keyword in prefs.keywords:
        for raw_token in re.split(r"[,/，、|]+", str(keyword)):
            token = re.sub(r"实习生?|全职", "", raw_token).strip()
            token = re.sub(r"\s+", " ", token)
            if not token:
                continue
            if token.lower() not in [existing.lower() for existing in tokens]:
                tokens.append(token)
    return tokens


def _search_validation_keyword(keyword: str) -> str:
    tokens = [
        token
        for token in re.split(r"[\s,/，、|]+", keyword)
        if token.strip() and token.strip() not in {"实习", "实习生", "全职"}
    ]
    return " ".join(tokens) if tokens else keyword


def _search_input_keyword(keyword: str) -> str:
    return keyword.strip()


def _input_matches_keyword(value: str, keyword_tokens: list[str]) -> bool:
    normalized_value = value.lower()
    tokens = [token for token in keyword_tokens if token and token != "全职"]
    return all(token in normalized_value for token in tokens)


def _type_search_keyword(page: Any, keyword: str) -> None:
    input_value = _search_input_keyword(keyword)
    last_value = ""
    for _ in range(2):
        locator = _search_input_locator(page)
        if locator is None:
            raise RuntimeError("未找到智联搜索输入框，页面结构可能已变化。")
        locator.click(timeout=3_000)
        try:
            locator.press("Meta+A", timeout=1_000)
        except Exception:
            try:
                locator.press("Control+A", timeout=1_000)
            except Exception:
                pass
        try:
            locator.press("Backspace", timeout=1_000)
        except Exception:
            pass
        _set_input_value_for_framework(locator, "")
        try:
            locator.type(input_value, delay=25, timeout=10_000)
        except Exception:
            locator.fill(input_value, timeout=5_000)
        _set_input_value_for_framework(locator, input_value)
        last_value = str(locator.input_value(timeout=1_000) or "")
        if _valid_search_input_value(last_value, _keyword_tokens(input_value)):
            return
        try:
            page.wait_for_timeout(300)
        except Exception:
            pass
    raise RuntimeError(f"智联搜索框未正确写入关键词（期望：{input_value}，实际：{last_value or '空'}）。")


def _set_input_value_for_framework(locator: Any, value: str) -> None:
    try:
        locator.evaluate(
            """(el, value) => {
                const proto = Object.getPrototypeOf(el);
                const descriptor = Object.getOwnPropertyDescriptor(proto, "value")
                    || Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value");
                if (descriptor && descriptor.set) {
                    descriptor.set.call(el, value);
                } else {
                    el.value = value;
                }
                el.dispatchEvent(new InputEvent("input", {bubbles: true, inputType: "insertText", data: value}));
                el.dispatchEvent(new Event("change", {bubbles: true}));
            }""",
            value,
            timeout=2_000,
        )
    except Exception:
        try:
            locator.dispatch_event("input", timeout=1_000)
            locator.dispatch_event("change", timeout=1_000)
        except Exception:
            pass


def _search_input_locator(page: Any) -> Any | None:
    for selector in SEARCH_INPUT_SELECTORS:
        try:
            locators = page.locator(selector)
            for idx in range(min(locators.count(), 8)):
                locator = locators.nth(idx)
                if _is_usable_input(locator):
                    return locator
        except Exception:
            continue
    return None


def _is_usable_input(locator: Any) -> bool:
    try:
        if not locator.is_visible(timeout=500):
            return False
    except Exception:
        return False
    try:
        if not locator.is_enabled(timeout=500):
            return False
    except Exception:
        pass
    try:
        box = locator.bounding_box(timeout=500)
        if not box or box["width"] < 120 or box["height"] < 20:
            return False
    except Exception:
        pass
    try:
        text = " ".join(
            str(locator.get_attribute(name) or "") for name in ("placeholder", "name", "id", "class")
        ).lower()
        if any(token in text for token in ("手机", "验证码", "password", "passport", "login")):
            return False
    except Exception:
        pass
    return True


def _safe_current_url(page: Any) -> str:
    try:
        return str(page.url)
    except Exception:
        return ""


def _is_security_verification_page(page: Any) -> bool:
    try:
        url = _safe_current_url(page).lower()
        title = str(page.title() or "").lower()
        text = str(page.locator("body").inner_text(timeout=1_000) or "")
        return (
            "security verification" in title
            or "确认您是真人" in text
            or "验证连接安全性" in text
            or "tencent cloud edgeone" in text.lower()
            or ("zhaopin.com" in url and "uuid:" in text and "验证" in text)
        )
    except Exception:
        return False


def _raise_if_security_verification(page: Any) -> None:
    if _is_security_verification_page(page):
        raise RuntimeError("智联触发安全验证，请在弹出的智联窗口勾选“确认您是真人”，验证完成后再继续。")


def _bring_page_to_front(page: Any) -> None:
    try:
        page.bring_to_front()
    except Exception:
        pass


def _page_is_search_path(page: Any) -> bool:
    return "/sou/" in unquote(_safe_current_url(page)).lower()


def _wait_after_search(page: Any) -> None:
    try:
        page.wait_for_url("**/sou/**", timeout=15_000)
    except Exception:
        pass
    try:
        page.wait_for_load_state("domcontentloaded", timeout=20_000)
    except Exception:
        pass


def _wait_for_job_list_stable(page: Any, keyword: str, job_type: str = "") -> None:
    previous_signature = ""
    stable_samples = 0
    keyword_ok = False
    job_type_ok = False
    signature = ""
    for _ in range(40):
        keyword_ok = _page_search_input_matches(page, _keyword_tokens(keyword))
        job_type_ok = job_type != "实习" or _job_type_filter_selected(page, "实习")
        signature = _job_list_signature(page)
        if keyword_ok and job_type_ok and signature:
            if signature == previous_signature:
                stable_samples += 1
            else:
                previous_signature = signature
                stable_samples = 1
            if stable_samples >= 4:
                return
        else:
            previous_signature = ""
            stable_samples = 0
        page.wait_for_timeout(500)
    raise RuntimeError(
        "智联岗位列表在等待时间内仍未稳定，已停止读取，避免返回上一批或中间态岗位。"
        f"关键词状态={keyword_ok}，职位类型状态={job_type_ok}，已读取岗位签名={bool(signature)}。"
    )


def _job_list_signature(page: Any) -> str:
    try:
        return str(
            page.locator(JOB_CARD_SELECTOR).evaluate_all(
                """(cards) => cards.slice(0, 10).map((card) => {
                    const link = card.querySelector('a.jobinfo__name');
                    const href = link?.href || '';
                    const match = href.match(/jobdetail\\/([^/?#]+)/i);
                    return match ? match[1].replace(/\\.htm$/i, '') : '';
                }).filter(Boolean).join('\\n')"""
            )
            or ""
        )
    except Exception:
        return ""


def _read_visible_job_cards(page: Any, limit: int) -> list[dict[str, str]]:
    try:
        rows = page.locator(JOB_CARD_SELECTOR).evaluate_all(
            """(cards, limit) => cards.slice(0, limit).map((card) => {
                const text = (selector) => {
                    const element = card.querySelector(selector);
                    return (element?.innerText || element?.textContent || '').trim();
                };
                const link = card.querySelector('a.jobinfo__name');
                const details = Array.from(card.querySelectorAll('div.jobinfo__other-info-item'));
                return {
                    title: (link?.innerText || link?.textContent || '').trim(),
                    url: link?.href || '',
                    company: text('a.companyinfo__name') || text('div.companyinfo__name'),
                    location: text('div.jobinfo__other-info div.jobinfo__other-info-item > span'),
                    salary: text('p.jobinfo__salary'),
                    experience: (details[1]?.innerText || details[1]?.textContent || '').trim(),
                    degree: (details[2]?.innerText || details[2]?.textContent || '').trim(),
                    description: (card.innerText || card.textContent || '').trim(),
                };
            })""",
            limit,
        )
        return rows if isinstance(rows, list) else []
    except Exception as exc:
        raise RuntimeError("读取智联岗位列表快照失败，已停止返回结果。") from exc


def _ensure_search_page(page: Any, url: str) -> None:
    page.goto(url, wait_until="domcontentloaded", timeout=60_000)
    page.wait_for_load_state("domcontentloaded", timeout=20_000)
    _raise_if_security_verification(page)
    if _page_is_search_path(page):
        return
    page.goto("https://www.zhaopin.com/", wait_until="domcontentloaded", timeout=60_000)
    page.wait_for_load_state("domcontentloaded", timeout=20_000)
    _raise_if_security_verification(page)


def _normalize_keyword_token(token: str) -> str:
    return token.strip().lower()


def _keyword_tokens(keyword: str) -> list[str]:
    tokens = [_normalize_keyword_token(token) for token in re.split(r"[\s,/，、|]+", keyword) if token.strip()]
    return tokens or [_normalize_keyword_token(keyword)]


def _is_ascii_search_token(token: str) -> bool:
    return bool(re.fullmatch(r"[a-z0-9+#._-]{2,}", token.lower()))


def _looks_like_mojibake(value: str) -> bool:
    markers = ("�", "è", "ê", "å", "ç", "æ", "ì", "ï", "ð", "Ã", "Â")
    return any(marker in value for marker in markers)


def _valid_search_input_value(value: str, keyword_tokens: list[str]) -> bool:
    if not value or _looks_like_mojibake(value):
        return False
    return _input_matches_keyword(value, keyword_tokens)


def _page_search_input_matches(page: Any, keyword_tokens: list[str]) -> bool:
    for selector in SEARCH_INPUT_SELECTORS:
        try:
            locators = page.locator(selector)
            for idx in range(min(locators.count(), 8)):
                locator = locators.nth(idx)
                if not _is_usable_input(locator):
                    continue
                value = str(locator.input_value(timeout=1_000) or "")
                if _valid_search_input_value(value, keyword_tokens):
                    return True
        except Exception:
            continue
    return False


def _url_matches_keyword(current_url: str, keyword_tokens: list[str]) -> bool:
    if "/kw" not in current_url:
        return False
    ascii_tokens = [token for token in keyword_tokens if _is_ascii_search_token(token)]
    return bool(ascii_tokens and any(token in current_url for token in ascii_tokens))


def _open_keyword_search(page: Any, url: str, keyword: str) -> None:
    _ensure_search_page(page, url)
    _run_keyword_search_on_current_page(page, keyword)
    if _is_keyword_search_page(page, keyword):
        return

    page.goto("https://www.zhaopin.com/", wait_until="domcontentloaded", timeout=60_000)
    _run_keyword_search_on_current_page(page, keyword)
    if _is_keyword_search_page(page, keyword):
        return

    raise RuntimeError(
        f"智联未成功进入关键词搜索结果页（关键词：{keyword}）。"
        "为避免返回首页推荐岗位，已停止读取职位列表；请在打开的智联页面确认搜索框和登录状态。"
    )


def _select_search_city(page: Any, city: str) -> None:
    """Select the requested city and fail closed instead of silently using Beijing."""
    if city in CITY_CODES:
        return

    try:
        page.wait_for_selector(".content-s__item", state="visible", timeout=12_000)
    except Exception as exc:
        raise RuntimeError(f"智联城市筛选组件未加载，无法选择“{city}”。") from exc
    trigger = _city_filter_trigger(page)
    if trigger is None:
        raise RuntimeError(f"未找到智联城市筛选入口，无法选择“{city}”。")
    trigger.click(timeout=5_000)

    city_input = _other_city_input(page)
    if city_input is None:
        raise RuntimeError(
            f"智联城市列表中没有“{city}”，且未找到“其他国内外地区”的输入框，已停止搜索。"
        )
    city_input.click(timeout=3_000)
    city_input.fill(city, timeout=5_000)
    _set_input_value_for_framework(city_input, city)
    page.wait_for_timeout(400)

    selected = _click_city_suggestion(page, city)
    if not selected:
        try:
            city_input.press("Enter", timeout=3_000)
            selected = True
        except Exception:
            selected = False
    if not selected:
        raise RuntimeError(f"智联未显示城市“{city}”的可选项，已停止搜索。")
    try:
        page.wait_for_load_state("domcontentloaded", timeout=10_000)
    except Exception:
        pass
    page.wait_for_timeout(1_200)


def _city_filter_trigger(page: Any) -> Any | None:
    for selector in CITY_FILTER_TRIGGER_SELECTORS:
        try:
            locators = page.locator(selector)
            for index in range(min(locators.count(), 12)):
                locator = locators.nth(index)
                if not locator.is_visible(timeout=500):
                    continue
                if selector in {".content-s__item", "a.content-s__item__text"}:
                    return locator
                text = str(locator.inner_text(timeout=500) or "").strip()
                if text in CITY_CODES or text.rstrip("市") in CITY_CODES:
                    return locator
        except Exception:
            continue
    return None


def _other_city_input(page: Any) -> Any | None:
    for selector in OTHER_CITY_INPUT_SELECTORS:
        try:
            locators = page.locator(selector)
            for index in range(min(locators.count(), 5)):
                locator = locators.nth(index)
                if locator.is_visible(timeout=500) and locator.is_enabled(timeout=500):
                    return locator
        except Exception:
            continue
    return None


def _click_city_suggestion(page: Any, city: str) -> bool:
    for selector in (
        "a.query-other-city__list__item__a",
        ".query-other-city__list li a",
        ".query-other-city__list__item",
    ):
        try:
            matches = page.locator(selector)
            for index in range(min(matches.count(), 8)):
                locator = matches.nth(index)
                if not locator.is_visible(timeout=500):
                    continue
                if str(locator.inner_text(timeout=500) or "").strip() != city:
                    continue
                locator.click(timeout=3_000)
                return True
        except Exception:
            continue
    try:
        matches = page.get_by_text(city, exact=True)
        for index in range(min(matches.count(), 8)):
            locator = matches.nth(index)
            if not locator.is_visible(timeout=500):
                continue
            locator.click(timeout=3_000)
            return True
    except Exception:
        return False
    return False


def _job_row_matches_city(row: dict[str, str], city: str) -> bool:
    if not city or city == "远程":
        return True
    location = re.sub(r"\s+", "", str(row.get("location") or ""))
    return city.rstrip("市") in location


def _run_keyword_search_on_current_page(page: Any, keyword: str) -> None:
    _type_search_keyword(page, keyword)
    if _trigger_search(page, keyword):
        return
    raise RuntimeError(
        "已输入智联搜索关键词，但页面刷新后没有保留关键词或未进入关键词结果页。"
        "为避免读取默认岗位，已停止。"
    )


def _is_keyword_search_page(page: Any, keyword: str) -> bool:
    current_url = unquote(page.url).lower()
    if "/sou/" not in current_url:
        return False
    keyword_tokens = _keyword_tokens(keyword)
    if _page_search_input_matches(page, keyword_tokens):
        return True
    return _first_job_marker_matches_keyword(page, keyword_tokens)


def _apply_zhilian_with_playwright(job: ZhilianJob, session_id: str = "default") -> ApplicationPlan:
    return _run_on_zhilian_worker(_apply_zhilian_with_playwright_impl, job, session_id=session_id)


def _fetch_zhilian_job_description_impl(job: ZhilianJob, session_id: str = "default") -> str:
    if not job.url:
        raise ValueError("岗位缺少智联详情页 URL，无法读取 JD。")
    with _ZHILIAN_SESSION_LOCK:
        page = _zhilian_search_results_page(session_id)
        _bring_page_to_front(page)
        _raise_if_security_verification(page)
        if not _is_zhilian_logged_in(page):
            raise RuntimeError("智联登录态已失效，无法读取岗位 JD。")
        card = _find_live_job_card(page, job)
        link = card.locator(JOB_TITLE_SELECTOR).first
        search_url = _search_results_url_without_et(_safe_current_url(page))
        try:
            link.evaluate("(el) => el.setAttribute('target', '_self')", timeout=2_000)
        except Exception:
            pass
        try:
            link.click(timeout=10_000)
            page.wait_for_url("**/jobdetail/**", timeout=15_000)
        except Exception:
            # The title was clicked first. Some site handlers ignore target=_self,
            # so the exact card URL is only a navigation fallback.
            page.goto(job.url, wait_until="domcontentloaded", timeout=30_000)
        try:
            page.wait_for_load_state("domcontentloaded", timeout=15_000)
        except Exception:
            pass
        _raise_if_security_verification(page)
        live_job_id = _job_id_from_url(_safe_current_url(page))
        if live_job_id != job.job_id:
            _restore_search_page_after_detail(page, search_url, job)
            raise RuntimeError(
                f"岗位详情页与所选岗位不一致，已停止读取 JD（选择：{job.job_id}，页面：{live_job_id or '未知'}）。"
            )
        description = _read_job_detail_description(page)
        _restore_search_page_after_detail(page, search_url, job)
        _bring_page_to_front(page)
        if not description:
            raise RuntimeError(f"已打开岗位“{job.title}”详情页，但没有读取到职位描述正文。")
        return description


def _read_job_detail_description(page: Any) -> str:
    selectors = [
        ".describtion-card__detail-content",
        ".describtion-card .seo-card__content",
        ".describtion__detail-content",
        ".job-detail__content",
        ".job-detail-content",
        ".job-sec-text",
        "[class*='describtion'][class*='content']",
        "[class*='job-detail'] [class*='content']",
    ]
    try:
        page.wait_for_selector(
            ".describtion-card__detail-content, .describtion-card .seo-card__content",
            state="visible",
            timeout=15_000,
        )
    except Exception:
        pass
    try:
        text = page.evaluate(
            """(selectors) => {
                const clean = (value) => String(value || '')
                    .replace(/\u00a0/g, ' ')
                    .replace(/\n{3,}/g, '\n\n')
                    .trim();
                for (const selector of selectors) {
                    const candidates = [];
                    for (const element of document.querySelectorAll(selector)) {
                        const text = clean(element.innerText || element.textContent);
                        if (text.length >= 30 && text.length <= 12000) candidates.push(text);
                    }
                    if (candidates.length) return candidates.sort((a, b) => b.length - a.length)[0];
                }

                const labels = Array.from(document.querySelectorAll('h1,h2,h3,h4,div,p,span'))
                    .filter((element) => /^(职位描述|岗位描述|岗位内容|职位详情)$/.test(clean(element.textContent)));
                for (const label of labels) {
                    const options = [label.nextElementSibling, label.parentElement?.nextElementSibling, label.parentElement];
                    for (const element of options) {
                        const text = clean(element?.innerText || element?.textContent);
                        if (text.length >= 30 && text.length <= 12000) return text;
                    }
                }
                return '';
            }""",
            selectors,
        )
        return str(text or "").strip()
    except Exception:
        return ""


def _restore_search_page_after_detail(page: Any, search_url: str, job: ZhilianJob) -> None:
    try:
        page.go_back(wait_until="domcontentloaded", timeout=20_000)
    except Exception:
        pass
    if not _page_is_search_path(page) and search_url:
        try:
            page.goto(search_url, wait_until="domcontentloaded", timeout=30_000)
        except Exception:
            pass
    if not _page_is_search_path(page):
        raise RuntimeError("读取岗位 JD 后未能回到智联搜索结果页，已停止继续投递。")
    try:
        page.wait_for_selector(JOB_CARD_SELECTOR, timeout=20_000)
        _find_live_job_card(page, job)
    except Exception as exc:
        raise RuntimeError(f"返回搜索页后找不到岗位“{job.title}”，已停止继续投递。") from exc


def _apply_zhilian_with_playwright_impl(job: ZhilianJob, session_id: str = "default") -> ApplicationPlan:
    if not job.url:
        raise ValueError("岗位缺少智联详情页 URL，无法投递。")
    try:
        with _ZHILIAN_SESSION_LOCK:
            page = _zhilian_search_results_page(session_id)
            if page is None or page.is_closed():
                raise RuntimeError("智联浏览器页面已关闭，请重新点击检查登录并搜索岗位后再继续投递。")
            current_url = _safe_current_url(page)
            if not current_url or current_url == "about:blank" or not _page_is_search_path(page):
                raise RuntimeError("智联搜索页已关闭或丢失，请重新搜索岗位后再继续投递。")
            _bring_page_to_front(page)
            _raise_if_security_verification(page)
            if not _is_zhilian_logged_in(page):
                raise RuntimeError("请先在弹出的智联招聘窗口完成登录/注册，再继续投递。")
            card = _find_live_job_card(page, job)
            submitted = card.get_by_role("button", name="已投递", exact=True)
            if submitted.count() == 1 and submitted.is_visible(timeout=1_000):
                return ApplicationPlan(
                    job_id=job.job_id,
                    title=job.title,
                    company=job.company,
                    url=job.url,
                    status="already_submitted",
                    reason="智联当前搜索页显示该岗位已经投递。",
                    requires_confirmation=False,
                )
            apply_button = card.get_by_role("button", name="立即投递", exact=True)
            if apply_button.count() != 1 or not apply_button.is_visible(timeout=2_000):
                raise RuntimeError("已选岗位卡片没有唯一可见的“立即投递”按钮，已停止操作。")
            search_url = _search_results_url_without_et(_safe_current_url(page))
            confirmation_page = _click_apply_and_wait_for_confirmation(page, apply_button)
            if not _apply_confirmed(confirmation_page, page, job):
                raise RuntimeError(f"点击投递后未检测到智联成功确认，已停止记录该岗位（{job.title}）。")
            _restore_search_page_after_apply(page, search_url)
            _bring_page_to_front(page)
    except RuntimeError:
        raise
    except Exception as exc:
        if _target_closed_error(exc):
            _reset_zhilian_session_browser(session_id)
            raise RuntimeError("智联浏览器页面已关闭，请重新点击检查登录并搜索岗位后再继续投递。") from exc
        raise
    return ApplicationPlan(
        job_id=job.job_id,
        title=job.title,
        company=job.company,
        url=job.url,
        status="submitted",
        reason="已在保留的智联搜索页中点击投递，并检测到智联投递成功确认。",
        requires_confirmation=False,
    )


def _click_apply_and_wait_for_confirmation(search_page: Any, apply_button: Any) -> Any:
    try:
        from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
    except ImportError as exc:
        raise RuntimeError("Playwright 未安装，请先执行 `python -m pip install playwright`。") from exc

    context = search_page.context
    confirmation_page = search_page
    try:
        with context.expect_page(timeout=5_000) as popup_info:
            apply_button.click(timeout=20_000)
        confirmation_page = popup_info.value
    except PlaywrightTimeoutError:
        confirmation_page = search_page
    for candidate in (confirmation_page, search_page):
        try:
            candidate.wait_for_load_state("domcontentloaded", timeout=15_000)
        except Exception:
            pass
    return confirmation_page


def _apply_confirmed(confirmation_page: Any, search_page: Any, job: ZhilianJob) -> bool:
    deadline_checks = 20
    for _ in range(deadline_checks):
        for candidate in (confirmation_page, search_page):
            try:
                url = _safe_current_url(candidate)
                if "job-applied" in url:
                    return True
                text = str(candidate.locator("body").inner_text(timeout=1_000) or "")
                if "投递成功" in text or "恭喜您" in text:
                    return True
            except Exception:
                pass
        try:
            card = _find_live_job_card(search_page, job)
            submitted = card.get_by_role("button", name="已投递", exact=True)
            if submitted.count() and submitted.first.is_visible(timeout=500):
                return True
        except Exception:
            pass
        try:
            search_page.wait_for_timeout(500)
        except Exception:
            pass
    return False


def _restore_search_page_after_apply(search_page: Any, search_url: str) -> None:
    if _page_is_search_path(search_page):
        return
    try:
        search_page.go_back(wait_until="domcontentloaded", timeout=15_000)
    except Exception:
        pass
    if _page_is_search_path(search_page):
        return
    if search_url:
        try:
            search_page.goto(search_url, wait_until="domcontentloaded", timeout=30_000)
        except Exception:
            pass
    if not _page_is_search_path(search_page):
        raise RuntimeError("投递后未能回到智联搜索结果页，已停止继续批量投递。")


def _search_results_url_without_et(url: str) -> str:
    """智联的 et 参数会限制职位类型页返回数量，恢复搜索页时不要继承它。"""
    if not url:
        return ""
    parsed = urlparse(url)
    query = [(key, value) for key, value in parse_qsl(parsed.query, keep_blank_values=True) if key.lower() != "et"]
    return urlunparse(parsed._replace(query=urlencode(query, doseq=True)))


def _zhilian_search_results_page(session_id: str) -> Any:
    safe_id = _safe_session_id(session_id)
    if safe_id not in _ZHILIAN_SESSIONS:
        _ZHILIAN_SESSIONS[safe_id] = _ZhilianBrowserSession(ZHILIAN_BROWSER_DATA_DIR / safe_id)
    session = _ZHILIAN_SESSIONS[safe_id]
    if session.context is None:
        session.get_page()
    candidates = []
    current = None
    try:
        if session.page is not None and not session.page.is_closed():
            current = session.page
    except Exception:
        session.page = None
    if session.context is not None:
        try:
            candidates.extend(page for page in session.context.pages if not page.is_closed())
        except Exception:
            candidates = []
    if current is not None and current not in candidates:
        candidates.insert(0, current)
    for candidate in candidates:
        try:
            if candidate.is_closed() or not _page_is_search_path(candidate):
                continue
            if candidate.locator(JOB_CARD_SELECTOR).count() <= 0:
                continue
            session.page = candidate
            return candidate
        except Exception:
            continue
    raise RuntimeError("当前会话中没有保留的智联搜索结果页，请重新搜索后再投递。")


def _find_live_job_card(page: Any, job: ZhilianJob) -> Any:
    cards = page.locator(JOB_CARD_SELECTOR)
    for index in range(cards.count()):
        card = cards.nth(index)
        link = card.locator(JOB_TITLE_SELECTOR).first
        href = str(link.get_attribute("href") or "")
        if _job_id_from_url(href) != job.job_id:
            continue
        live_title = str(link.inner_text(timeout=2_000) or "").strip()
        if live_title != job.title:
            raise RuntimeError(
                f"岗位卡片标题已变化，已停止投递（选择：{job.title}，当前：{live_title or '未知'}）。"
            )
        return card
    raise RuntimeError(
        f"当前搜索页已发生变化，找不到所选岗位“{job.title}”。请重新搜索并选择，避免投递到其他岗位。"
    )


class _ZhilianBrowserSession:
    def __init__(self, user_data_dir: Path) -> None:
        self.user_data_dir = user_data_dir
        self.playwright: Any = None
        self.context: Any = None
        self.page: Any = None

    def get_page(self) -> Any:
        try:
            if (
                self.page is not None
                and not self.page.is_closed()
                and _safe_current_url(self.page) != "about:blank"
            ):
                return self.page
        except Exception:
            self.page = None
        if self.playwright is None:
            try:
                from playwright.sync_api import sync_playwright
            except ImportError as exc:
                raise RuntimeError("Playwright 未安装，请先执行 `python -m pip install playwright`。") from exc
            self.playwright = sync_playwright().start()
        if self.context is not None:
            try:
                open_pages = [page for page in self.context.pages if not page.is_closed()]
                for page in open_pages:
                    if _page_is_search_path(page):
                        self.page = page
                        return self.page
                for page in open_pages:
                    if "zhaopin.com" in _safe_current_url(page):
                        self.page = page
                        return self.page
                for page in open_pages:
                    if _safe_current_url(page) != "about:blank":
                        self.page = page
                        return self.page
                if open_pages:
                    self.page = open_pages[0]
                    return self.page
                self.page = self.context.new_page()
                return self.page
            except Exception as exc:
                if not _target_closed_error(exc):
                    raise
                self.reset()
        self.user_data_dir.mkdir(parents=True, exist_ok=True)
        try:
            self.context = self.playwright.chromium.launch_persistent_context(
                str(self.user_data_dir.resolve()),
                headless=False,
                viewport={"width": 1366, "height": 900},
                slow_mo=80,
            )
        except Exception as exc:
            self.context = None
            if _browser_profile_busy_error(exc):
                raise RuntimeError(
                    "当前会话的智联浏览器数据目录正在被另一个浏览器进程占用。"
                    "请关闭该会话已打开的智联窗口，或在左侧新建一个会话后重新登录。"
                ) from exc
            raise
        open_pages = [page for page in self.context.pages if not page.is_closed()]
        for page in open_pages:
            if _safe_current_url(page) != "about:blank":
                self.page = page
                return self.page
        if open_pages:
            self.page = open_pages[0]
            return self.page
        self.page = self.context.new_page()
        return self.page

    def reset(self) -> None:
        try:
            if self.context is not None:
                self.context.close()
        except Exception:
            pass
        self.context = None
        self.page = None


def _target_closed_error(exc: Exception) -> bool:
    message = str(exc)
    return (
        "TargetClosedError" in message
        or "Target page, context or browser has been closed" in message
        or "Browser has been closed" in message
        or "Context has been closed" in message
    )


def _browser_profile_busy_error(exc: Exception) -> bool:
    message = str(exc)
    return (
        "正在现有的浏览器会话中打开" in message
        or "ProcessSingleton" in message
        or "profile" in message.lower() and "lock" in message.lower()
        or "Target page, context or browser has been closed" in message and "launch_persistent_context" in message
    )


def _zhilian_page(session_id: str = "default") -> Any:
    safe_id = _safe_session_id(session_id)
    if safe_id not in _ZHILIAN_SESSIONS:
        _ZHILIAN_SESSIONS[safe_id] = _ZhilianBrowserSession(ZHILIAN_BROWSER_DATA_DIR / safe_id)
    return _ZHILIAN_SESSIONS[safe_id].get_page()


def _reset_zhilian_session_browser(session_id: str = "default") -> None:
    safe_id = _safe_session_id(session_id)
    session = _ZHILIAN_SESSIONS.get(safe_id)
    if session is not None:
        session.reset()


def check_zhilian_login(session_id: str = "default") -> dict[str, Any]:
    return _run_on_zhilian_worker(_check_zhilian_login_impl, session_id)


def _check_zhilian_login_impl(session_id: str = "default") -> dict[str, Any]:
    try:
        with _ZHILIAN_SESSION_LOCK:
            page = _zhilian_page(session_id)
            _bring_page_to_front(page)
            current_url = _safe_current_url(page)
            if not current_url or current_url == "about:blank" or "zhaopin.com" not in current_url:
                page.goto("https://www.zhaopin.com/", wait_until="domcontentloaded", timeout=60_000)
            page.wait_for_load_state("domcontentloaded", timeout=20_000)
            logged_in = _is_zhilian_logged_in(page)
            reason = "已检测到当前会话可继续使用" if logged_in else "当前会话仍显示智联登录入口或登录表单"
            return {
                "logged_in": logged_in,
                "reason": reason,
                "profile_dir": str((ZHILIAN_BROWSER_DATA_DIR / _safe_session_id(session_id)).resolve()),
                "url": _safe_current_url(page),
            }
    except Exception as exc:
        return {"logged_in": False, "error": str(exc), "profile_dir": str((ZHILIAN_BROWSER_DATA_DIR / _safe_session_id(session_id)).resolve())}


def open_zhilian_login(session_id: str = "default") -> dict[str, Any]:
    return _run_on_zhilian_worker(_open_zhilian_login_impl, session_id)


def _open_zhilian_login_impl(session_id: str = "default") -> dict[str, Any]:
    try:
        with _ZHILIAN_SESSION_LOCK:
            page = _zhilian_page(session_id)
            _bring_page_to_front(page)
            page.goto("https://passport.zhaopin.com/login", wait_until="domcontentloaded", timeout=60_000)
            page.wait_for_load_state("domcontentloaded", timeout=20_000)
            try:
                qr_toggle = page.locator("div.zppp-panel-normal-bar__img").first
                if qr_toggle.count() and qr_toggle.is_visible(timeout=2_000):
                    qr_toggle.click(timeout=3_000)
            except Exception:
                pass
            logged_in = _is_zhilian_logged_in(page)
            return {
                "logged_in": logged_in,
                "reason": "已登录" if logged_in else "已打开智联登录窗口，请在浏览器里扫码或完成验证。",
                "profile_dir": str((ZHILIAN_BROWSER_DATA_DIR / _safe_session_id(session_id)).resolve()),
                "url": _safe_current_url(page),
            }
    except Exception as exc:
        return {"logged_in": False, "error": str(exc), "profile_dir": str((ZHILIAN_BROWSER_DATA_DIR / _safe_session_id(session_id)).resolve())}


def _safe_session_id(session_id: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]", "_", session_id or "default").strip("._")
    return cleaned or "default"


def _fill_first_available(page: Any, selectors: list[str], value: str, required: bool = True) -> None:
    for selector in selectors:
        try:
            locator = page.locator(selector).first
            if locator.count():
                locator.fill(value)
                return
        except Exception:
            continue
    if not required:
        return
    raise RuntimeError("未找到智联搜索输入框，页面结构可能已变化。")


def _click_first_available(page: Any, selectors: list[str]) -> None:
    for selector in selectors:
        try:
            locator = page.locator(selector).first
            if locator.count():
                locator.click(timeout=3_000)
                return
        except Exception:
            continue


def _is_zhilian_logged_in(page: Any) -> bool:
    if _has_visible_login_prompt(page):
        return False
    return True


def _has_visible_login_prompt(page: Any) -> bool:
    """Return true only for explicit login UI, not incidental text on Zhilian pages."""
    for selector in LOGIN_PANEL_SELECTORS:
        try:
            locator = page.locator(selector).first
            if not locator.count() or not locator.is_visible(timeout=800):
                continue
            text = ""
            try:
                text = (locator.inner_text(timeout=800) or locator.text_content(timeout=800) or "").strip()
            except Exception:
                pass
            if selector.startswith("input") or selector.endswith("input") or selector == "#zpPassportWidget":
                return True
            if "登录" in text or "注册" in text:
                return True
        except Exception:
            continue
    return False


def _select_job_type_filter(page: Any, job_type: str, keyword: str) -> None:
    if job_type != "实习":
        return
    if _job_type_filter_selected(page, "实习"):
        return
    before_marker = _first_job_marker(page)
    if not _open_job_type_dropdown(page):
        raise RuntimeError("未能展开智联的职位类型筛选菜单，页面结构可能已变化。")
    if not _click_visible_exact_text(page, "实习"):
        raise RuntimeError("已展开职位类型菜单，但未能点击“实习”选项。")
    _wait_after_search(page)
    try:
        page.wait_for_function(
            "(before) => { const card = document.querySelector('div.joblist-box__item'); return !card || card.innerText.slice(0, 300) !== before; }",
            arg=before_marker,
            timeout=8_000,
        )
    except Exception:
        pass
    if not _is_keyword_search_page(page, keyword):
        _run_keyword_search_on_current_page(page, keyword)
        if not _open_job_type_dropdown(page) or not _click_visible_exact_text(page, "实习"):
            raise RuntimeError("重新执行关键词搜索后，未能恢复“实习”职位类型筛选。")
        _wait_after_search(page)
    if not _job_type_filter_selected(page, "实习"):
        raise RuntimeError("智联职位类型筛选未生效：页面没有显示已选中“实习”。")


def _open_job_type_dropdown(page: Any) -> bool:
    for selector in JOB_TYPE_FILTER_SELECTORS:
        try:
            locator = page.locator(selector).first
            if not locator.count() or not locator.is_visible(timeout=1_000):
                continue
            # 智联的职位类型菜单由 hover 触发，单纯 click 不会展开选项。
            locator.hover(timeout=3_000)
            option = page.get_by_text("实习", exact=True)
            option.wait_for(state="visible", timeout=2_000)
            return option.count() == 1
        except Exception:
            continue
    return False


def _click_visible_exact_text(page: Any, text: str) -> bool:
    try:
        option = page.get_by_text(text, exact=True)
        if option.count() != 1 or not option.is_visible(timeout=1_000):
            return False
        option.click(timeout=3_000)
        return True
    except Exception:
        return False


def _job_type_filter_selected(page: Any, text: str) -> bool:
    try:
        trigger = page.locator(".query-select-comp__jobStatus a.query-select-comp__content__text")
        if trigger.count() == 1 and (trigger.inner_text(timeout=1_000) or "").strip() == text:
            return True
        return text == "实习" and "et=4" in _safe_current_url(page)
    except Exception:
        return False


def _select_smart_match(page: Any) -> None:
    for selector in SMART_MATCH_SELECTORS:
        try:
            locator = page.locator(selector).first
            if not locator.count() or not locator.is_visible(timeout=1_000):
                continue
            class_name = str(locator.get_attribute("class") or "")
            if "checked" in class_name or "active" in class_name:
                return
            before_marker = _first_job_marker(page)
            locator.click(timeout=3_000)
            try:
                page.wait_for_load_state("domcontentloaded", timeout=8_000)
            except Exception:
                pass
            try:
                page.wait_for_function(
                    "(before) => { const card = document.querySelector('div.joblist-box__item'); return card && card.innerText.slice(0, 300) !== before; }",
                    arg=before_marker,
                    timeout=8_000,
                )
            except Exception:
                pass
            return
        except Exception:
            continue


def _select_smart_match_with_keyword_guard(page: Any, keyword: str) -> None:
    _select_smart_match(page)
    if _is_keyword_search_page(page, keyword):
        return
    _run_keyword_search_on_current_page(page, keyword)
    _select_smart_match(page)
    if _is_keyword_search_page(page, keyword):
        return
    raise RuntimeError(
        f"智联切换智能匹配后没有保留搜索关键词（关键词：{keyword}）。"
        "为避免读取默认岗位，已停止。请在打开的智联页面检查搜索框是否仍有关键词。"
    )


def _trigger_search(page: Any, keyword: str) -> bool:
    for selector in SEARCH_BUTTON_SELECTORS:
        before_url, before_marker = _prepare_search_attempt(page, keyword)
        if _click_selector_and_wait(page, selector, before_url, before_marker, keyword):
            return True
    return False


def _prepare_search_attempt(page: Any, keyword: str) -> tuple[str, str]:
    _type_search_keyword(page, keyword)
    return _safe_current_url(page), _first_job_marker(page)


def _click_selector_and_wait(page: Any, selector: str, before_url: str, before_marker: str, keyword: str) -> bool:
    try:
        locator = _search_button_locator(page, selector)
        if locator is None:
            return False
        if not _page_search_input_matches(page, _keyword_tokens(keyword)):
            return False
        locator.click(timeout=3_000)
        return _wait_for_search_effect(page, before_url, before_marker, keyword)
    except Exception:
        return False


def _search_button_locator(page: Any, selector: str) -> Any | None:
    locators = page.locator(selector)
    for idx in range(min(locators.count(), 8)):
        locator = locators.nth(idx)
        if _is_usable_search_button(locator):
            return locator
    return None


def _is_usable_search_button(locator: Any) -> bool:
    try:
        if not locator.is_visible(timeout=500):
            return False
    except Exception:
        return False
    try:
        box = locator.bounding_box(timeout=500)
        if not box or box["width"] < 24 or box["height"] < 24:
            return False
    except Exception:
        pass
    try:
        text = " ".join(
            str(locator.get_attribute(name) or "") for name in ("aria-label", "title", "class", "type")
        )
        inner = ""
        try:
            inner = str(locator.inner_text(timeout=500) or "")
        except Exception:
            pass
        combined = f"{text} {inner}".lower()
        return any(token in combined for token in ("搜索", "search", "query", "sou", "submit", "button"))
    except Exception:
        return True


def _press_enter_and_wait(page: Any, before_url: str, before_marker: str, keyword: str) -> bool:
    for selector in SEARCH_INPUT_SELECTORS:
        try:
            locator = page.locator(selector).first
            if not locator.count():
                continue
            locator.press("Enter", timeout=3_000)
            return _wait_for_search_effect(page, before_url, before_marker, keyword)
        except Exception:
            continue
    return False


def _click_near_search_input_and_wait(page: Any, before_url: str, before_marker: str, keyword: str) -> bool:
    for selector in SEARCH_INPUT_SELECTORS:
        try:
            locator = page.locator(selector).first
            if not locator.count():
                continue
            box = locator.bounding_box(timeout=2_000)
            if not box:
                continue
            page.mouse.click(box["x"] + box["width"] + 220, box["y"] + box["height"] / 2)
            return _wait_for_search_effect(page, before_url, before_marker, keyword)
        except Exception:
            continue
    return False


def _submit_search_form_and_wait(page: Any, before_url: str, before_marker: str, keyword: str) -> bool:
    try:
        clicked = page.evaluate(
            """() => {
                const inputs = Array.from(document.querySelectorAll('input'));
                const input = inputs.find((el) => {
                    const text = `${el.placeholder || ''} ${el.name || ''} ${el.id || ''} ${el.className || ''}`;
                    return /职位|公司|搜索|岗位|kw|keyword|search|sou|input/i.test(text);
                });
                if (!input) return false;
                const form = input.closest('form');
                if (form) {
                    const submitter = form.querySelector('button,[role="button"],input[type="submit"],a');
                    if (submitter) {
                        submitter.click();
                        return true;
                    }
                    form.dispatchEvent(new Event('submit', {bubbles: true, cancelable: true}));
                    return true;
                }
                const root = input.closest('[class*="search"],[class*="sou"]') || input.parentElement;
                if (!root) return false;
                const clickable = root.querySelector('button,[role="button"],a,svg,[class*="btn"],[class*="button"],[class*="icon"]');
                if (!clickable) return false;
                clickable.click();
                return true;
            }"""
        )
        if not clicked:
            return False
        return _wait_for_search_effect(page, before_url, before_marker, keyword)
    except Exception:
        return False


def _wait_for_search_effect(page: Any, before_url: str, before_marker: str, keyword: str) -> bool:
    try:
        page.wait_for_url(lambda url: str(url) != before_url and "/sou/" in str(url), timeout=8_000)
    except Exception:
        pass
    _wait_after_search(page)
    current_url = unquote(_safe_current_url(page)).lower()
    if "/kw" not in current_url or not _search_effect_happened(page, before_url, before_marker, keyword):
        return False
    try:
        _wait_for_job_list_stable(page, keyword)
        return True
    except RuntimeError:
        return False


def _search_effect_happened(page: Any, before_url: str, before_marker: str, keyword: str) -> bool:
    keyword_tokens = _keyword_tokens(keyword)
    if _page_search_input_matches(page, keyword_tokens):
        return True
    after_marker = _first_job_marker(page)
    return bool(
        before_marker
        and after_marker
        and after_marker != before_marker
        and _first_job_marker_matches_keyword(page, keyword_tokens)
    )


def _first_job_marker_matches_keyword(page: Any, keyword_tokens: list[str]) -> bool:
    marker = _first_job_marker(page).lower()
    if not marker:
        return False
    if _keyword_requires_internship(keyword_tokens) and not _internship_text_matches(marker):
        return False
    meaningful_tokens = [token for token in keyword_tokens if token not in {"实习", "实习生", "全职"} and len(token) >= 2]
    expanded_tokens = []
    aliases = {
        "智能体": ["智能体", "agent"],
        "大模型": ["大模型", "llm", "ai"],
        "语言模型": ["语言模型", "llm", "ai"],
        "检索增强": ["检索增强", "rag"],
    }
    for token in meaningful_tokens or keyword_tokens:
        for candidate in aliases.get(token, [token]):
            normalized = candidate.lower()
            if normalized and normalized not in expanded_tokens:
                expanded_tokens.append(normalized)
    return any(token in marker for token in expanded_tokens)


def _keyword_requires_internship(keyword_tokens: list[str]) -> bool:
    return any(token in {"实习", "实习生", "intern", "internship"} for token in keyword_tokens)


def _internship_text_matches(text: str) -> bool:
    normalized = text.lower()
    return any(token in normalized for token in ("实习", "实习生", "intern", "internship"))


def _page_has_keyword_url(page: Any) -> bool:
    return "/kw" in unquote(_safe_current_url(page)).lower()


def _current_search_input_value(page: Any) -> str:
    for selector in SEARCH_INPUT_SELECTORS:
        try:
            locator = page.locator(selector).first
            if not locator.count():
                continue
            value = str(locator.input_value(timeout=1_000) or "")
            if value:
                return value
        except Exception:
            continue
    return ""


def _first_job_marker(page: Any) -> str:
    try:
        locator = page.locator(JOB_CARD_SELECTOR).first
        if not locator.count():
            return ""
        return locator.inner_text(timeout=1_000)[:300]
    except Exception:
        return ""


def _text_or(scope: Any, selector: str, default: str) -> str:
    try:
        text = scope.locator(selector).first.inner_text(timeout=3_000).strip()
        return text or default
    except Exception:
        return default


def _first_text_or(scope: Any, selectors: list[str], default: str) -> str:
    for selector in selectors:
        text = _text_or(scope, selector, "")
        if text:
            return text
    return default


def _job_id_from_url(url: str) -> str:
    match = re.search(r"jobdetail/([^/?#]+)", url)
    if match:
        return match.group(1).replace(".htm", "")
    parsed = urlparse(url)
    return parsed.path.strip("/").split("/")[-1].replace(".htm", "") if parsed.path else ""


def _salary_code(prefs: JobPreferences) -> str:
    if not prefs.salary_min:
        return SALARY_CODES["0-3k"]
    if prefs.salary_min < 5:
        return SALARY_CODES["3-5k"]
    if prefs.salary_min < 8:
        return SALARY_CODES["5-8k"]
    if prefs.salary_min < 12:
        return SALARY_CODES["8-12k"]
    if prefs.salary_min < 20:
        return SALARY_CODES["12-20k"]
    return SALARY_CODES["20k+"]


def _salary_text(prefs: JobPreferences) -> str:
    if prefs.salary_min and prefs.salary_max:
        return f"{_format_salary_k(prefs.salary_min)}-{_format_salary_k(prefs.salary_max)}k"
    if prefs.salary_min:
        return f"{_format_salary_k(prefs.salary_min)}k+"
    return "薪资面议"


def _format_salary_k(value: float | None) -> str:
    if value is None:
        return "未填写"
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.2f}".rstrip("0").rstrip(".")


def _merge_extra_requirements(existing: str, new_text: str) -> str:
    new_text = new_text.strip()
    if not new_text:
        return existing[-500:]
    if new_text in existing:
        return existing[-500:]
    if not existing:
        return new_text[-500:]
    return f"{existing}\n{new_text}"[-500:]


def _simple_chinese_number(text: str) -> int | None:
    mapping = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
    if text in ("一百",):
        return 100
    if text in ("二百", "两百"):
        return 200
    if text in ("三百",):
        return 300
    if text.endswith("百") and text[0] in mapping:
        return mapping[text[0]] * 100
    if "百" in text:
        left, right = text.split("百", 1)
        base = mapping.get(left, 0) * 100
        return base + (mapping.get(right, 0) if right else 0)
    return None


def _project_lines(text: str) -> list[str]:
    lines = []
    for line in text.splitlines():
        cleaned = line.strip().lstrip("-*• ").strip()
        if cleaned and any(token in cleaned.lower() for token in ("agent", "rag", "fastapi", "python", "项目")):
            lines.append(cleaned)
    return lines[:8]


def jobs_as_dicts(jobs: list[ZhilianJob]) -> list[dict[str, Any]]:
    return [asdict(job) for job in jobs]


def plans_as_dicts(plans: list[ApplicationPlan]) -> list[dict[str, Any]]:
    return [asdict(plan) for plan in plans]
