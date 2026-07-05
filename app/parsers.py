from __future__ import annotations

import re
from pathlib import Path

from .models import JobPosting, ResumeProfile
from .skill_taxonomy import extract_skills


def read_text_file(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def parse_resume(text: str, name: str = "Candidate") -> ResumeProfile:
    sections = _split_sections(text)
    skills = extract_skills(text)
    projects = _extract_bullets(sections.get("projects", "")) or _extract_project_like_lines(text)
    return ResumeProfile(
        name=name,
        raw_text=text.strip(),
        skills=skills,
        projects=projects,
        education=sections.get("education", ""),
        experience=sections.get("experience", ""),
    )


def parse_job_text(text: str, url: str = "", source: str = "manual") -> JobPosting:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    title = _first_matching(lines, ("岗位", "职位", "title", "job")) or (lines[0] if lines else "AI Agent Intern")
    company = _first_matching(lines, ("公司", "company")) or "Unknown Company"
    location = _first_matching(lines, ("地点", "城市", "location")) or "Remote/Hybrid"
    return JobPosting(
        title=_clean_kv(title),
        company=_clean_kv(company),
        location=_clean_kv(location),
        description=text.strip(),
        url=url,
        source=source,
    )


def _split_sections(text: str) -> dict[str, str]:
    section_aliases = {
        "skills": ("skills", "技能", "技术栈"),
        "projects": ("projects", "项目", "项目经历"),
        "education": ("education", "教育", "教育经历"),
        "experience": ("experience", "经历", "工作经历", "实习经历"),
    }
    lines = text.splitlines()
    current = "summary"
    sections: dict[str, list[str]] = {current: []}
    for line in lines:
        normalized = line.strip().lower().strip("#:： ")
        matched = None
        for key, aliases in section_aliases.items():
            if normalized in aliases or any(normalized.startswith(alias) for alias in aliases):
                matched = key
                break
        if matched:
            current = matched
            sections.setdefault(current, [])
        else:
            sections.setdefault(current, []).append(line)
    return {key: "\n".join(value).strip() for key, value in sections.items()}


def _extract_bullets(text: str) -> list[str]:
    bullets = []
    for line in text.splitlines():
        cleaned = line.strip().lstrip("-*• ").strip()
        if cleaned:
            bullets.append(cleaned)
    return bullets


def _extract_project_like_lines(text: str) -> list[str]:
    candidates = []
    for line in text.splitlines():
        if any(token in line.lower() for token in ("agent", "rag", "fastapi", "项目", "系统")):
            cleaned = line.strip().lstrip("-*• ").strip()
            if cleaned:
                candidates.append(cleaned)
    return candidates[:8]


def _first_matching(lines: list[str], keys: tuple[str, ...]) -> str | None:
    for line in lines[:12]:
        normalized = line.lower()
        if any(key in normalized for key in keys):
            return line
    return None


def _clean_kv(text: str) -> str:
    return re.sub(r"^(岗位|职位|title|job|公司|company|地点|城市|location)\s*[:：]\s*", "", text, flags=re.I).strip()

