from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


@dataclass
class ResumeProfile:
    name: str
    raw_text: str
    skills: list[str]
    projects: list[str]
    education: str = ""
    experience: str = ""


@dataclass
class JobPosting:
    title: str
    company: str
    location: str
    description: str
    url: str = ""
    source: str = "manual"
    collected_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


@dataclass
class MatchReport:
    score: int
    verdict: str
    matched_skills: list[str]
    missing_skills: list[str]
    resume_evidence: list[str]
    job_requirements: list[str]
    suggestions: list[str]
    interview_questions: list[str]
    tailored_pitch: str
    sources: list[dict[str, Any]]


@dataclass
class JobPreferences:
    keywords: list[str] = field(default_factory=list)
    cities: list[str] = field(default_factory=list)
    salary_min: float | None = None
    salary_max: float | None = None
    salary_basis: str = ""
    daily_salary: int | None = None
    job_type: str = ""
    remote: bool | None = None
    platforms: list[str] = field(default_factory=lambda: ["zhilian"])
    extra_requirements: str = ""


@dataclass
class ZhilianJob:
    job_id: str
    title: str
    company: str
    location: str
    salary: str
    experience: str = ""
    degree: str = ""
    url: str = ""
    platform: str = "zhilian"
    description: str = ""
    description_source: str = ""
    source: str = "zhilian"
    apply_status: str = "not_applied"


@dataclass
class ApplicationPlan:
    job_id: str
    title: str
    company: str
    url: str
    status: str
    reason: str
    requires_confirmation: bool = True
