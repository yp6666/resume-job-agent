from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from app.agent import InternshipMatchAgent
from app.parsers import parse_job_text, parse_resume
from app.storage import MatchStore


ROOT = Path(__file__).resolve().parents[1]


def test_agent_generates_explainable_match_report(tmp_path):
    resume = parse_resume((ROOT / "data/resumes/sample_resume.md").read_text(encoding="utf-8"), "Pengpeng")
    job = parse_job_text((ROOT / "data/sample_jobs/ai_agent_intern.md").read_text(encoding="utf-8"))
    agent = InternshipMatchAgent(MatchStore(tmp_path / "matches.db"))

    report = agent.analyze(resume, job)
    data = asdict(report)

    assert data["score"] >= 70
    assert "python" in data["matched_skills"]
    assert "fastapi" in data["matched_skills"]
    assert data["resume_evidence"]
    assert data["suggestions"]
    assert data["interview_questions"]
    assert "Pengpeng" in data["tailored_pitch"]


def test_store_persists_reports(tmp_path):
    store = MatchStore(tmp_path / "matches.db")
    report_id = store.save_report("AI Agent Intern", "Example", 88, {"score": 88})

    assert report_id == 1
    assert store.list_reports()[0]["score"] == 88
    assert store.get_report(report_id)["score"] == 88

