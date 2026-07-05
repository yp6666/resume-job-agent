from __future__ import annotations

from dataclasses import asdict

from .llm import LLMError, OpenAICompatibleLLM
from .models import JobPosting, MatchReport, ResumeProfile
from .rag import TfidfRAGIndex
from .skill_taxonomy import extract_skills, infer_job_requirements
from .storage import MatchStore


class InternshipMatchAgent:
    """Agentic resume-to-job matcher with local RAG, scoring, and explainable outputs."""

    def __init__(self, store: MatchStore | None = None) -> None:
        self.store = store

    def analyze(
        self,
        resume: ResumeProfile,
        job: JobPosting,
        persist: bool = True,
        llm: OpenAICompatibleLLM | None = None,
    ) -> MatchReport:
        job_skills = extract_skills(job.description)
        resume_skills = set(resume.skills)
        matched = sorted(skill for skill in job_skills if skill in resume_skills)
        missing = sorted(skill for skill in job_skills if skill not in resume_skills)

        rag = TfidfRAGIndex()
        rag.add_document("resume", resume.raw_text, {"source": "resume", "name": resume.name})
        for i, project in enumerate(resume.projects):
            rag.add_document(f"project-{i}", project, {"source": "resume_project", "name": resume.name})

        requirements = infer_job_requirements(job.description)
        evidence = rag.search(" ".join(job_skills + requirements + [job.title]), top_k=5)
        evidence_texts = [item.text for item in evidence]

        score = self._score(job_skills, matched, evidence)
        report = MatchReport(
            score=score,
            verdict=self._verdict(score),
            matched_skills=matched,
            missing_skills=missing,
            resume_evidence=evidence_texts,
            job_requirements=requirements,
            suggestions=self._suggestions(missing, requirements, resume),
            interview_questions=self._interview_questions(job, matched, missing),
            tailored_pitch=self._pitch(resume, job, matched, missing, evidence_texts),
            sources=[asdict(item) for item in evidence],
        )
        if llm:
            try:
                report = llm.enhance_report(resume, job, report)
            except (LLMError, ValueError, KeyError, TypeError) as exc:
                report.sources.append(
                    {
                        "id": "llm-fallback",
                        "text": f"LLM enhancement skipped: {exc}",
                        "score": 0.0,
                        "metadata": {"fallback": "offline-rules"},
                    }
                )
        if persist and self.store:
            self.store.save_report(job.title, job.company, report.score, asdict(report))
        return report

    @staticmethod
    def _score(job_skills: list[str], matched: list[str], evidence: list[object]) -> int:
        if not job_skills:
            return 50
        skill_score = len(matched) / len(job_skills) * 80
        evidence_score = min(len(evidence), 5) * 4
        return max(0, min(100, round(skill_score + evidence_score)))

    @staticmethod
    def _verdict(score: int) -> str:
        if score >= 80:
            return "强匹配：建议优先投递，并准备项目细节面试。"
        if score >= 60:
            return "中等匹配：适合投递，但需要补强缺失技能表达。"
        return "弱匹配：建议先补项目或调整目标岗位。"

    @staticmethod
    def _suggestions(missing: list[str], requirements: list[str], resume: ResumeProfile) -> list[str]:
        suggestions = []
        for skill in missing[:6]:
            suggestions.append(f"补充或强化 {skill} 相关项目描述，最好写清输入、处理流程、输出和评测指标。")
        if not resume.projects:
            suggestions.append("简历缺少项目经历，请至少加入一个 Python Agent/RAG 项目。")
        if requirements:
            suggestions.append("根据 JD 要求重排简历项目，把最相关的 Agent/RAG/FastAPI 经验放到项目第一条。")
        suggestions.append("准备一段 60 秒自我介绍，强调 Python 工程化、Agent 工具调用和可测试交付。")
        return suggestions

    @staticmethod
    def _interview_questions(job: JobPosting, matched: list[str], missing: list[str]) -> list[str]:
        skills = matched + missing
        questions = [
            f"你为什么适合 {job.company} 的 {job.title}？请结合一个项目回答。",
            "请解释 RAG 如何减少大模型幻觉，以及你会如何评估效果。",
            "Agent 和普通聊天机器人有什么区别？工具调用失败时如何处理？",
            "你如何用 FastAPI 把一个 Agent 封装成可被前端调用的服务？",
        ]
        for skill in skills[:4]:
            questions.append(f"请讲一个你使用或学习 {skill} 的具体场景。")
        return questions

    @staticmethod
    def _pitch(
        resume: ResumeProfile,
        job: JobPosting,
        matched: list[str],
        missing: list[str],
        evidence: list[str],
    ) -> str:
        matched_text = "、".join(matched[:6]) if matched else "Python 与 Agent 基础"
        gap_text = "、".join(missing[:3]) if missing else "岗位核心技能"
        evidence_text = evidence[0][:120] if evidence else "已有 Python Agent 学习与项目实践"
        return (
            f"您好，我是 {resume.name}，正在寻找 Python/AI Agent 方向实习。"
            f"我与 {job.company} 的 {job.title} 岗位在 {matched_text} 上有较高重合。"
            f"我的相关经历包括：{evidence_text}。"
            f"接下来我会重点补强 {gap_text}，并希望在实习中参与可落地的大模型应用开发。"
        )
