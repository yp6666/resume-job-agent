from __future__ import annotations

from pathlib import Path

from .models import JobPosting, ResumeProfile
from .parsers import parse_job_text
from .rag import TfidfRAGIndex


class LocalJobSearchAgent:
    """Search local job descriptions by resume/profile intent."""

    def __init__(self, job_dir: str | Path) -> None:
        self.job_dir = Path(job_dir)
        self.jobs: list[JobPosting] = []
        self.index = TfidfRAGIndex()
        self._load_jobs()

    def search(self, resume: ResumeProfile, query: str = "AI Agent Python intern", top_k: int = 5) -> list[dict]:
        search_query = " ".join([query, " ".join(resume.skills), " ".join(resume.projects[:3])])
        chunks = self.index.search(search_query, top_k=top_k)
        results: list[dict] = []
        for chunk in chunks:
            job_idx = int(chunk.metadata["job_idx"])
            job = self.jobs[job_idx]
            results.append(
                {
                    "title": job.title,
                    "company": job.company,
                    "location": job.location,
                    "score": round(chunk.score, 4),
                    "source": job.source,
                    "url": job.url,
                    "snippet": chunk.text[:240],
                }
            )
        return results

    def _load_jobs(self) -> None:
        for path in sorted(self.job_dir.glob("*.md")):
            job = parse_job_text(path.read_text(encoding="utf-8"), source=f"local:{path.name}")
            self.jobs.append(job)
            self.index.add_document(
                f"job-{len(self.jobs)-1}",
                job.description,
                {"job_idx": str(len(self.jobs) - 1), "source": job.source},
            )

