from __future__ import annotations

from bs4 import BeautifulSoup
import requests

from .models import JobPosting
from .parsers import parse_job_text


class JobCollector:
    """Optional web collector. Tests use local fixtures so external sites are not required."""

    def fetch_url(self, url: str, timeout: int = 10) -> JobPosting:
        response = requests.get(url, timeout=timeout, headers={"User-Agent": "AIInternJobAgent/1.0"})
        response.raise_for_status()
        text = self.extract_text(response.text)
        return parse_job_text(text, url=url, source="web")

    @staticmethod
    def extract_text(html: str) -> str:
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        text = soup.get_text("\n", strip=True)
        return "\n".join(part for part in [title, text] if part)

