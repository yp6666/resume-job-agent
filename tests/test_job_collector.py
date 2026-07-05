from __future__ import annotations

from app.job_collector import JobCollector


def test_extract_text_from_job_html():
    html = """
    <html>
      <head><title>AI Agent Intern</title><script>ignore()</script></head>
      <body>
        <h1>AI Agent 开发实习生</h1>
        <p>要求 Python, FastAPI, RAG, tool calling.</p>
      </body>
    </html>
    """
    text = JobCollector.extract_text(html)
    assert "AI Agent Intern" in text
    assert "Python" in text
    assert "ignore" not in text

