from __future__ import annotations

import json

from app.agent import InternshipMatchAgent
from app.llm import LLMConfig, OpenAICompatibleLLM, identify_provider
from app.parsers import parse_job_text, parse_resume


def test_identify_provider_from_deepseek_url():
    assert identify_provider("https://api.deepseek.com", "") == "deepseek"


def test_identify_mainstream_compatible_providers():
    assert identify_provider("https://generativelanguage.googleapis.com/v1beta/openai", "") == "gemini"
    assert identify_provider("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus") == "qwen"
    assert identify_provider("https://open.bigmodel.cn/api/paas/v4", "glm-4-flash") == "zhipu"
    assert identify_provider("https://api.openai.com/v1", "gpt-5-mini") == "openai"


def test_llm_enhancement_can_override_template_outputs(monkeypatch):
    resume = parse_resume(
        "Python FastAPI RAG project. Built an Agent with tool calling and pytest.",
        "Pengpeng",
    )
    job = parse_job_text(
        "岗位：AI Agent 实习生\n公司：Test AI\n要求：Python FastAPI RAG LangChain"
    )

    def fake_request(self, method, path, payload=None):
        assert method == "POST"
        assert path == "/chat/completions"
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "suggestions": ["把 FastAPI Agent 项目写到第一条。"],
                                "interview_questions": ["你如何评估 RAG 命中率？"],
                                "tailored_pitch": "我是 Pengpeng，具备 Python Agent 项目经验。",
                            },
                            ensure_ascii=False,
                        )
                    }
                }
            ]
        }

    monkeypatch.setattr(OpenAICompatibleLLM, "_request", fake_request)
    llm = OpenAICompatibleLLM(
        LLMConfig(
            provider="deepseek",
            base_url="https://api.deepseek.com",
            api_key="test-key",
            model="deepseek-chat",
            enabled=True,
        )
    )

    report = InternshipMatchAgent().analyze(resume, job, persist=False, llm=llm)

    assert report.suggestions == ["把 FastAPI Agent 项目写到第一条。"]
    assert report.interview_questions == ["你如何评估 RAG 命中率？"]
    assert "Pengpeng" in report.tailored_pitch
    assert any(source["id"] == "llm-enhancement" for source in report.sources)


def test_llm_request_retries_read_timeout(monkeypatch):
    import app.llm as llm_module

    class Response:
        def __init__(self, should_timeout):
            self.should_timeout = should_timeout

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self):
            if self.should_timeout:
                raise TimeoutError("The read operation timed out")
            return b'{"choices":[{"message":{"content":"ok"}}]}'

    calls = []
    monkeypatch.setattr(
        llm_module,
        "urlopen",
        lambda request, timeout: calls.append(timeout) or Response(should_timeout=len(calls) == 1),
    )
    llm = OpenAICompatibleLLM(
        LLMConfig(provider="deepseek", base_url="https://api.deepseek.com", api_key="key", model="deepseek-chat", enabled=True)
    )

    assert llm.chat([{"role": "user", "content": "hi"}]) == "ok"
    assert calls == [45, 45]
